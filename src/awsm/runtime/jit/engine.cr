require "./context"
require "./optimizer"
require "./aarch64_compiler"
require "./x86_64_compiler"

module Awsm::Runtime::JIT
  # Unified V8-style Multi-Tier JIT Engine.
  #
  # Single runner architecture across AArch64 (macOS/Linux) and x86_64 (Linux/macOS):
  # - Compiles on first call at `config.initial_tier` (default `Tier::Baseline` for fast startup)
  # - Automatically re-optimizes hot functions to `Tier::Optimized` (IR constant folding +
  #   fused super-instructions + hardware register-allocated locals) once `call_count >= reopt_threshold`
  # - Enforces Wasm sandbox isolation (W^X memory, bounds-checked loads/stores, div0/overflow/stack checks)
  # - Cooperative Fiber preemption via fuel checks on loop back-edges and calls
  module Engine
    # Lock-free atomic-slot scratch buffer pool ({stack, locals}).
    # Acquires via a single Atomic(Bool)#compare_and_set (~3ns, zero Channel/select overhead)
    # and falls back to malloc only if >32 fibers are concurrently executing JIT code.
    private class JitScratch
      getter stack : Pointer(UInt64)
      getter locals : Pointer(UInt64)
      getter in_use : Atomic(Bool)

      def initialize(pooled : Bool = true)
        @stack = Pointer(UInt64).malloc(SCRATCH_SLOTS)
        @locals = Pointer(UInt64).malloc(SCRATCH_SLOTS)
        @in_use = Atomic(Bool).new(!pooled)
      end
    end

    SCRATCH_SLOTS = 16_384
    POOL_SIZE     =     32
    EMPTY_RESULTS = [] of Value
    @@scratch_pool : Array(JitScratch) = Array(JitScratch).new(POOL_SIZE) { JitScratch.new(pooled: true) }

    @[AlwaysInline]
    private def self.acquire_scratch : {JitScratch, Bool}
      i = 0
      while i < POOL_SIZE
        slot = @@scratch_pool.unsafe_fetch(i)
        if slot.in_use.compare_and_set(false, true)
          return {slot, true}
        end
        i += 1
      end
      {JitScratch.new(pooled: false), false}
    end

    @[AlwaysInline]
    private def self.release_scratch(slot : JitScratch, pooled : Bool) : Nil
      slot.in_use.set(false, :release) if pooled
    end

    def self.supported? : Bool
      AArch64Compiler.supported? || X86_64Compiler.supported?
    end

    def self.architecture : String
      {% if flag?(:aarch64) %}
        "aarch64"
      {% elsif flag?(:x86_64) %}
        "x86_64"
      {% else %}
        "unknown"
      {% end %}
    end

    def self.compile(
      compiled : CompiledFunction,
      self_func_idx : UInt32? = nil,
      tier : Tier = Tier::Baseline,
      module_func_sigs : Array({Int32, Int32})? = nil,
      gas_metering : Bool = false,
      memory64 : Bool = false,
    ) : CompiledJitFunction?
      {% if flag?(:aarch64) %}
        AArch64Compiler.compile(compiled, self_func_idx, tier, module_func_sigs, gas_metering, memory64)
      {% elsif flag?(:x86_64) %}
        X86_64Compiler.compile(compiled, self_func_idx, tier, module_func_sigs, gas_metering, memory64)
      {% else %}
        nil
      {% end %}
    end

    # Architecture-independent native JIT execution entry point.
    # Invokes the compiled function (`X0 = JitContext*` on AArch64, `RDI = JitContext*` on x86_64)
    # directly on the current Crystal Fiber stack with full sandbox, gas, & trap safety.
    def self.run(
      jit_fn : CompiledJitFunction,
      args : Array(Value),
      mem_base : Pointer(UInt8) = Pointer(UInt8).null,
      mem_size : UInt64 = 0_u64,
      max_call_depth : Int32 = 1024,
      config : JitConfig = JitConfig.default,
      func_table : Pointer(Pointer(Void)) = Pointer(Pointer(Void)).null,
      func_table_size : UInt32 = 0_u32,
      globals_ptr : Pointer(UInt64) = Pointer(UInt64).null,
      globals_count : UInt32 = 0_u32,
      gas_limit : UInt64 = UInt64::MAX,
      gas_used_out : Pointer(UInt64) = Pointer(UInt64).null,
      helper_fn : Pointer(Void) = Pointer(Void).null,
      helper_data : Pointer(Void) = Pointer(Void).null,
      initial_call_depth : Int32 = 0,
    ) : Array(Value)
      scratch, pooled = acquire_scratch
      stack = scratch.stack
      locals = scratch.locals

      begin
        args.each_with_index do |v, i|
          locals[i] = case v.kind
                      when .i32? then v.as_i32.unsafe_as(UInt32).to_u64
                      when .i64? then v.as_i64.unsafe_as(UInt64)
                      when .f32? then v.as_f32.unsafe_as(UInt32).to_u64
                      when .f64? then v.as_f64.unsafe_as(UInt64)
                      else            0_u64
                      end
        end
        (jit_fn.param_count...jit_fn.local_count).each { |i| locals[i] = 0_u64 }

        initial_gas = gas_used_out.null? ? 0_u64 : gas_used_out.value
        ctx = JitContext.new(
          mem_base: mem_base,
          mem_size: mem_size,
          stack_ptr: stack,
          locals_ptr: locals,
          yield_fn: COOPERATIVE_YIELD_FN.pointer,
          fuel: config.fuel_slice,
          trap_code: 0,
          call_depth: initial_call_depth,
          max_call_depth: max_call_depth,
          func_table: func_table,
          func_table_size: func_table_size,
          globals_ptr: globals_ptr,
          globals_count: globals_count,
          gas_used: initial_gas,
          gas_limit: gas_limit,
          helper_fn: helper_fn,
          helper_data: helper_data
        )

        # Invoke native machine code (AArch64 or x86_64) on the current Crystal Fiber stack!
        jit_fn.entry.call(pointerof(ctx))
        gas_used_out.value = ctx.gas_used unless gas_used_out.null?

        # Map trap codes cleanly back into typed Awsm::Error exceptions (no signals/longjmp!)
        if ctx.trap_code != 0
          case TrapCode.new(ctx.trap_code)
          when .unreachable?
            raise Error::Unreachable.new
          when .division_by_zero?
            raise Error::DivisionByZero.new
          when .integer_overflow?
            raise Error::IntegerOverflow.new("integer overflow")
          when .out_of_bounds_memory?
            raise Error::MemoryAccessOutOfBounds.new(0_u32, 4_u32, mem_size.to_u32)
          when .call_stack_overflow?
            raise Error::CallStackLimitExceeded.new(max_call_depth.to_u32)
          when .gas_exhausted?
            raise Error::GasExhausted.new(ctx.gas_limit)
          when .runtime_helper_trap?
            raise Error::RuntimeError.new("JIT runtime helper trap")
          end
        end

        res_count = jit_fn.result_count
        return EMPTY_RESULTS if res_count == 0

        results = Array(Value).new(res_count)
        sp_end = (ctx.stack_ptr - stack).to_i32
        base_res = sp_end - res_count
        res_types = jit_fn.result_types
        i = 0
        while i < res_count
          raw = stack[base_res + i]
          results << case res_types.unsafe_fetch(i)
          when .i32? then Value.i32((raw & 0xFFFF_FFFF_u64).to_u32.unsafe_as(Int32))
          when .i64? then Value.i64(raw.unsafe_as(Int64))
          when .f32? then Value.f32((raw & 0xFFFF_FFFF_u64).to_u32.unsafe_as(Float32))
          when .f64? then Value.f64(raw.unsafe_as(Float64))
          else            Value.i32(0)
          end
          i += 1
        end
        results
      ensure
        release_scratch(scratch, pooled)
      end
    end

    # Zero-allocation typed fast path for `(i32, i32) -> i32` JIT calls (0 B/op!)
    def self.run_i32(
      jit_fn : CompiledJitFunction,
      arg0 : Int32,
      arg1 : Int32,
      mem_base : Pointer(UInt8) = Pointer(UInt8).null,
      mem_size : UInt64 = 0_u64,
      max_call_depth : Int32 = 1024,
      config : JitConfig = JitConfig.default,
      func_table : Pointer(Pointer(Void)) = Pointer(Pointer(Void)).null,
      func_table_size : UInt32 = 0_u32,
      globals_ptr : Pointer(UInt64) = Pointer(UInt64).null,
      globals_count : UInt32 = 0_u32,
    ) : Int32
      scratch, pooled = acquire_scratch
      stack = scratch.stack
      locals = scratch.locals
      begin
        locals[0] = arg0.unsafe_as(UInt32).to_u64
        locals[1] = arg1.unsafe_as(UInt32).to_u64
        i = 2
        lc = jit_fn.local_count
        while i < lc
          locals[i] = 0_u64
          i += 1
        end
        ctx = JitContext.new(
          mem_base: mem_base,
          mem_size: mem_size,
          stack_ptr: stack,
          locals_ptr: locals,
          yield_fn: COOPERATIVE_YIELD_FN.pointer,
          fuel: config.fuel_slice,
          trap_code: 0,
          call_depth: 0,
          max_call_depth: max_call_depth,
          func_table: func_table,
          func_table_size: func_table_size,
          globals_ptr: globals_ptr,
          globals_count: globals_count
        )
        jit_fn.entry.call(pointerof(ctx))
        if ctx.trap_code != 0
          case TrapCode.new(ctx.trap_code)
          when .unreachable?          then raise Error::Unreachable.new
          when .division_by_zero?     then raise Error::DivisionByZero.new
          when .integer_overflow?     then raise Error::IntegerOverflow.new("integer overflow")
          when .out_of_bounds_memory? then raise Error::MemoryAccessOutOfBounds.new(0_u32, 4_u32, mem_size.to_u32)
          when .call_stack_overflow?  then raise Error::CallStackLimitExceeded.new(max_call_depth.to_u32)
          end
        end
        sp_end = (ctx.stack_ptr - stack).to_i32
        (stack[sp_end - 1] & 0xFFFF_FFFF_u64).to_u32.unsafe_as(Int32)
      ensure
        release_scratch(scratch, pooled)
      end
    end
  end
end
