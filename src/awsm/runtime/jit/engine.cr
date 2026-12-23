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
    # Reusable per-call scratch memory ({stack, locals}) pooled in a bounded Channel.
    # Eliminates 256 KiB of GC heap allocations on every JIT::Engine.run invocation
    # while remaining 100% Fiber-safe and -Dmt multi-thread-safe without any Mutex.
    private struct JitScratch
      getter stack : Pointer(UInt64)
      getter locals : Pointer(UInt64)

      def initialize(@stack : Pointer(UInt64), @locals : Pointer(UInt64))
      end
    end

    SCRATCH_SLOTS = 16_384
    @@scratch_pool = Channel(JitScratch).new(64)

    private def self.acquire_scratch : JitScratch
      select
      when buf = @@scratch_pool.receive
        buf
      else
        JitScratch.new(
          Pointer(UInt64).malloc(SCRATCH_SLOTS),
          Pointer(UInt64).malloc(SCRATCH_SLOTS)
        )
      end
    end

    private def self.release_scratch(buf : JitScratch) : Nil
      select
      when @@scratch_pool.send(buf)
      else
        # Pool full; let GC reclaim
      end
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

    def self.compile(compiled : CompiledFunction, self_func_idx : UInt32? = nil, tier : Tier = Tier::Baseline) : CompiledJitFunction?
      {% if flag?(:aarch64) %}
        AArch64Compiler.compile(compiled, self_func_idx, tier)
      {% elsif flag?(:x86_64) %}
        X86_64Compiler.compile(compiled, self_func_idx, tier)
      {% else %}
        nil
      {% end %}
    end

    # Architecture-independent native JIT execution entry point.
    # Invokes the compiled function (`X0 = JitContext*` on AArch64, `RDI = JitContext*` on x86_64)
    # directly on the current Crystal Fiber stack with full sandbox & trap safety.
    def self.run(
      jit_fn : CompiledJitFunction,
      args : Array(Value),
      mem_base : Pointer(UInt8) = Pointer(UInt8).null,
      mem_size : UInt64 = 0_u64,
      max_call_depth : Int32 = 1024,
      config : JitConfig = JitConfig.default,
    ) : Array(Value)
      scratch = acquire_scratch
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

        ctx = JitContext.new(
          mem_base: mem_base,
          mem_size: mem_size,
          stack_ptr: stack,
          locals_ptr: locals,
          yield_fn: COOPERATIVE_YIELD_FN.pointer,
          fuel: config.fuel_slice,
          trap_code: 0,
          call_depth: 0,
          max_call_depth: max_call_depth
        )

        # Invoke native machine code (AArch64 or x86_64) on the current Crystal Fiber stack!
        jit_fn.entry.call(pointerof(ctx))

        # Map trap codes cleanly back into typed Awsm::Error exceptions (no signals/longjmp!)
        case TrapCode.new(ctx.trap_code)
        when .none?
          # Success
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
        end

        results = Array(Value).new(jit_fn.result_count)
        sp_end = (ctx.stack_ptr - stack).to_i32
        base_res = sp_end - jit_fn.result_count
        jit_fn.result_count.times do |i|
          raw = stack[base_res + i]
          results << case jit_fn.result_types[i]
          when .i32? then Value.i32((raw & 0xFFFF_FFFF_u64).to_u32.unsafe_as(Int32))
          when .i64? then Value.i64(raw.unsafe_as(Int64))
          when .f32? then Value.f32((raw & 0xFFFF_FFFF_u64).to_u32.unsafe_as(Float32))
          when .f64? then Value.f64(raw.unsafe_as(Float64))
          else            Value.i32(0)
          end
        end
        results
      ensure
        release_scratch(scratch)
      end
    end
  end
end
