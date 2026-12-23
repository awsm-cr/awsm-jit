# Native multi-tier WebAssembly JIT compiler, IR optimizer, and execution runtime.
#
# ```
# config = Awsm::Runtime::JIT::JitConfig.always_optimized
# optimized = Awsm::Runtime::JIT::Optimizer.optimize(compiled_fn)
# ```
module Awsm::Runtime::JIT
  # Optimization tier for the V8-style single-engine multi-tier JIT.
  #
  # - `Baseline`: Fast single-pass compilation (Liftoff-style) for minimal startup latency.
  # - `Optimized`: Runs `Optimizer.optimize` (constant folding, algebraic simplifications,
  #   and fused super-instructions) plus hardware register allocation for locals (TurboFan-style).
  #
  # ```
  # tier = Awsm::Runtime::JIT::Tier::Optimized
  # tier.optimized? # => true
  # ```
  enum Tier : UInt8
    Baseline  # Fast 1-pass compilation (Liftoff-style)
    Optimized # Peephole + constant folding + fused super-instructions + register-allocated locals (TurboFan-style)
  end

  # Configuration for the unified multi-tier JIT engine.
  #
  # Controls which `Tier` is used on first compilation, how many invocations
  # trigger automatic tier-up to `Tier::Optimized`, and how often JIT loops
  # cooperatively yield to other Crystal Fibers.
  #
  # ```
  # config = Awsm::Runtime::JIT::JitConfig.new(
  #   initial_tier: Awsm::Runtime::JIT::Tier::Baseline,
  #   reopt_threshold: 10_u32,
  #   fuel_slice: 10_000_i64,
  # )
  # ```
  struct JitConfig
    # Initial compilation tier for first invocation (default: Baseline for fast startup)
    property initial_tier : Tier
    # Number of calls before automatically re-optimizing to Tier::Optimized (0 = always Optimized)
    property reopt_threshold : UInt32
    # Cooperative Fiber preemption fuel slice (loop back-edges / calls before Fiber.yield)
    property fuel_slice : Int64

    # Creates a new `JitConfig`.
    #
    # - `initial_tier`: Compilation tier used on first call. Defaults to `Tier::Baseline`.
    # - `reopt_threshold`: Call count before tiering up to `Tier::Optimized` (`0` = always optimized). Defaults to `1_u32`.
    # - `fuel_slice`: Loop back-edges / calls before invoking `Fiber.yield`. Defaults to `10_000_i64`.
    def initialize(
      @initial_tier : Tier = Tier::Baseline,
      @reopt_threshold : UInt32 = 1_u32,
      @fuel_slice : Int64 = 10_000_i64,
    )
    end

    # Returns the default `JitConfig` (`Tier::Baseline`, `reopt_threshold: 1`, `fuel_slice: 10_000`).
    def self.default : JitConfig
      new
    end

    # Returns a `JitConfig` that compiles every function immediately at `Tier::Optimized`.
    def self.always_optimized : JitConfig
      new(initial_tier: Tier::Optimized, reopt_threshold: 0_u32)
    end

    # Returns a `JitConfig` that compiles only at `Tier::Baseline` and never tiers up.
    def self.baseline_only : JitConfig
      new(initial_tier: Tier::Baseline, reopt_threshold: UInt32::MAX)
    end
  end

  # Architecture-independent bytecode IR optimizer for `Tier::Optimized`.
  #
  # Performs a single linear peephole pass over a `CompiledFunction`'s `FlatOp`
  # stream and remaps all branch, `br_table`, and `try_table` target PCs:
  # 1. Constant folding (`Const64; Const64; binary_op` -> `Const64`)
  # 2. Algebraic identity elimination (`+ 0`, `- 0`, `* 1`, `| 0`, `^ 0`)
  # 3. Fused super-instructions eliminating virtual operand stack roundtrips:
  #    - `LocalGet(i); Const64(k); I32Add; LocalSet(i)` -> `LocalIncI32(i, k)`
  #    - `LocalGet(d); LocalGet(s); I32Add; LocalSet(d)` -> `LocalAddLocalI32(d, s)`
  #    - `LocalGet(a); LocalGet(b); I32GeU; JumpIf(t)` -> `BranchLocalGeU(a, b, t)`
  #    - `LocalGet(a); Const64(k); I32LtS; JumpIfZero(t)` -> `BranchLocalLtSImmZero(a, k, t)`
  #    - `LocalGet(i); Const64(k); I32Sub` -> `LocalGetSubConstI32(i, k)`
  #    - `LocalGet(i); Const64(k); I32Add` -> `LocalGetAddConstI32(i, k)`
  #
  # Never fuses across a jump target boundary, preserving exact control-flow semantics.
  #
  # ```
  # optimized = Awsm::Runtime::JIT::Optimizer.optimize(compiled_fn)
  # ```
  # :nodoc:
  module Optimizer
    # Runs peephole optimization, constant folding, and super-instruction fusion on `compiled`.
    #
    # - `compiled`: The input `CompiledFunction` produced by `BytecodeCompiler.compile`.
    #
    # Returns a new `CompiledFunction` with optimized `FlatOp` instructions and
    # remapped branch targets, or returns `compiled` unchanged if no optimizations applied.
    #
    # ```
    # opt_fn = Awsm::Runtime::JIT::Optimizer.optimize(compiled_fn)
    # ```
    def self.optimize(compiled : CompiledFunction) : CompiledFunction
      src = compiled.ops
      n = src.size
      return compiled if n <= 1

      # Stack-allocate target & PC-remap tables for functions <= 256 ops (zero heap alloc!)
      if n <= 256
        stack_targets = StaticArray(Bool, 257).new(false)
        stack_remap = StaticArray(Int32, 257).new(0)
        optimize_with_tables(compiled, src, n, stack_targets.to_slice, stack_remap.to_slice)
      else
        heap_targets = Slice(Bool).new(n + 1, false)
        heap_remap = Slice(Int32).new(n + 1, 0)
        optimize_with_tables(compiled, src, n, heap_targets, heap_remap)
      end
    end

    private def self.optimize_with_tables(
      compiled : CompiledFunction,
      src : Slice(FlatOp),
      n : Int32,
      targets : Slice(Bool),
      old_to_new : Slice(Int32),
    ) : CompiledFunction
      has_jumps = false
      j = 0
      while j < n
        op = src.unsafe_fetch(j)
        if op.op.jump? || op.op.jump_if? || op.op.jump_if_zero?
          has_jumps = true
          t = op.a.to_i32
          targets.unsafe_put(t, true) if t >= 0 && t <= n
        elsif op.op.br_table?
          has_jumps = true
          compiled.br_tables[op.a].each do |t|
            targets.unsafe_put(t, true) if t >= 0 && t <= n
          end
        elsif op.op.try_push?
          has_jumps = true
          compiled.try_tables[op.a].each do |c|
            targets.unsafe_put(c.target_pc, true) if c.target_pc >= 0 && c.target_pc <= n
          end
        end
        j += 1
      end

      result = Array(FlatOp).new(n)
      changed = false

      i = 0
      while i < n
        old_to_new.unsafe_put(i, result.size)

        # 4-op fusions (require i+1, i+2, i+3 NOT to be jump targets)
        if i + 3 < n && !targets.unsafe_fetch(i + 1) && !targets.unsafe_fetch(i + 2) && !targets.unsafe_fetch(i + 3)
          o0 = src.unsafe_fetch(i); o1 = src.unsafe_fetch(i + 1); o2 = src.unsafe_fetch(i + 2); o3 = src.unsafe_fetch(i + 3)

          # LocalGet(x); Const64(k); I32Add; LocalSet(x) -> LocalIncI32(x, k)
          if o0.op.local_get? && o1.op.const64? && o2.op.i32_add? && o3.op.local_set? && o0.a == o3.a
            result << FlatOp.new(FlatOpKind::LocalIncI32, o0.a, o1.b)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size); old_to_new.unsafe_put(i + 3, result.size)
            changed = true
            i += 4
            next
          end

          # LocalGet(d); LocalGet(s); I32Add; LocalSet(d) -> LocalAddLocalI32(d, s)
          if o0.op.local_get? && o1.op.local_get? && o2.op.i32_add? && o3.op.local_set? &&
             o0.a == o3.a && o0.a < 0xFFFF_u32 && o1.a < 0xFFFF_u32
            result << FlatOp.new(FlatOpKind::LocalAddLocalI32, (o0.a << 16) | o1.a, 0_i64)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size); old_to_new.unsafe_put(i + 3, result.size)
            changed = true
            i += 4
            next
          end

          # LocalGet(a); LocalGet(b); I32GeU; JumpIf(target) -> BranchLocalGeU(a, b, target)
          if o0.op.local_get? && o1.op.local_get? && o2.op.i32_ge_u? && o3.op.jump_if? &&
             o0.a < 0xFFFF_u32 && o1.a < 0xFFFF_u32
            result << FlatOp.new(FlatOpKind::BranchLocalGeU, (o0.a << 16) | o1.a, o3.a.to_i64)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size); old_to_new.unsafe_put(i + 3, result.size)
            changed = true
            i += 4
            next
          end

          # LocalGet(a); Const64(k); I32GeU; JumpIf(target) -> BranchLocalGeUImm(a, k, target)
          if o0.op.local_get? && o1.op.const64? && o2.op.i32_ge_u? && o3.op.jump_if? &&
             o0.a < 0xFFFF_u32 && o1.b >= 0 && o1.b <= 4095
            result << FlatOp.new(FlatOpKind::BranchLocalGeUImm, (o1.b.to_u32 << 16) | o0.a, o3.a.to_i64)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size); old_to_new.unsafe_put(i + 3, result.size)
            changed = true
            i += 4
            next
          end

          # LocalGet(a); Const64(k); I32LtS; JumpIfZero(target) -> BranchLocalLtSImmZero(a, k, target)
          if o0.op.local_get? && o1.op.const64? && o2.op.i32_lt_s? && o3.op.jump_if_zero? &&
             o0.a < 0xFFFF_u32 && o1.b >= 0 && o1.b <= 4095
            result << FlatOp.new(FlatOpKind::BranchLocalLtSImmZero, (o1.b.to_u32 << 16) | o0.a, o3.a.to_i64)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size); old_to_new.unsafe_put(i + 3, result.size)
            changed = true
            i += 4
            next
          end
        end

        # 3-op fusions & constant folding
        if i + 2 < n && !targets.unsafe_fetch(i + 1) && !targets.unsafe_fetch(i + 2)
          o0 = src.unsafe_fetch(i); o1 = src.unsafe_fetch(i + 1); o2 = src.unsafe_fetch(i + 2)

          # LocalGet(addr); LocalGet(val); I32Store(offset) -> LocalGetLocalGetI32Store
          if o0.op.local_get? && o1.op.local_get? && o2.op.i32_store? &&
             o0.a < 0xFFFF_u32 && o1.a < 0xFFFF_u32
            result << FlatOp.new(FlatOpKind::LocalGetLocalGetI32Store, (o0.a << 16) | o1.a, o2.b)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size)
            changed = true
            i += 3
            next
          end

          # LocalGet(addr); Const64(val); I32Store8(offset) -> LocalGetConstI32Store8
          if o0.op.local_get? && o1.op.const64? && o2.op.i32_store8? && o0.a < 0xFFFF_u32
            val8 = (o1.b.to_u32! & 0xFF_u32)
            result << FlatOp.new(FlatOpKind::LocalGetConstI32Store8, (val8 << 16) | o0.a, o2.b)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size)
            changed = true
            i += 3
            next
          end

          # LocalGet(a); LocalGet(b); {I32Add, I32Mul, F64Add, F64Sub, F64Mul} -> fused 2-local binop
          if o0.op.local_get? && o1.op.local_get? && o0.a < 0xFFFF_u32 && o1.a < 0xFFFF_u32
            fused_op : FlatOpKind? = case o2.op
            when .i32_add? then FlatOpKind::LocalGetLocalGetI32Add
            when .i32_mul? then FlatOpKind::LocalGetLocalGetI32Mul
            when .f64_add? then FlatOpKind::LocalGetLocalGetF64Add
            when .f64_sub? then FlatOpKind::LocalGetLocalGetF64Sub
            when .f64_mul? then FlatOpKind::LocalGetLocalGetF64Mul
            else                nil
            end
            if fo = fused_op
              result << FlatOp.new(fo, (o0.a << 16) | o1.a, 0_i64)
              old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size)
              changed = true
              i += 3
              next
            end
          end

          # Constant folding: Const64(a); Const64(b); binary_op -> Const64(folded)
          if o0.op.const64? && o1.op.const64?
            folded : Int64? = case o2.op
            when .i32_add? then (o0.b.to_u32! &+ o1.b.to_u32!).to_u64.unsafe_as(Int64)
            when .i32_sub? then (o0.b.to_u32! &- o1.b.to_u32!).to_u64.unsafe_as(Int64)
            when .i32_mul? then (o0.b.to_u32! &* o1.b.to_u32!).to_u64.unsafe_as(Int64)
            when .i32_and? then (o0.b.to_u32! & o1.b.to_u32!).to_u64.unsafe_as(Int64)
            when .i32_or?  then (o0.b.to_u32! | o1.b.to_u32!).to_u64.unsafe_as(Int64)
            when .i32_xor? then (o0.b.to_u32! ^ o1.b.to_u32!).to_u64.unsafe_as(Int64)
            when .i64_add? then o0.b &+ o1.b
            when .i64_sub? then o0.b &- o1.b
            when .i64_mul? then o0.b &* o1.b
            else                nil
            end
            if f = folded
              result << FlatOp.new(FlatOpKind::Const64, 0_u32, f)
              old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size)
              changed = true
              i += 3
              next
            end
          end

          # LocalGet(x); Const64(k); I32Sub -> LocalGetSubConstI32(x, k)
          if o0.op.local_get? && o1.op.const64? && o2.op.i32_sub? && o1.b >= 0 && o1.b <= 4095
            result << FlatOp.new(FlatOpKind::LocalGetSubConstI32, o0.a, o1.b)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size)
            changed = true
            i += 3
            next
          end

          # LocalGet(x); Const64(k); I32Add -> LocalGetAddConstI32(x, k)
          if o0.op.local_get? && o1.op.const64? && o2.op.i32_add? && o1.b >= 0 && o1.b <= 4095
            result << FlatOp.new(FlatOpKind::LocalGetAddConstI32, o0.a, o1.b)
            old_to_new.unsafe_put(i + 1, result.size); old_to_new.unsafe_put(i + 2, result.size)
            changed = true
            i += 3
            next
          end
        end

        # 2-op fusions & algebraic identities
        if i + 1 < n && !targets.unsafe_fetch(i + 1)
          o0 = src.unsafe_fetch(i); o1 = src.unsafe_fetch(i + 1)

          # LocalGet(addr); I32Load(offset) -> LocalGetI32Load
          if o0.op.local_get? && o1.op.i32_load?
            result << FlatOp.new(FlatOpKind::LocalGetI32Load, o0.a, o1.b)
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end

          # LocalGet(addr); I32Load8U(offset) -> LocalGetI32Load8U
          if o0.op.local_get? && o1.op.i32_load8_u?
            result << FlatOp.new(FlatOpKind::LocalGetI32Load8U, o0.a, o1.b)
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end

          # LocalGet(x); I32Add -> AddLocalI32(x)
          if o0.op.local_get? && o1.op.i32_add?
            result << FlatOp.new(FlatOpKind::AddLocalI32, o0.a, 0_i64)
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end

          # LocalGet(x); F64Add -> F64AddLocal(x)
          if o0.op.local_get? && o1.op.f64_add?
            result << FlatOp.new(FlatOpKind::F64AddLocal, o0.a, 0_i64)
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end

          # Const64(k); I32Shl -> ShlConstI32(k & 31)
          if o0.op.const64? && o1.op.i32_shl?
            result << FlatOp.new(FlatOpKind::ShlConstI32, 0_u32, (o0.b & 31_i64))
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end
          if o0.op.const64? && o0.b == 0 && (o1.op.i32_add? || o1.op.i32_sub? || o1.op.i32_or? || o1.op.i32_xor? ||
             o1.op.i64_add? || o1.op.i64_sub? || o1.op.i64_or? || o1.op.i64_xor?)
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end
          if o0.op.const64? && o0.b == 1 && (o1.op.i32_mul? || o1.op.i64_mul?)
            old_to_new.unsafe_put(i + 1, result.size)
            changed = true
            i += 2
            next
          end
        end

        result << src.unsafe_fetch(i)
        i += 1
      end

      return compiled unless changed
      old_to_new.unsafe_put(n, result.size)

      # Step 2: Remap all jump targets from old PCs to new PCs (skipped if no jumps!)
      if has_jumps
        idx = 0
        rsize = result.size
        while idx < rsize
          op = result.unsafe_fetch(idx)
          case op.op
          when .jump?, .jump_if?, .jump_if_zero?
            result.unsafe_put(idx, FlatOp.new(op.op, old_to_new.unsafe_fetch(op.a.to_i32).to_u32, op.b))
          when .branch_local_ge_u?, .branch_local_ge_u_imm?, .branch_local_lt_s_imm_zero?
            result.unsafe_put(idx, FlatOp.new(op.op, op.a, old_to_new.unsafe_fetch(op.b.to_i32).to_i64))
          end
          idx += 1
        end
      end

      new_br_tables = compiled.br_tables.empty? ? compiled.br_tables : compiled.br_tables.map { |tbl| tbl.map { |t| old_to_new.unsafe_fetch(t) } }
      new_try_tables = compiled.try_tables.empty? ? compiled.try_tables : compiled.try_tables.map { |tbl| tbl.map { |c| TryCatchEntry.new(c.kind, c.tag_idx, old_to_new.unsafe_fetch(c.target_pc)) } }

      CompiledFunction.new(
        ops: result.to_unsafe.to_slice(result.size),
        param_count: compiled.param_count,
        local_count: compiled.local_count,
        result_count: compiled.result_count,
        result_types: compiled.result_types,
        local_types: compiled.local_types,
        br_tables: new_br_tables,
        helper_ops: compiled.helper_ops,
        try_tables: new_try_tables
      )
    end
  end
end
