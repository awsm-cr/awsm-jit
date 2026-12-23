require "./context"
require "./optimizer"
require "awsm-asm"

# Native multi-tier WebAssembly JIT compiler, IR optimizer, and execution runtime.
#
# ```
# if Awsm::Runtime::JIT::AArch64Compiler.supported?
#   jit_fn = Awsm::Runtime::JIT::AArch64Compiler.compile(compiled_fn)
# end
# ```
module Awsm::Runtime::JIT
  # Sandboxed, Fiber-cooperative AArch64 (ARM64) Multi-Tier JIT Compiler.
  #
  # Compiles Tier 1 `CompiledFunction` flat bytecode directly to native ARM64 machine code:
  # - W^X executable memory (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS, `mprotect` on Linux)
  # - Explicit unsigned bounds checking on every linear memory load/store
  # - Explicit division-by-zero & `INT_MIN / -1` overflow checks
  # - Explicit call-depth protection (never overflows Fiber host stack)
  # - Cooperative Fiber preemption (`fuel` check on every loop back-edge and tail-call)
  # - Zero signal handlers, zero `setjmp`/`longjmp`: traps return cleanly to Crystal
  # - `Tier::Optimized`: 12 GPR locals (`X27`, `X28`, `X6..X15`) + 8 native FP locals (`D8..D15`) +
  #   typed Top-of-Stack register caching (`X5` / `D2`) + direct cross-function JIT calls
  #
  # ```
  # if Awsm::Runtime::JIT::AArch64Compiler.supported?
  #   jit_fn = Awsm::Runtime::JIT::AArch64Compiler.compile(
  #     compiled_fn,
  #     tier: Awsm::Runtime::JIT::Tier::Optimized,
  #   )
  # end
  # ```
  # :nodoc:
  module AArch64Compiler
    alias Asm = AArch64Assembler
    alias Cond = AArch64Assembler::Cond

    # Pinned register assignments (AAPCS64 callee-saved)
    REG_CTX       = Asm::X19
    REG_VSP       = Asm::X20
    REG_LOCALS    = Asm::X21
    REG_FUEL      = Asm::X22
    REG_MEM_BASE  = Asm::X23
    REG_MEM_SIZE  = Asm::X24
    REG_DEPTH     = Asm::X25
    REG_MAX_DEPTH = Asm::X26

    # Top-of-Stack (TOS) register cache (never live across branches, yields, or calls)
    REG_TOS = Asm::X5
    FPR_TOS = Asm::D2

    # Hardware register pools for Tier::Optimized locals
    # GPRs: X27, X28 are callee-saved; X6..X15 are caller-saved (preserved in yield_stub & spilled around calls)
    GPR_POOL = StaticArray[
      Asm::X27, Asm::X28, Asm::X14, Asm::X15, Asm::X13, Asm::X12,
      Asm::X11, Asm::X10, Asm::X9, Asm::X8, Asm::X7, Asm::X6,
    ]
    # FPRs: D8..D15 are AAPCS64 callee-saved (zero yield_stub overhead; saved in outer prologue iff used!)
    FPR_POOL = StaticArray[
      Asm::D8, Asm::D9, Asm::D10, Asm::D11, Asm::D12, Asm::D13, Asm::D14, Asm::D15,
    ]

    # Context field byte offsets (matches JitContext in context.cr)
    OFF_MEM_BASE        =   0
    OFF_MEM_SIZE        =   8
    OFF_STACK_PTR       =  16
    OFF_LOCALS_PTR      =  24
    OFF_YIELD_FN        =  32
    OFF_FUEL            =  40
    OFF_TRAP_CODE       =  48
    OFF_CALL_DEPTH      =  52
    OFF_MAX_DEPTH       =  56
    OFF_CATCH_TARGET_PC =  60
    OFF_FUNC_TABLE      =  64
    OFF_GLOBALS_PTR     =  80
    OFF_GAS_USED        =  96
    OFF_GAS_LIMIT       = 104
    OFF_HELPER_FN       = 112

    @[AlwaysInline]
    private def self.op_gas_weight(op : FlatOpKind, is_trailing_return : Bool) : UInt32
      return 0_u32 if is_trailing_return
      case op
      when .local_inc_i32?, .local_add_local_i32?, .branch_local_ge_u?,
           .branch_local_ge_u_imm?, .branch_local_lt_s_imm_zero?
        4_u32
      when .local_get_local_get_i32_store?, .local_get_const_i32_store8?,
           .local_get_sub_const_i32?, .local_get_add_const_i32?,
           .local_get_local_get_i32_add?, .local_get_local_get_i32_mul?,
           .local_get_local_get_f64_add?, .local_get_local_get_f64_sub?,
           .local_get_local_get_f64_mul?
        3_u32
      when .local_get_i32_load?, .local_get_i32_load8_u?,
           .add_local_i32?, .shl_const_i32?, .f64_add_local?
        2_u32
      else
        1_u32
      end
    end

    FUEL_REFILL = 10_000_u32

    private enum TosKind : UInt8
      None
      Gpr
      Fpr
    end

    private class TosState
      property kind : TosKind = TosKind::None

      # Creates a new top-of-stack register cache tracker backed by assembler `a`.
      def initialize(@a : Asm)
      end

      # Spills any cached top-of-stack value to the virtual operand stack.
      @[AlwaysInline]
      def flush : Nil
        case @kind
        when .gpr?
          @a.str_post(REG_TOS, REG_VSP, 8)
          @kind = TosKind::None
        when .fpr?
          @a.str_d_post(FPR_TOS, REG_VSP, 8)
          @kind = TosKind::None
        end
      end

      # Pushes a GPR value onto the top-of-stack cache, flushing any prior cached value.
      @[AlwaysInline]
      def push_gpr(src : UInt32) : Nil
        flush
        @a.mov(REG_TOS, src) if src != REG_TOS
        @kind = TosKind::Gpr
      end

      # Pushes an FPR value onto the top-of-stack cache, flushing any prior cached value.
      @[AlwaysInline]
      def push_fpr(src : UInt32) : Nil
        flush
        @a.fmov_d(FPR_TOS, src) if src != FPR_TOS
        @kind = TosKind::Fpr
      end

      # Pops the top-of-stack value into GPR `dst`.
      @[AlwaysInline]
      def pop_gpr(dst : UInt32) : Nil
        case @kind
        when .gpr?
          @a.mov(dst, REG_TOS) if dst != REG_TOS
          @kind = TosKind::None
        when .fpr?
          @a.fmov_x_from_d(dst, FPR_TOS)
          @kind = TosKind::None
        else
          @a.ldr_pre(dst, REG_VSP, -8)
        end
      end

      # Pops the top-of-stack value into FPR `dst`.
      @[AlwaysInline]
      def pop_fpr(dst : UInt32) : Nil
        case @kind
        when .fpr?
          @a.fmov_d(dst, FPR_TOS) if dst != FPR_TOS
          @kind = TosKind::None
        when .gpr?
          @a.fmov_d_from_x(dst, REG_TOS)
          @kind = TosKind::None
        else
          @a.ldr_d_pre(dst, REG_VSP, -8)
        end
      end

      # Copies the top-of-stack value into GPR `dst` without popping it.
      @[AlwaysInline]
      def peek_gpr(dst : UInt32) : Nil
        case @kind
        when .gpr?
          @a.mov(dst, REG_TOS) if dst != REG_TOS
        when .fpr?
          @a.fmov_x_from_d(dst, FPR_TOS)
        else
          @a.sub_imm(Asm::X1, REG_VSP, 8_u32)
          @a.ldr(dst, Asm::X1, 0)
        end
      end

      # Copies the top-of-stack value into FPR `dst` without popping it.
      @[AlwaysInline]
      def peek_fpr(dst : UInt32) : Nil
        case @kind
        when .fpr?
          @a.fmov_d(dst, FPR_TOS) if dst != FPR_TOS
        when .gpr?
          @a.fmov_d_from_x(dst, REG_TOS)
        else
          @a.sub_imm(Asm::X1, REG_VSP, 8_u32)
          @a.ldr_d(dst, Asm::X1, 0)
        end
      end

      # Discards the top-of-stack value.
      @[AlwaysInline]
      def drop : Nil
        if @kind.none?
          @a.sub_imm(REG_VSP, REG_VSP, 8_u32)
        else
          @kind = TosKind::None
        end
      end
    end

    # Returns `true` when compiled for AArch64 on macOS (`darwin`) or Linux.
    def self.supported? : Bool
      {% if flag?(:aarch64) && (flag?(:darwin) || flag?(:linux)) %}
        true
      {% else %}
        false
      {% end %}
    end

    # Compiles a `CompiledFunction` into native AArch64 machine code wrapped in a `CompiledJitFunction`.
    #
    # - `compiled`: Flat bytecode `CompiledFunction` to lower.
    # - `self_func_idx`: Optional module-local function index for fast self-calls and self-tail-calls.
    # - `tier`: Optimization tier (`Tier::Baseline` or `Tier::Optimized`). Defaults to `Tier::Baseline`.
    # - `module_func_sigs`: Optional array of `{param_count, local_count}` per module function for direct cross-function JIT calls.
    # - `gas_metering`: When `true`, emits inline gas accounting and `TrapCode::GasExhausted` checks. Defaults to `false`.
    # - `memory64`: When `true`, enables 64-bit linear memory addressing. Defaults to `false`.
    #
    # Returns a `CompiledJitFunction`, or `nil` if the host is not supported, `compiled.local_count > 256`,
    # or any instruction is not lowered by the JIT backend (allowing clean fallback to FlatVM).
    #
    # ```
    # jit_fn = Awsm::Runtime::JIT::AArch64Compiler.compile(
    #   compiled_fn,
    #   tier: Awsm::Runtime::JIT::Tier::Optimized,
    # )
    # ```
    def self.compile(
      compiled : CompiledFunction,
      self_func_idx : UInt32? = nil,
      tier : Tier = Tier::Baseline,
      module_func_sigs : Array({Int32, Int32})? = nil,
      gas_metering : Bool = false,
      memory64 : Bool = false,
    ) : CompiledJitFunction?
      return nil unless supported?
      return nil if compiled.local_count > 256 # Keep scaled offsets within imm12

      regalloc = tier.optimized?
      effective = regalloc ? Optimizer.optimize(compiled) : compiled
      ops = effective.ops
      a = Asm.new(ops.size * 6 + 128)
      tos = TosState.new(a)

      # Allocate hardware GPR and FPR registers to locals for Tier::Optimized
      gpr_map = Array(UInt32?).new(effective.local_count, nil)
      fpr_map = Array(UInt32?).new(effective.local_count, nil)
      used_gpr = 0
      used_fpr = 0
      if regalloc
        ltypes = effective.local_types
        effective.local_count.times do |li|
          if li < ltypes.size && ltypes[li].f64?
            if used_fpr < FPR_POOL.size
              fpr_map[li] = FPR_POOL[used_fpr]
              used_fpr += 1
            end
          elsif used_gpr < GPR_POOL.size
            gpr_map[li] = GPR_POOL[used_gpr]
            used_gpr += 1
          end
        end
      end

      # Precompute jump targets so TOS register cache flushes cleanly at every merge point
      jump_targets = Slice(Bool).new(ops.size + 1, false)
      ops.each do |instr|
        case instr.op
        when .jump?, .jump_if?, .jump_if_zero?
          t = instr.a.to_i32
          jump_targets[t] = true if t >= 0 && t <= ops.size
        when .branch_local_ge_u?, .branch_local_ge_u_imm?, .branch_local_lt_s_imm_zero?
          t = instr.b.to_i32
          jump_targets[t] = true if t >= 0 && t <= ops.size
        when .br_table?
          effective.br_tables[instr.a].each do |t|
            jump_targets[t] = true if t >= 0 && t <= ops.size
          end
        when .try_push?
          effective.try_tables[instr.a].each do |c|
            jump_targets[c.target_pc] = true if c.target_pc >= 0 && c.target_pc <= ops.size
          end
        end
      end

      # Collect unique catch landing PCs if this function uses try_table
      catch_pcs = [] of Int32
      unless effective.try_tables.empty?
        effective.try_tables.each do |tbl|
          tbl.each do |c|
            catch_pcs << c.target_pc unless catch_pcs.includes?(c.target_pc)
          end
        end
      end

      # --- Outer Entry Prologue (called from Crystal or another JIT function with X0 = JitContext*) ---
      # Save callee-saved registers FP, LR, X19..X28 (12 regs = 96 bytes, 16-byte aligned)
      a.stp_pre(Asm::FP, Asm::LR, Asm::SP, -96)
      a.stp(Asm::X19, Asm::X20, Asm::SP, 16)
      a.stp(Asm::X21, Asm::X22, Asm::SP, 32)
      a.stp(Asm::X23, Asm::X24, Asm::SP, 48)
      a.stp(Asm::X25, Asm::X26, Asm::SP, 64)
      a.stp(Asm::X27, Asm::X28, Asm::SP, 80)

      # Save callee-saved D8..D15 (64 bytes, 16-byte aligned) if any f64 local is register-allocated
      if used_fpr > 0
        a.stp_d_pre(Asm::D8, Asm::D9, Asm::SP, -64)
        a.stp_d(Asm::D10, Asm::D11, Asm::SP, 16)
        a.stp_d(Asm::D12, Asm::D13, Asm::SP, 32)
        a.stp_d(Asm::D14, Asm::D15, Asm::SP, 48)
      end

      # Pin JitContext fields into callee-saved registers
      a.mov(REG_CTX, Asm::X0)
      a.ldr(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
      a.ldr(REG_MEM_SIZE, REG_CTX, OFF_MEM_SIZE)
      a.ldr(REG_VSP, REG_CTX, OFF_STACK_PTR)
      a.ldr(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
      a.ldr(REG_FUEL, REG_CTX, OFF_FUEL)
      a.ldr_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)
      a.ldr_w(REG_MAX_DEPTH, REG_CTX, OFF_MAX_DEPTH)

      # Pre-load register-allocated GPR & FPR locals from REG_LOCALS
      effective.local_count.times do |li|
        if r = gpr_map[li]
          a.ldr(r, REG_LOCALS, li * 8)
        elsif d = fpr_map[li]
          a.ldr_d(d, REG_LOCALS, li * 8)
        end
      end

      # Call internal body (so internal `ret` returns cleanly to outer epilogue,
      # and self-recursion can `bl body_start` without re-saving X19..X28 / D8..D15!)
      call_body_patch = a.pos
      a.bl(0) # patched to body_start

      # --- Outer Epilogue ---
      # Store updated VSP and fuel back to JitContext
      a.str(REG_VSP, REG_CTX, OFF_STACK_PTR)
      a.str(REG_FUEL, REG_CTX, OFF_FUEL)
      if used_fpr > 0
        a.ldp_d(Asm::D14, Asm::D15, Asm::SP, 48)
        a.ldp_d(Asm::D12, Asm::D13, Asm::SP, 32)
        a.ldp_d(Asm::D10, Asm::D11, Asm::SP, 16)
        a.ldp_d_post(Asm::D8, Asm::D9, Asm::SP, 64)
      end
      a.ldp(Asm::X27, Asm::X28, Asm::SP, 80)
      a.ldp(Asm::X25, Asm::X26, Asm::SP, 64)
      a.ldp(Asm::X23, Asm::X24, Asm::SP, 48)
      a.ldp(Asm::X21, Asm::X22, Asm::SP, 32)
      a.ldp(Asm::X19, Asm::X20, Asm::SP, 16)
      a.ldp_post(Asm::FP, Asm::LR, Asm::SP, 96)
      a.ret

      # --- Internal Function Body (called via `bl body_start`) ---
      body_start = a.pos
      a.code[call_body_patch] = 0x94000000_u32 | ((body_start - call_body_patch).to_u32 & 0x03FF_FFFF_u32)

      a.stp_pre(Asm::FP, Asm::LR, Asm::SP, -16)
      body_tail_entry = a.pos

      pc_to_native = Array(Int32).new(ops.size + 1, 0)
      branch_patches = [] of {Int32, Int32, Symbol, Cond?, UInt32}
      return_patches = [] of Int32
      trap_patches = [] of {Int32, TrapCode, Cond?, UInt32}
      yield_patches = [] of Int32

      ops.each_with_index do |instr, bc_pc|
        # Flush TOS cache before any control-flow merge target
        tos.flush if jump_targets[bc_pc]
        pc_to_native[bc_pc] = a.pos

        # Optional native JIT gas metering (zero instructions emitted when disabled!)
        if gas_metering
          weight = op_gas_weight(instr.op, bc_pc == ops.size - 1 && instr.op.return?)
          if weight > 0
            a.ldr(Asm::X0, REG_CTX, OFF_GAS_USED)
            a.add_imm(Asm::X0, Asm::X0, weight)
            a.str(Asm::X0, REG_CTX, OFF_GAS_USED)
            a.ldr(Asm::X1, REG_CTX, OFF_GAS_LIMIT)
            a.cmp(Asm::X0, Asm::X1)
            trap_patches << {a.pos, TrapCode::GasExhausted, Cond::HI, 0_u32}
            a.b_cond(Cond::HI, 0)
          end
        end

        case instr.op
        when .nop?, .reinterpret_nop?
          # Emit nothing!
        when .runtime_helper?, .try_push?, .try_pop?
          tos.flush
          helper_arg = case instr.op
                       when .try_push? then HELPER_TAG_TRY_PUSH | instr.a
                       when .try_pop?  then HELPER_TAG_TRY_POP
                       else                 instr.a
                       end
          effective.local_count.times do |li|
            if r = gpr_map[li]
              a.str(r, REG_LOCALS, li * 8) if r != Asm::X27 && r != Asm::X28
            end
          end
          a.str(REG_VSP, REG_CTX, OFF_STACK_PTR)
          a.str(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
          a.str(REG_FUEL, REG_CTX, OFF_FUEL)
          a.str_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)
          a.mov(Asm::X0, REG_CTX)
          a.mov_imm32(Asm::X1, helper_arg)
          a.ldr(Asm::X2, REG_CTX, OFF_HELPER_FN)
          a.blr(Asm::X2)
          a.ldr(REG_VSP, REG_CTX, OFF_STACK_PTR)
          a.ldr(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
          a.ldr(REG_MEM_SIZE, REG_CTX, OFF_MEM_SIZE)
          a.ldr(REG_FUEL, REG_CTX, OFF_FUEL)
          effective.local_count.times do |li|
            if r = gpr_map[li]
              a.ldr(r, REG_LOCALS, li * 8) if r != Asm::X27 && r != Asm::X28
            end
          end
          # If an exception was caught by a try_table in this function, jump to its landing pad!
          unless catch_pcs.empty?
            a.ldr_w(Asm::X0, REG_CTX, OFF_CATCH_TARGET_PC)
            a.mov_imm32(Asm::X1, 0xFFFF_FFFF_u32)
            a.cmp_w(Asm::X0, Asm::X1)
            skip_catch = a.pos
            a.b_cond(Cond::EQ, 0)
            a.str_w(Asm::X1, REG_CTX, OFF_CATCH_TARGET_PC) # reset to -1
            catch_pcs.each do |cpc|
              a.mov_imm32(Asm::X1, cpc.to_u32)
              a.cmp_w(Asm::X0, Asm::X1)
              branch_patches << {a.pos, cpc, :b_cond, Cond::EQ, 0_u32}
              a.b_cond(Cond::EQ, 0)
            end
            a.patch_b_cond(skip_catch, Cond::EQ, a.pos)
          end
          a.ldr_w(Asm::X0, REG_CTX, OFF_TRAP_CODE)
          skip_trap = a.pos
          a.cbz_w(Asm::X0, 0)
          return_patches << a.pos
          a.b(0)
          a.patch_cbz_w(skip_trap, Asm::X0, a.pos)
        when .unreachable?
          tos.flush
          trap_patches << {a.pos, TrapCode::Unreachable, nil, 0_u32}
          a.b(0)
        when .const64?
          tos.flush
          a.mov_imm64(REG_TOS, instr.b.unsafe_as(UInt64))
          tos.kind = TosKind::Gpr
        when .local_get?
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            tos.push_gpr(r)
          elsif d = fpr_map[idx]
            tos.push_fpr(d)
          else
            tos.flush
            a.ldr(REG_TOS, REG_LOCALS, idx * 8)
            tos.kind = TosKind::Gpr
          end
        when .local_set?
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            tos.pop_gpr(r)
          elsif d = fpr_map[idx]
            tos.pop_fpr(d)
          else
            tos.pop_gpr(Asm::X0)
            a.str(Asm::X0, REG_LOCALS, idx * 8)
          end
        when .local_tee?
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            tos.peek_gpr(r)
          elsif d = fpr_map[idx]
            tos.peek_fpr(d)
          else
            tos.peek_gpr(Asm::X0)
            a.str(Asm::X0, REG_LOCALS, idx * 8)
          end
        when .global_get?
          tos.flush
          a.ldr(Asm::X0, REG_CTX, OFF_GLOBALS_PTR)
          off = instr.a.to_i32 * 8
          if off <= 32760
            a.ldr(REG_TOS, Asm::X0, off)
          else
            a.mov_imm32(Asm::X1, off.to_u32)
            a.ldr_reg(REG_TOS, Asm::X0, Asm::X1)
          end
          tos.kind = TosKind::Gpr
        when .global_set?
          tos.pop_gpr(Asm::X1)
          a.ldr(Asm::X0, REG_CTX, OFF_GLOBALS_PTR)
          off = instr.a.to_i32 * 8
          if off <= 32760
            a.str(Asm::X1, Asm::X0, off)
          else
            a.mov_imm32(Asm::X2, off.to_u32)
            a.str_reg(Asm::X1, Asm::X0, Asm::X2)
          end
        when .memory_size?
          tos.flush
          a.lsr_imm(REG_TOS, REG_MEM_SIZE, 16_u32)
          tos.kind = TosKind::Gpr

          # --- Fused Super-Instructions (Tier::Optimized, ZERO virtual stack traffic!) ---
        when .local_inc_i32?
          delta = instr.b.to_i32!
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            if delta >= 0 && delta <= 4095
              a.add_w_imm(r, r, delta.to_u32)
            else
              a.mov_imm32(Asm::X0, delta.unsafe_as(UInt32))
              a.add_w(r, r, Asm::X0)
            end
          else
            a.ldr_w(Asm::X0, REG_LOCALS, idx * 8)
            if delta >= 0 && delta <= 4095
              a.add_w_imm(Asm::X0, Asm::X0, delta.to_u32)
            else
              a.mov_imm32(Asm::X1, delta.unsafe_as(UInt32))
              a.add_w(Asm::X0, Asm::X0, Asm::X1)
            end
            a.str(Asm::X0, REG_LOCALS, idx * 8)
          end
        when .local_add_local_i32?
          dst_i = (instr.a >> 16).to_i32
          src_i = (instr.a & 0xFFFF_u32).to_i32
          rd = gpr_map[dst_i]
          rs = gpr_map[src_i]
          if rd && rs
            a.add_w(rd, rd, rs)
          elsif rd
            a.ldr_w(Asm::X0, REG_LOCALS, src_i * 8)
            a.add_w(rd, rd, Asm::X0)
          elsif rs
            a.ldr_w(Asm::X0, REG_LOCALS, dst_i * 8)
            a.add_w(Asm::X0, Asm::X0, rs)
            a.str(Asm::X0, REG_LOCALS, dst_i * 8)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, dst_i * 8)
            a.ldr_w(Asm::X1, REG_LOCALS, src_i * 8)
            a.add_w(Asm::X0, Asm::X0, Asm::X1)
            a.str(Asm::X0, REG_LOCALS, dst_i * 8)
          end
        when .branch_local_ge_u?
          tos.flush
          la = (instr.a >> 16).to_i32
          lb = (instr.a & 0xFFFF_u32).to_i32
          target_bc = instr.b.to_i32
          ra = gpr_map[la] || (a.ldr_w(Asm::X0, REG_LOCALS, la * 8); Asm::X0)
          rb = gpr_map[lb] || (a.ldr_w(Asm::X1, REG_LOCALS, lb * 8); Asm::X1)
          a.cmp_w(ra, rb)
          branch_patches << {a.pos, target_bc, :b_cond, Cond::HS, 0_u32}
          a.b_cond(Cond::HS, 0)
        when .branch_local_ge_u_imm?
          tos.flush
          la = (instr.a & 0xFFFF_u32).to_i32
          imm = instr.a >> 16
          target_bc = instr.b.to_i32
          ra = gpr_map[la] || (a.ldr_w(Asm::X0, REG_LOCALS, la * 8); Asm::X0)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.pos, target_bc, :b_cond, Cond::HS, 0_u32}
          a.b_cond(Cond::HS, 0)
        when .branch_local_lt_s_imm_zero?
          tos.flush
          la = (instr.a & 0xFFFF_u32).to_i32
          imm = instr.a >> 16
          target_bc = instr.b.to_i32
          ra = gpr_map[la] || (a.ldr_w(Asm::X0, REG_LOCALS, la * 8); Asm::X0)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.pos, target_bc, :b_cond, Cond::GE, 0_u32}
          a.b_cond(Cond::GE, 0)
        when .local_get_sub_const_i32?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.sub_w_imm(REG_TOS, r, instr.b.to_u32!)
          else
            a.ldr_w(REG_TOS, REG_LOCALS, idx * 8)
            a.sub_w_imm(REG_TOS, REG_TOS, instr.b.to_u32!)
          end
          tos.kind = TosKind::Gpr
        when .local_get_add_const_i32?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.add_w_imm(REG_TOS, r, instr.b.to_u32!)
          else
            a.ldr_w(REG_TOS, REG_LOCALS, idx * 8)
            a.add_w_imm(REG_TOS, REG_TOS, instr.b.to_u32!)
          end
          tos.kind = TosKind::Gpr
        when .local_get_i32_load?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_w(Asm::X0, r)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, idx * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::X1, off)
            a.add(Asm::X0, Asm::X0, Asm::X1)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldr_w_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .local_get_local_get_i32_store?
          addr_i = (instr.a >> 16).to_i32
          val_i = (instr.a & 0xFFFF_u32).to_i32
          if ra = gpr_map[addr_i]
            a.mov_w(Asm::X0, ra)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, addr_i * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::X2, off)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          rv = gpr_map[val_i] || (a.ldr_w(Asm::X1, REG_LOCALS, val_i * 8); Asm::X1)
          a.str_w_reg(rv, REG_MEM_BASE, Asm::X0)
        when .local_get_i32_load8_u?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_w(Asm::X0, r)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, idx * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::X1, off)
            a.add(Asm::X0, Asm::X0, Asm::X1)
          end
          a.add_imm(Asm::X2, Asm::X0, 1_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldrb_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .local_get_const_i32_store8?
          addr_i = (instr.a & 0xFFFF_u32).to_i32
          val8 = (instr.a >> 16) & 0xFF_u32
          if ra = gpr_map[addr_i]
            a.mov_w(Asm::X0, ra)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, addr_i * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::X2, off)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 1_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          if val8 == 0
            a.strb_reg(Asm::XZR, REG_MEM_BASE, Asm::X0)
          else
            a.movz(Asm::X1, val8, 0_u32)
            a.strb_reg(Asm::X1, REG_MEM_BASE, Asm::X0)
          end
        when .local_get_local_get_i32_add?
          tos.flush
          la = (instr.a >> 16).to_i32; lb = (instr.a & 0xFFFF_u32).to_i32
          ra = gpr_map[la] || (a.ldr_w(Asm::X0, REG_LOCALS, la * 8); Asm::X0)
          rb = gpr_map[lb] || (a.ldr_w(Asm::X1, REG_LOCALS, lb * 8); Asm::X1)
          a.add_w(REG_TOS, ra, rb)
          tos.kind = TosKind::Gpr
        when .local_get_local_get_i32_mul?
          tos.flush
          la = (instr.a >> 16).to_i32; lb = (instr.a & 0xFFFF_u32).to_i32
          ra = gpr_map[la] || (a.ldr_w(Asm::X0, REG_LOCALS, la * 8); Asm::X0)
          rb = gpr_map[lb] || (a.ldr_w(Asm::X1, REG_LOCALS, lb * 8); Asm::X1)
          a.mul_w(REG_TOS, ra, rb)
          tos.kind = TosKind::Gpr
        when .local_get_local_get_f64_add?, .local_get_local_get_f64_sub?, .local_get_local_get_f64_mul?
          tos.flush
          la = (instr.a >> 16).to_i32; lb = (instr.a & 0xFFFF_u32).to_i32
          da = fpr_map[la] || begin
            if ra = gpr_map[la]
              a.fmov_d_from_x(Asm::D0, ra)
            else
              a.ldr_d(Asm::D0, REG_LOCALS, la * 8)
            end
            Asm::D0
          end
          db = fpr_map[lb] || begin
            if rb = gpr_map[lb]
              a.fmov_d_from_x(Asm::D1, rb)
            else
              a.ldr_d(Asm::D1, REG_LOCALS, lb * 8)
            end
            Asm::D1
          end
          case instr.op
          when .local_get_local_get_f64_add? then a.fadd_d(FPR_TOS, da, db)
          when .local_get_local_get_f64_sub? then a.fsub_d(FPR_TOS, da, db)
          else                                    a.fmul_d(FPR_TOS, da, db)
          end
          tos.kind = TosKind::Fpr
        when .add_local_i32?
          tos.pop_gpr(REG_TOS)
          idx = instr.a.to_i32
          rb = gpr_map[idx] || (a.ldr_w(Asm::X1, REG_LOCALS, idx * 8); Asm::X1)
          a.add_w(REG_TOS, REG_TOS, rb)
          tos.kind = TosKind::Gpr
        when .shl_const_i32?
          tos.pop_gpr(REG_TOS)
          a.lsl_w_imm(REG_TOS, REG_TOS, instr.b.to_u32! & 31_u32)
          tos.kind = TosKind::Gpr
        when .f64_add_local?
          tos.pop_fpr(FPR_TOS)
          idx = instr.a.to_i32
          db = fpr_map[idx] || begin
            if rb = gpr_map[idx]
              a.fmov_d_from_x(Asm::D1, rb)
            else
              a.ldr_d(Asm::D1, REG_LOCALS, idx * 8)
            end
            Asm::D1
          end
          a.fadd_d(FPR_TOS, FPR_TOS, db)
          tos.kind = TosKind::Fpr
        when .drop?
          tos.drop
        when .select?
          tos.pop_gpr(Asm::X2) # cond
          tos.pop_gpr(Asm::X1) # val2
          tos.pop_gpr(Asm::X0) # val1
          a.cmp_w_imm(Asm::X2, 0_u32)
          a.csel(REG_TOS, Asm::X0, Asm::X1, Cond::NE)
          tos.kind = TosKind::Gpr
        when .jump?
          tos.flush
          target_bc = instr.a.to_i32
          if target_bc <= bc_pc
            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)
          end
          branch_patches << {a.pos, target_bc, :b, nil, 0_u32}
          a.b(0)
        when .jump_if?
          target_bc = instr.a.to_i32
          tos.pop_gpr(Asm::X0)
          if target_bc <= bc_pc
            skip_branch = a.pos
            a.cbz_w(Asm::X0, 0)
            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)
            branch_patches << {a.pos, target_bc, :b, nil, 0_u32}
            a.b(0)
            a.patch_cbz_w(skip_branch, Asm::X0, a.pos)
          else
            branch_patches << {a.pos, target_bc, :cbnz_w, nil, Asm::X0}
            a.cbnz_w(Asm::X0, 0)
          end
        when .jump_if_zero?
          target_bc = instr.a.to_i32
          tos.pop_gpr(Asm::X0)
          branch_patches << {a.pos, target_bc, :cbz_w, nil, Asm::X0}
          a.cbz_w(Asm::X0, 0)
        when .br_table?
          tbl = effective.br_tables[instr.a]
          tos.pop_gpr(Asm::X0)
          if tbl.any? { |t| t <= bc_pc }
            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)
          end
          (0...(tbl.size - 1)).each do |case_i|
            if case_i <= 4095
              a.cmp_w_imm(Asm::X0, case_i.to_u32)
            else
              a.mov_imm32(Asm::X1, case_i.to_u32)
              a.cmp_w(Asm::X0, Asm::X1)
            end
            branch_patches << {a.pos, tbl[case_i], :b_cond, Cond::EQ, 0_u32}
            a.b_cond(Cond::EQ, 0)
          end
          branch_patches << {a.pos, tbl.last, :b, nil, 0_u32}
          a.b(0)
        when .return?
          tos.flush
          return_patches << a.pos
          a.b(0)

          # --- i32 arithmetic & bitwise ---
        when .i32_add?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.add_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_sub?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.sub_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_mul?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.mul_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_div_s?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.mov_imm32(Asm::X2, 0x8000_0000_u32)
          a.cmp_w(Asm::X0, Asm::X2)
          skip_ovf = a.pos
          a.b_cond(Cond::NE, 0)
          a.mov_imm32(Asm::X2, 0xFFFF_FFFF_u32)
          a.cmp_w(Asm::X1, Asm::X2)
          trap_patches << {a.pos, TrapCode::IntegerOverflow, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.patch_b_cond(skip_ovf, Cond::NE, a.pos)
          a.sdiv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_div_u?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.udiv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_rem_s?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.sdiv_w(Asm::X2, Asm::X0, Asm::X1)
          a.msub_w(REG_TOS, Asm::X2, Asm::X1, Asm::X0); tos.kind = TosKind::Gpr
        when .i32_rem_u?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.udiv_w(Asm::X2, Asm::X0, Asm::X1)
          a.msub_w(REG_TOS, Asm::X2, Asm::X1, Asm::X0); tos.kind = TosKind::Gpr
        when .i32_and?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.and_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_or?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.orr_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_xor?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.eor_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_shl?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.lslv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_shr_s?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.asrv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_shr_u?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.lsrv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_rotr?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.rorv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_rotl?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.neg_w(Asm::X1, Asm::X1)
          a.rorv_w(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i32_clz?
          tos.pop_gpr(Asm::X0)
          a.clz_w(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i32_ctz?
          tos.pop_gpr(Asm::X0)
          a.rbit_w(REG_TOS, Asm::X0)
          a.clz_w(REG_TOS, REG_TOS); tos.kind = TosKind::Gpr

          # --- i32 comparisons ---
        when .i32_eqz?
          tos.pop_gpr(Asm::X0)
          a.cmp_w_imm(Asm::X0, 0_u32)
          a.cset_w(REG_TOS, Cond::EQ); tos.kind = TosKind::Gpr
        when .i32_eq?, .i32_ne?, .i32_lt_s?, .i32_lt_u?, .i32_gt_s?, .i32_gt_u?,
             .i32_le_s?, .i32_le_u?, .i32_ge_s?, .i32_ge_u?
          cond = case instr.op
                 when .i32_eq?   then Cond::EQ
                 when .i32_ne?   then Cond::NE
                 when .i32_lt_s? then Cond::LT
                 when .i32_lt_u? then Cond::LO
                 when .i32_gt_s? then Cond::GT
                 when .i32_gt_u? then Cond::HI
                 when .i32_le_s? then Cond::LE
                 when .i32_le_u? then Cond::LS
                 when .i32_ge_s? then Cond::GE
                 else                 Cond::HS
                 end
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.cmp_w(Asm::X0, Asm::X1)
          a.cset_w(REG_TOS, cond); tos.kind = TosKind::Gpr

          # --- i64 arithmetic & comparisons ---
        when .i64_add?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.add(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_sub?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.sub(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_mul?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.mul(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_div_s?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.cmp_imm(Asm::X1, 0_u32)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.mov_imm64(Asm::X2, 0x8000_0000_0000_0000_u64)
          a.cmp(Asm::X0, Asm::X2)
          skip_ovf = a.pos
          a.b_cond(Cond::NE, 0)
          a.mov_imm64(Asm::X2, 0xFFFF_FFFF_FFFF_FFFF_u64)
          a.cmp(Asm::X1, Asm::X2)
          trap_patches << {a.pos, TrapCode::IntegerOverflow, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.patch_b_cond(skip_ovf, Cond::NE, a.pos)
          a.sdiv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_div_u?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.cmp_imm(Asm::X1, 0_u32)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.udiv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_rem_s?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.cmp_imm(Asm::X1, 0_u32)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.sdiv(Asm::X2, Asm::X0, Asm::X1)
          a.msub(REG_TOS, Asm::X2, Asm::X1, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_rem_u?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.cmp_imm(Asm::X1, 0_u32)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.udiv(Asm::X2, Asm::X0, Asm::X1)
          a.msub(REG_TOS, Asm::X2, Asm::X1, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_and?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.and_x(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_or?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.orr_x(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_xor?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.eor_x(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_shl?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.lslv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_shr_s?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.asrv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_shr_u?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.lsrv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_rotr?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.rorv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_rotl?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.neg_x(Asm::X1, Asm::X1)
          a.rorv(REG_TOS, Asm::X0, Asm::X1); tos.kind = TosKind::Gpr
        when .i64_clz?
          tos.pop_gpr(Asm::X0)
          a.clz_x(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_ctz?
          tos.pop_gpr(Asm::X0)
          a.rbit_x(REG_TOS, Asm::X0)
          a.clz_x(REG_TOS, REG_TOS); tos.kind = TosKind::Gpr
        when .i64_eqz?
          tos.pop_gpr(Asm::X0)
          a.cmp_imm(Asm::X0, 0_u32)
          a.cset_w(REG_TOS, Cond::EQ); tos.kind = TosKind::Gpr
        when .i64_eq?, .i64_ne?, .i64_lt_s?, .i64_lt_u?, .i64_gt_s?, .i64_gt_u?,
             .i64_le_s?, .i64_le_u?, .i64_ge_s?, .i64_ge_u?
          cond = case instr.op
                 when .i64_eq?   then Cond::EQ
                 when .i64_ne?   then Cond::NE
                 when .i64_lt_s? then Cond::LT
                 when .i64_lt_u? then Cond::LO
                 when .i64_gt_s? then Cond::GT
                 when .i64_gt_u? then Cond::HI
                 when .i64_le_s? then Cond::LE
                 when .i64_le_u? then Cond::LS
                 when .i64_ge_s? then Cond::GE
                 else                 Cond::HS
                 end
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.cmp(Asm::X0, Asm::X1)
          a.cset_w(REG_TOS, cond); tos.kind = TosKind::Gpr

          # --- Conversions ---
        when .i32_wrap_i64?
          tos.pop_gpr(Asm::X0)
          a.mov_w(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_extend_i32_s?
          tos.pop_gpr(Asm::X0)
          a.sxtw(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_extend_i32_u?
          tos.pop_gpr(Asm::X0)
          a.mov_w(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i32_extend8_s?
          tos.pop_gpr(Asm::X0)
          a.sxtb_w(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i32_extend16_s?
          tos.pop_gpr(Asm::X0)
          a.sxth_w(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_extend8_s?
          tos.pop_gpr(Asm::X0)
          a.sxtb_x(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_extend16_s?
          tos.pop_gpr(Asm::X0)
          a.sxth_x(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .i64_extend32_s?
          tos.pop_gpr(Asm::X0)
          a.sxtw(REG_TOS, Asm::X0); tos.kind = TosKind::Gpr
        when .f64_convert_i32_s?
          tos.pop_gpr(Asm::X0)
          a.scvtf_d_w(FPR_TOS, Asm::X0); tos.kind = TosKind::Fpr
        when .f64_convert_i32_u?
          tos.pop_gpr(Asm::X0)
          a.ucvtf_d_w(FPR_TOS, Asm::X0); tos.kind = TosKind::Fpr
        when .f64_convert_i64_s?
          tos.pop_gpr(Asm::X0)
          a.scvtf_d_x(FPR_TOS, Asm::X0); tos.kind = TosKind::Fpr
        when .f64_convert_i64_u?
          tos.pop_gpr(Asm::X0)
          a.ucvtf_d_x(FPR_TOS, Asm::X0); tos.kind = TosKind::Fpr
        when .f32_convert_i32_s?
          tos.pop_gpr(Asm::X0)
          a.scvtf_s_w(Asm::D0, Asm::X0)
          a.fmov_w_from_s(REG_TOS, Asm::D0); tos.kind = TosKind::Gpr
        when .f32_convert_i32_u?
          tos.pop_gpr(Asm::X0)
          a.ucvtf_s_w(Asm::D0, Asm::X0)
          a.fmov_w_from_s(REG_TOS, Asm::D0); tos.kind = TosKind::Gpr
        when .f32_demote_f64?
          tos.pop_fpr(Asm::D0)
          a.fcvt_s_d(Asm::D0, Asm::D0)
          a.fmov_w_from_s(REG_TOS, Asm::D0); tos.kind = TosKind::Gpr
        when .f64_promote_f32?
          tos.pop_gpr(Asm::X0)
          a.fmov_s_from_w(Asm::D0, Asm::X0)
          a.fcvt_d_s(FPR_TOS, Asm::D0); tos.kind = TosKind::Fpr

          # --- f32 arithmetic & comparisons (IEEE 754 NaN-exact) ---
        when .f32_add?, .f32_sub?, .f32_mul?, .f32_div?
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.fmov_s_from_w(Asm::D0, Asm::X0)
          a.fmov_s_from_w(Asm::D1, Asm::X1)
          case instr.op
          when .f32_add? then a.fadd_s(Asm::D0, Asm::D0, Asm::D1)
          when .f32_sub? then a.fsub_s(Asm::D0, Asm::D0, Asm::D1)
          when .f32_mul? then a.fmul_s(Asm::D0, Asm::D0, Asm::D1)
          else                a.fdiv_s(Asm::D0, Asm::D0, Asm::D1)
          end
          a.fmov_w_from_s(REG_TOS, Asm::D0); tos.kind = TosKind::Gpr
        when .f32_eq?, .f32_ne?, .f32_lt?, .f32_gt?, .f32_le?, .f32_ge?
          cond = case instr.op
                 when .f32_eq? then Cond::EQ
                 when .f32_ne? then Cond::NE
                 when .f32_lt? then Cond::MI
                 when .f32_gt? then Cond::GT
                 when .f32_le? then Cond::LS
                 else               Cond::GE
                 end
          tos.pop_gpr(Asm::X1); tos.pop_gpr(Asm::X0)
          a.fmov_s_from_w(Asm::D0, Asm::X0)
          a.fmov_s_from_w(Asm::D1, Asm::X1)
          a.fcmp_s(Asm::D0, Asm::D1)
          a.cset_w(REG_TOS, cond); tos.kind = TosKind::Gpr

          # --- f64 arithmetic & comparisons (native FP domain, IEEE 754 NaN-exact) ---
        when .f64_add?
          tos.pop_fpr(Asm::D1); tos.pop_fpr(Asm::D0)
          a.fadd_d(FPR_TOS, Asm::D0, Asm::D1); tos.kind = TosKind::Fpr
        when .f64_sub?
          tos.pop_fpr(Asm::D1); tos.pop_fpr(Asm::D0)
          a.fsub_d(FPR_TOS, Asm::D0, Asm::D1); tos.kind = TosKind::Fpr
        when .f64_mul?
          tos.pop_fpr(Asm::D1); tos.pop_fpr(Asm::D0)
          a.fmul_d(FPR_TOS, Asm::D0, Asm::D1); tos.kind = TosKind::Fpr
        when .f64_div?
          tos.pop_fpr(Asm::D1); tos.pop_fpr(Asm::D0)
          a.fdiv_d(FPR_TOS, Asm::D0, Asm::D1); tos.kind = TosKind::Fpr
        when .f64_eq?, .f64_ne?, .f64_lt?, .f64_gt?, .f64_le?, .f64_ge?
          cond = case instr.op
                 when .f64_eq? then Cond::EQ
                 when .f64_ne? then Cond::NE
                 when .f64_lt? then Cond::MI
                 when .f64_gt? then Cond::GT
                 when .f64_le? then Cond::LS
                 else               Cond::GE
                 end
          tos.pop_fpr(Asm::D1); tos.pop_fpr(Asm::D0)
          a.fcmp_d(Asm::D0, Asm::D1)
          a.cset_w(REG_TOS, cond); tos.kind = TosKind::Gpr

          # --- Sandboxed Linear Memory Load/Store (bounds-checked before every access!) ---
        when .i32_load?, .f32_load?, .i64_load32_u?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0) unless memory64
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldr_w_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .i64_load32_s?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldrsw_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .i32_store?, .f32_store?, .i64_store32?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X1) # value
          tos.pop_gpr(Asm::X0) # base
          a.mov_w(Asm::X0, Asm::X0) unless memory64
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.str_w_reg(Asm::X1, REG_MEM_BASE, Asm::X0)
        when .i64_load?, .f64_load?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 8_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldr_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .i64_store?, .f64_store?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X1)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 8_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.str_reg(Asm::X1, REG_MEM_BASE, Asm::X0)
        when .i32_load8_u?, .i64_load8_u?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 1_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldrb_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .i32_load8_s?, .i64_load8_s?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 1_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          if instr.op.i32_load8_s?
            a.ldrsb_w_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          else
            a.ldrsb_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          end
          tos.kind = TosKind::Gpr
        when .i32_load16_u?, .i64_load16_u?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 2_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldrh_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          tos.kind = TosKind::Gpr
        when .i32_load16_s?, .i64_load16_s?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 2_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          if instr.op.i32_load16_s?
            a.ldrsh_w_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          else
            a.ldrsh_reg(REG_TOS, REG_MEM_BASE, Asm::X0)
          end
          tos.kind = TosKind::Gpr
        when .i32_store8?, .i64_store8?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X1)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 1_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.strb_reg(Asm::X1, REG_MEM_BASE, Asm::X0)
        when .i32_store16?, .i64_store16?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::X1)
          tos.pop_gpr(Asm::X0)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 2_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.strh_reg(Asm::X1, REG_MEM_BASE, Asm::X0)

          # --- Direct Calls (Self-Recursion & Cross-Function Native JIT Calls!) ---
        when .call?
          tos.flush
          frame_bytes = (effective.local_count * 8).to_u32
          if self_func_idx && instr.a == self_func_idx
            # Fast self-recursion: native `bl body_start`
            a.cmp(REG_DEPTH, REG_MAX_DEPTH)
            trap_patches << {a.pos, TrapCode::CallStackOverflow, Cond::GE, 0_u32}
            a.b_cond(Cond::GE, 0)
            a.add_imm(REG_DEPTH, REG_DEPTH, 1_u32)

            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)

            # Spill caller's register-allocated GPR & FPR locals into caller's locals frame
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.str(r, REG_LOCALS, li * 8)
              elsif d = fpr_map[li]
                a.str_d(d, REG_LOCALS, li * 8)
              end
            end

            a.add_imm(REG_LOCALS, REG_LOCALS, frame_bytes) if frame_bytes > 0
            (effective.param_count - 1).downto(0) do |pi|
              if r = gpr_map[pi]
                a.ldr_pre(r, REG_VSP, -8)
              elsif d = fpr_map[pi]
                a.ldr_d_pre(d, REG_VSP, -8)
              else
                a.ldr_pre(Asm::X0, REG_VSP, -8)
                a.str(Asm::X0, REG_LOCALS, pi * 8)
              end
            end
            (effective.param_count...effective.local_count).each do |li|
              if r = gpr_map[li]
                a.movz(r, 0_u32, 0_u32)
              elsif d = fpr_map[li]
                a.fmov_d_from_x(d, Asm::XZR)
              else
                a.str(Asm::XZR, REG_LOCALS, li * 8)
              end
            end

            a.bl(body_start - a.pos)

            a.sub_imm(REG_LOCALS, REG_LOCALS, frame_bytes) if frame_bytes > 0
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.ldr(r, REG_LOCALS, li * 8)
              elsif d = fpr_map[li]
                a.ldr_d(d, REG_LOCALS, li * 8)
              end
            end
            a.sub_imm(REG_DEPTH, REG_DEPTH, 1_u32)

            a.ldr_w(Asm::X0, REG_CTX, OFF_TRAP_CODE)
            skip_trap = a.pos
            a.cbz_w(Asm::X0, 0)
            return_patches << a.pos
            a.b(0)
            a.patch_cbz_w(skip_trap, Asm::X0, a.pos)
          elsif module_func_sigs && instr.a < module_func_sigs.size && module_func_sigs[instr.a][0] >= 0 && module_func_sigs[instr.a][1] <= 256
            # Cross-function native JIT call via JitContext#func_table[fidx]
            callee_params, callee_locals = module_func_sigs[instr.a]

            a.cmp(REG_DEPTH, REG_MAX_DEPTH)
            trap_patches << {a.pos, TrapCode::CallStackOverflow, Cond::GE, 0_u32}
            a.b_cond(Cond::GE, 0)
            a.add_imm(REG_DEPTH, REG_DEPTH, 1_u32)

            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)

            # Spill caller-saved GPR locals (X6..X15); callee preserves X19..X28 & D8..D15!
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.str(r, REG_LOCALS, li * 8) if r != Asm::X27 && r != Asm::X28
              end
            end

            # Populate callee locals frame at X2 = REG_LOCALS + frame_bytes
            if frame_bytes > 0
              a.add_imm(Asm::X2, REG_LOCALS, frame_bytes)
            else
              a.mov(Asm::X2, REG_LOCALS)
            end
            (callee_params - 1).downto(0) do |pi|
              a.ldr_pre(Asm::X0, REG_VSP, -8)
              a.str(Asm::X0, Asm::X2, pi * 8)
            end
            (callee_params...callee_locals).each do |li|
              a.str(Asm::XZR, Asm::X2, li * 8)
            end

            # Sync JitContext for callee
            a.str(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.str(Asm::X2, REG_CTX, OFF_LOCALS_PTR)
            a.str(REG_FUEL, REG_CTX, OFF_FUEL)
            a.str_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)

            # Load target entry = ctx->func_table[instr.a] and invoke target(REG_CTX)
            a.ldr(Asm::X1, REG_CTX, OFF_FUNC_TABLE)
            a.mov_imm32(Asm::X2, instr.a * 8_u32)
            a.ldr_reg(Asm::X1, Asm::X1, Asm::X2)
            a.mov(Asm::X0, REG_CTX)
            a.blr(Asm::X1)

            # Restore caller state from JitContext
            a.ldr(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.ldr(REG_FUEL, REG_CTX, OFF_FUEL)
            a.str(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
            a.sub_imm(REG_DEPTH, REG_DEPTH, 1_u32)
            a.str_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)

            # Reload caller-saved GPR locals (X6..X15)
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.ldr(r, REG_LOCALS, li * 8) if r != Asm::X27 && r != Asm::X28
              end
            end

            # Propagate trap if callee trapped
            a.ldr_w(Asm::X0, REG_CTX, OFF_TRAP_CODE)
            skip_trap = a.pos
            a.cbz_w(Asm::X0, 0)
            return_patches << a.pos
            a.b(0)
            a.patch_cbz_w(skip_trap, Asm::X0, a.pos)
          else
            # Host import or external Wasm function call via RuntimeHelper trampoline!
            a.cmp(REG_DEPTH, REG_MAX_DEPTH)
            trap_patches << {a.pos, TrapCode::CallStackOverflow, Cond::GE, 0_u32}
            a.b_cond(Cond::GE, 0)
            a.add_imm(REG_DEPTH, REG_DEPTH, 1_u32)
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.str(r, REG_LOCALS, li * 8) if r != Asm::X27 && r != Asm::X28
              end
            end
            a.str(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.str(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
            a.str(REG_FUEL, REG_CTX, OFF_FUEL)
            a.str_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)
            a.mov(Asm::X0, REG_CTX)
            a.mov_imm32(Asm::X1, HELPER_TAG_HOST_CALL | instr.a)
            a.ldr(Asm::X2, REG_CTX, OFF_HELPER_FN)
            a.blr(Asm::X2)
            a.ldr(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.ldr(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
            a.ldr(REG_MEM_SIZE, REG_CTX, OFF_MEM_SIZE)
            a.ldr(REG_FUEL, REG_CTX, OFF_FUEL)
            a.sub_imm(REG_DEPTH, REG_DEPTH, 1_u32)
            a.str_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.ldr(r, REG_LOCALS, li * 8) if r != Asm::X27 && r != Asm::X28
              end
            end
            a.ldr_w(Asm::X0, REG_CTX, OFF_TRAP_CODE)
            skip_trap = a.pos
            a.cbz_w(Asm::X0, 0)
            return_patches << a.pos
            a.b(0)
            a.patch_cbz_w(skip_trap, Asm::X0, a.pos)
          end

          # --- Direct Self Tail-Call (O(1) stack space, native `b`, cooperative yield!) ---
        when .return_call?
          tos.flush
          if self_func_idx && instr.a == self_func_idx
            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)

            (effective.param_count - 1).downto(0) do |pi|
              if r = gpr_map[pi]
                a.ldr_pre(r, REG_VSP, -8)
              elsif d = fpr_map[pi]
                a.ldr_d_pre(d, REG_VSP, -8)
              else
                a.ldr_pre(Asm::X0, REG_VSP, -8)
                a.str(Asm::X0, REG_LOCALS, pi * 8)
              end
            end
            (effective.param_count...effective.local_count).each do |li|
              if r = gpr_map[li]
                a.movz(r, 0_u32, 0_u32)
              elsif d = fpr_map[li]
                a.fmov_d_from_x(d, Asm::XZR)
              else
                a.str(Asm::XZR, REG_LOCALS, li * 8)
              end
            end
            a.b(body_tail_entry - a.pos)
          else
            # Non-self tail call via RuntimeHelper trampoline + return
            a.str(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.str(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
            a.str(REG_FUEL, REG_CTX, OFF_FUEL)
            a.str_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)
            a.mov(Asm::X0, REG_CTX)
            a.mov_imm32(Asm::X1, HELPER_TAG_HOST_CALL | instr.a)
            a.ldr(Asm::X2, REG_CTX, OFF_HELPER_FN)
            a.blr(Asm::X2)
            a.ldr(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.ldr(REG_FUEL, REG_CTX, OFF_FUEL)
            return_patches << a.pos
            a.b(0)
          end
        else
          return nil
        end
      end

      tos.flush
      pc_to_native[ops.size] = a.pos

      # --- Internal Epilogue (shared return target) ---
      epilogue_pos = a.pos
      a.ldp_post(Asm::FP, Asm::LR, Asm::SP, 16)
      a.ret

      # --- Cooperative Fiber Yield Helper Stub ---
      # Called via `bl` when fuel <= 0; preserves X6..X15 (caller-saved locals) and X19..X28/D8..D15 (callee-saved)!
      yield_stub_pos = a.pos
      a.stp_pre(Asm::FP, Asm::LR, Asm::SP, -96)
      a.stp(Asm::X6, Asm::X7, Asm::SP, 16)
      a.stp(Asm::X8, Asm::X9, Asm::SP, 32)
      a.stp(Asm::X10, Asm::X11, Asm::SP, 48)
      a.stp(Asm::X12, Asm::X13, Asm::SP, 64)
      a.stp(Asm::X14, Asm::X15, Asm::SP, 80)
      a.mov(Asm::X0, REG_CTX)
      a.ldr(Asm::X1, REG_CTX, OFF_YIELD_FN)
      a.blr(Asm::X1)
      a.movz(REG_FUEL, FUEL_REFILL, 0_u32)
      a.ldp(Asm::X14, Asm::X15, Asm::SP, 80)
      a.ldp(Asm::X12, Asm::X13, Asm::SP, 64)
      a.ldp(Asm::X10, Asm::X11, Asm::SP, 48)
      a.ldp(Asm::X8, Asm::X9, Asm::SP, 32)
      a.ldp(Asm::X6, Asm::X7, Asm::SP, 16)
      a.ldp_post(Asm::FP, Asm::LR, Asm::SP, 96)
      a.ret

      # --- Trap Stubs (write trap_code to JitContext and return cleanly!) ---
      trap_targets = {} of TrapCode => Int32
      {TrapCode::Unreachable, TrapCode::DivisionByZero, TrapCode::IntegerOverflow,
       TrapCode::OutOfBoundsMemory, TrapCode::CallStackOverflow, TrapCode::GasExhausted}.each do |code|
        trap_targets[code] = a.pos
        a.movz(Asm::X0, code.value.to_u32, 0_u32)
        a.str_w(Asm::X0, REG_CTX, OFF_TRAP_CODE)
        a.b(epilogue_pos - a.pos)
      end

      # --- Patch all forward/backward branches, returns, yields, and traps ---
      branch_patches.each do |asm_idx, target_bc, kind, cond, reg|
        target_native = pc_to_native[target_bc]
        case kind
        when :b      then a.patch_b(asm_idx, target_native)
        when :b_cond then a.patch_b_cond(asm_idx, cond.not_nil!, target_native)
        when :cbz_w  then a.patch_cbz_w(asm_idx, reg, target_native)
        when :cbnz_w then a.patch_cbnz_w(asm_idx, reg, target_native)
        end
      end

      return_patches.each do |asm_idx|
        a.patch_b(asm_idx, epilogue_pos)
      end

      yield_patches.each do |asm_idx|
        rel = yield_stub_pos - asm_idx
        a.code[asm_idx] = 0x94000000_u32 | (rel.to_u32! & 0x03FF_FFFF_u32)
      end

      trap_patches.each do |asm_idx, code, cond, reg|
        target = trap_targets[code]
        if cond.nil?
          a.patch_b(asm_idx, target)
        elsif reg != 0_u32
          a.patch_cbz_w(asm_idx, reg, target)
        else
          a.patch_b_cond(asm_idx, cond, target)
        end
      end

      code_slice = a.to_slice
      raw_bytes = Pointer(UInt8).new(code_slice.to_unsafe.address).to_slice(code_slice.size * 4)
      buffer = ExecutableBuffer.new(raw_bytes)

      CompiledJitFunction.new(
        buffer: buffer,
        param_count: compiled.param_count,
        local_count: compiled.local_count,
        result_count: compiled.result_count,
        result_types: compiled.result_types
      )
    end
  end
end
