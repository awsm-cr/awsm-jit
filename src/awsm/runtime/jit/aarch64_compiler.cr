require "./context"
require "./optimizer"
require "awsm-asm"

module Awsm::Runtime::JIT
  # Sandboxed, Fiber-cooperative AArch64 (ARM64) Multi-Tier JIT Compiler.
  #
  # Compiles Tier 1 `CompiledFunction` flat bytecode directly to native ARM64 machine code:
  # - W^X executable memory (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS, `mprotect` on Linux)
  # - Explicit unsigned bounds checking on every linear memory load/store
  # - Explicit division-by-zero & INT_MIN/-1 overflow checks
  # - Explicit call-depth protection (never overflows Fiber host stack)
  # - Cooperative Fiber preemption (`fuel` check on every loop back-edge and tail-call)
  # - Zero signal handlers, zero `setjmp`/`longjmp`: traps return cleanly to Crystal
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

    # Hardware register-allocated hot locals for Tier::Optimized (locals 0..11)
    # X27, X28 are callee-saved; X6..X15 are caller-saved (spilled only around rare yield_stub & self-calls)
    REG_LOCAL_0  = Asm::X27
    REG_LOCAL_1  = Asm::X28
    REG_LOCAL_2  = Asm::X14
    REG_LOCAL_3  = Asm::X15
    REG_LOCAL_4  = Asm::X13
    REG_LOCAL_5  = Asm::X12
    REG_LOCAL_6  = Asm::X11
    REG_LOCAL_7  = Asm::X10
    REG_LOCAL_8  = Asm::X9
    REG_LOCAL_9  = Asm::X8
    REG_LOCAL_10 = Asm::X7
    REG_LOCAL_11 = Asm::X6

    @[AlwaysInline]
    private def self.local_reg(idx : UInt32, regalloc : Bool) : UInt32?
      return nil unless regalloc
      case idx
      when  0_u32 then REG_LOCAL_0
      when  1_u32 then REG_LOCAL_1
      when  2_u32 then REG_LOCAL_2
      when  3_u32 then REG_LOCAL_3
      when  4_u32 then REG_LOCAL_4
      when  5_u32 then REG_LOCAL_5
      when  6_u32 then REG_LOCAL_6
      when  7_u32 then REG_LOCAL_7
      when  8_u32 then REG_LOCAL_8
      when  9_u32 then REG_LOCAL_9
      when 10_u32 then REG_LOCAL_10
      when 11_u32 then REG_LOCAL_11
      else             nil
      end
    end

    # Context field byte offsets
    OFF_MEM_BASE   =  0
    OFF_MEM_SIZE   =  8
    OFF_STACK_PTR  = 16
    OFF_LOCALS_PTR = 24
    OFF_YIELD_FN   = 32
    OFF_FUEL       = 40
    OFF_TRAP_CODE  = 48
    OFF_CALL_DEPTH = 52
    OFF_MAX_DEPTH  = 56

    FUEL_REFILL = 10_000_u32

    def self.supported? : Bool
      {% if flag?(:aarch64) && (flag?(:darwin) || flag?(:linux)) %}
        true
      {% else %}
        false
      {% end %}
    end

    # Compile a `CompiledFunction` to native AArch64 machine code.
    # `self_func_idx` is this function's module-local index (for fast self-calls & tail calls).
    # Returns nil if any instruction is not yet lowered by the JIT (falls back cleanly to FlatVM).
    def self.compile(compiled : CompiledFunction, self_func_idx : UInt32? = nil, tier : Tier = Tier::Baseline) : CompiledJitFunction?
      return nil unless supported?
      return nil if compiled.local_count > 256 # Keep scaled offsets within imm12

      regalloc = tier.optimized?
      effective = regalloc ? Optimizer.optimize(compiled) : compiled
      ops = effective.ops
      a = Asm.new(ops.size * 6 + 96)
      num_reg_locals = regalloc ? Math.min(effective.local_count, 12) : 0

      # --- Outer Entry Prologue (called from Crystal with X0 = JitContext*) ---
      # Save callee-saved registers FP, LR, X19..X28 (12 regs = 96 bytes, 16-byte aligned)
      a.stp_pre(Asm::FP, Asm::LR, Asm::SP, -96)
      a.stp(Asm::X19, Asm::X20, Asm::SP, 16)
      a.stp(Asm::X21, Asm::X22, Asm::SP, 32)
      a.stp(Asm::X23, Asm::X24, Asm::SP, 48)
      a.stp(Asm::X25, Asm::X26, Asm::SP, 64)
      a.stp(Asm::X27, Asm::X28, Asm::SP, 80)

      # Pin JitContext fields into callee-saved registers
      a.mov(REG_CTX, Asm::X0)
      a.ldr(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
      a.ldr(REG_MEM_SIZE, REG_CTX, OFF_MEM_SIZE)
      a.ldr(REG_VSP, REG_CTX, OFF_STACK_PTR)
      a.ldr(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
      a.ldr(REG_FUEL, REG_CTX, OFF_FUEL)
      a.ldr_w(REG_DEPTH, REG_CTX, OFF_CALL_DEPTH)
      a.ldr_w(REG_MAX_DEPTH, REG_CTX, OFF_MAX_DEPTH)

      # Pre-load hot locals 0..3 into hardware registers for Tier::Optimized
      num_reg_locals.times do |li|
        a.ldr(local_reg(li.to_u32, true).not_nil!, REG_LOCALS, li * 8)
      end

      # Call internal body (so internal `ret` returns cleanly to outer epilogue,
      # and self-recursion can `bl body_start` without re-saving X19..X28!)
      call_body_patch = a.pos
      a.bl(0) # patched to body_start

      # --- Outer Epilogue ---
      # Store updated VSP and fuel back to JitContext
      a.str(REG_VSP, REG_CTX, OFF_STACK_PTR)
      a.str(REG_FUEL, REG_CTX, OFF_FUEL)
      # Restore callee-saved registers and return to Crystal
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

      # Save LR for internal calls (16-byte aligned frame)
      a.stp_pre(Asm::FP, Asm::LR, Asm::SP, -16)
      body_tail_entry = a.pos # Tail-calls jump right here (keeping the same FP/LR frame!)

      # Track bytecode PC -> native instruction offset for branch patching
      pc_to_native = Array(Int32).new(ops.size + 1, 0)
      branch_patches = [] of {Int32, Int32, Symbol, Cond?, UInt32} # {asm_idx, target_bc_pc, kind, cond, reg}
      return_patches = [] of Int32
      trap_patches = [] of {Int32, TrapCode, Cond?, UInt32} # {asm_idx, code, cond (nil = unconditional b, else b.cond/cbz), reg}
      yield_patches = [] of Int32                           # {asm_idx of b.le to yield helper}

      ops.each_with_index do |instr, bc_pc|
        pc_to_native[bc_pc] = a.pos

        case instr.op
        when .nop?
          # Emit nothing!
        when .unreachable?
          trap_patches << {a.pos, TrapCode::Unreachable, nil, 0_u32}
          a.b(0)
        when .const64?
          a.mov_imm64(Asm::X0, instr.b.unsafe_as(UInt64))
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get?
          if r = local_reg(instr.a, regalloc)
            a.str_post(r, REG_VSP, 8)
          else
            a.ldr(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
            a.str_post(Asm::X0, REG_VSP, 8)
          end
        when .local_set?
          if r = local_reg(instr.a, regalloc)
            a.ldr_pre(r, REG_VSP, -8)
          else
            a.ldr_pre(Asm::X0, REG_VSP, -8)
            a.str(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
          end
        when .local_tee?
          a.sub_imm(Asm::X1, REG_VSP, 8_u32)
          if r = local_reg(instr.a, regalloc)
            a.ldr(r, Asm::X1, 0)
          else
            a.ldr(Asm::X0, Asm::X1, 0)
            a.str(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
          end

          # --- Fused Super-Instructions (Tier::Optimized, ZERO virtual stack traffic!) ---
        when .local_inc_i32?
          delta = instr.b.to_i32!
          if r = local_reg(instr.a, regalloc)
            if delta >= 0 && delta <= 4095
              a.add_w_imm(r, r, delta.to_u32)
            else
              a.mov_imm32(Asm::X0, delta.unsafe_as(UInt32))
              a.add_w(r, r, Asm::X0)
            end
          else
            a.ldr_w(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
            if delta >= 0 && delta <= 4095
              a.add_w_imm(Asm::X0, Asm::X0, delta.to_u32)
            else
              a.mov_imm32(Asm::X1, delta.unsafe_as(UInt32))
              a.add_w(Asm::X0, Asm::X0, Asm::X1)
            end
            a.str(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
          end
        when .local_add_local_i32?
          dst_i = instr.a >> 16
          src_i = instr.a & 0xFFFF_u32
          rd = local_reg(dst_i, regalloc)
          rs = local_reg(src_i, regalloc)
          if rd && rs
            a.add_w(rd, rd, rs)
          elsif rd
            a.ldr_w(Asm::X0, REG_LOCALS, src_i.to_i32 * 8)
            a.add_w(rd, rd, Asm::X0)
          elsif rs
            a.ldr_w(Asm::X0, REG_LOCALS, dst_i.to_i32 * 8)
            a.add_w(Asm::X0, Asm::X0, rs)
            a.str(Asm::X0, REG_LOCALS, dst_i.to_i32 * 8)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, dst_i.to_i32 * 8)
            a.ldr_w(Asm::X1, REG_LOCALS, src_i.to_i32 * 8)
            a.add_w(Asm::X0, Asm::X0, Asm::X1)
            a.str(Asm::X0, REG_LOCALS, dst_i.to_i32 * 8)
          end
        when .branch_local_ge_u?
          la = instr.a >> 16
          lb = instr.a & 0xFFFF_u32
          target_bc = instr.b.to_i32
          ra = local_reg(la, regalloc) || (a.ldr_w(Asm::X0, REG_LOCALS, la.to_i32 * 8); Asm::X0)
          rb = local_reg(lb, regalloc) || (a.ldr_w(Asm::X1, REG_LOCALS, lb.to_i32 * 8); Asm::X1)
          a.cmp_w(ra, rb)
          branch_patches << {a.pos, target_bc, :b_cond, Cond::HS, 0_u32}
          a.b_cond(Cond::HS, 0)
        when .branch_local_ge_u_imm?
          la = instr.a & 0xFFFF_u32
          imm = instr.a >> 16
          target_bc = instr.b.to_i32
          ra = local_reg(la, regalloc) || (a.ldr_w(Asm::X0, REG_LOCALS, la.to_i32 * 8); Asm::X0)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.pos, target_bc, :b_cond, Cond::HS, 0_u32}
          a.b_cond(Cond::HS, 0)
        when .branch_local_lt_s_imm_zero?
          la = instr.a & 0xFFFF_u32
          imm = instr.a >> 16
          target_bc = instr.b.to_i32
          ra = local_reg(la, regalloc) || (a.ldr_w(Asm::X0, REG_LOCALS, la.to_i32 * 8); Asm::X0)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.pos, target_bc, :b_cond, Cond::GE, 0_u32}
          a.b_cond(Cond::GE, 0)
        when .local_get_sub_const_i32?
          if r = local_reg(instr.a, regalloc)
            a.sub_w_imm(Asm::X0, r, instr.b.to_u32!)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
            a.sub_w_imm(Asm::X0, Asm::X0, instr.b.to_u32!)
          end
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get_add_const_i32?
          if r = local_reg(instr.a, regalloc)
            a.add_w_imm(Asm::X0, r, instr.b.to_u32!)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
            a.add_w_imm(Asm::X0, Asm::X0, instr.b.to_u32!)
          end
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get_i32_load?
          if r = local_reg(instr.a, regalloc)
            a.mov_w(Asm::X0, r)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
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
          a.ldr_w_reg(Asm::X0, REG_MEM_BASE, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get_local_get_i32_store?
          addr_i = instr.a >> 16
          val_i = instr.a & 0xFFFF_u32
          if ra = local_reg(addr_i, regalloc)
            a.mov_w(Asm::X0, ra)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, addr_i.to_i32 * 8)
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
          rv = local_reg(val_i, regalloc) || (a.ldr_w(Asm::X1, REG_LOCALS, val_i.to_i32 * 8); Asm::X1)
          a.str_w_reg(rv, REG_MEM_BASE, Asm::X0)
        when .local_get_i32_load8_u?
          if r = local_reg(instr.a, regalloc)
            a.mov_w(Asm::X0, r)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, instr.a.to_i32 * 8)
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
          a.ldrb_reg(Asm::X0, REG_MEM_BASE, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get_const_i32_store8?
          addr_i = instr.a & 0xFFFF_u32
          val8 = (instr.a >> 16) & 0xFF_u32
          if ra = local_reg(addr_i, regalloc)
            a.mov_w(Asm::X0, ra)
          else
            a.ldr_w(Asm::X0, REG_LOCALS, addr_i.to_i32 * 8)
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
          la = instr.a >> 16; lb = instr.a & 0xFFFF_u32
          ra = local_reg(la, regalloc) || (a.ldr_w(Asm::X0, REG_LOCALS, la.to_i32 * 8); Asm::X0)
          rb = local_reg(lb, regalloc) || (a.ldr_w(Asm::X1, REG_LOCALS, lb.to_i32 * 8); Asm::X1)
          a.add_w(Asm::X0, ra, rb)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get_local_get_i32_mul?
          la = instr.a >> 16; lb = instr.a & 0xFFFF_u32
          ra = local_reg(la, regalloc) || (a.ldr_w(Asm::X0, REG_LOCALS, la.to_i32 * 8); Asm::X0)
          rb = local_reg(lb, regalloc) || (a.ldr_w(Asm::X1, REG_LOCALS, lb.to_i32 * 8); Asm::X1)
          a.mul_w(Asm::X0, ra, rb)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .local_get_local_get_f64_add?, .local_get_local_get_f64_sub?, .local_get_local_get_f64_mul?
          la = instr.a >> 16; lb = instr.a & 0xFFFF_u32
          ra = local_reg(la, regalloc) || (a.ldr(Asm::X0, REG_LOCALS, la.to_i32 * 8); Asm::X0)
          rb = local_reg(lb, regalloc) || (a.ldr(Asm::X1, REG_LOCALS, lb.to_i32 * 8); Asm::X1)
          a.fmov_d_from_x(Asm::D0, ra)
          a.fmov_d_from_x(Asm::D1, rb)
          case instr.op
          when .local_get_local_get_f64_add? then a.fadd_d(Asm::D0, Asm::D0, Asm::D1)
          when .local_get_local_get_f64_sub? then a.fsub_d(Asm::D0, Asm::D0, Asm::D1)
          else                                    a.fmul_d(Asm::D0, Asm::D0, Asm::D1)
          end
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .drop?
          a.sub_imm(REG_VSP, REG_VSP, 8_u32)
        when .select?
          # Stack: [val1, val2, cond] -> pop cond (X2), pop val2 (X1), pop val1 (X0)
          a.ldr_pre(Asm::X2, REG_VSP, -8)
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.cmp_w_imm(Asm::X2, 0_u32)
          a.csel(Asm::X0, Asm::X0, Asm::X1, Cond::NE)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .jump?
          target_bc = instr.a.to_i32
          # Cooperative Fiber preemption on backward branches (loops)!
          if target_bc <= bc_pc
            a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
            skip_yield = a.pos
            a.b_cond(Cond::GT, 0)
            # Call cooperative yield helper (bl yield_stub)
            yield_patches << a.pos
            a.bl(0)
            a.patch_b_cond(skip_yield, Cond::GT, a.pos)
          end
          branch_patches << {a.pos, target_bc, :b, nil, 0_u32}
          a.b(0)
        when .jump_if?
          target_bc = instr.a.to_i32
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          if target_bc <= bc_pc
            # Backward conditional branch: check fuel before jumping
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
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          branch_patches << {a.pos, target_bc, :cbz_w, nil, Asm::X0}
          a.cbz_w(Asm::X0, 0)
        when .return?
          return_patches << a.pos
          a.b(0)

          # --- i32 arithmetic & bitwise ---
        when .i32_add?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.add_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_sub?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.sub_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_mul?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mul_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_div_s?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          # Trap if divisor == 0
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          # Trap if dividend == INT32_MIN && divisor == -1
          a.mov_imm32(Asm::X2, 0x8000_0000_u32)
          a.cmp_w(Asm::X0, Asm::X2)
          skip_ovf = a.pos
          a.b_cond(Cond::NE, 0)
          a.mov_imm32(Asm::X2, 0xFFFF_FFFF_u32)
          a.cmp_w(Asm::X1, Asm::X2)
          trap_patches << {a.pos, TrapCode::IntegerOverflow, Cond::EQ, 0_u32}
          a.b_cond(Cond::EQ, 0)
          a.patch_b_cond(skip_ovf, Cond::NE, a.pos)
          a.sdiv_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_div_u?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.udiv_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_rem_s?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.sdiv_w(Asm::X2, Asm::X0, Asm::X1)
          a.msub_w(Asm::X0, Asm::X2, Asm::X1, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_rem_u?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          trap_patches << {a.pos, TrapCode::DivisionByZero, Cond::EQ, Asm::X1}
          a.cbz_w(Asm::X1, 0)
          a.udiv_w(Asm::X2, Asm::X0, Asm::X1)
          a.msub_w(Asm::X0, Asm::X2, Asm::X1, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_and?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.and_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_or?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.orr_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_xor?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.eor_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_shl?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.lslv_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_shr_s?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.asrv_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_shr_u?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.lsrv_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_rotr?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.rorv_w(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_clz?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.clz_w(Asm::X0, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_ctz?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.rbit_w(Asm::X0, Asm::X0)
          a.clz_w(Asm::X0, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)

          # --- i32 comparisons ---
        when .i32_eqz?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.cmp_w_imm(Asm::X0, 0_u32)
          a.cset_w(Asm::X0, Cond::EQ)
          a.str_post(Asm::X0, REG_VSP, 8)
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
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.cmp_w(Asm::X0, Asm::X1)
          a.cset_w(Asm::X0, cond)
          a.str_post(Asm::X0, REG_VSP, 8)

          # --- i64 arithmetic & comparisons ---
        when .i64_add?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.add(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_sub?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.sub(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_mul?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mul(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_and?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.and_x(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_or?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.orr_x(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_xor?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.eor_x(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_shl?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.lslv(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_shr_s?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.asrv(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_shr_u?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.lsrv(Asm::X0, Asm::X0, Asm::X1)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_eqz?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.cmp_imm(Asm::X0, 0_u32)
          a.cset_w(Asm::X0, Cond::EQ)
          a.str_post(Asm::X0, REG_VSP, 8)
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
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.cmp(Asm::X0, Asm::X1)
          a.cset_w(Asm::X0, cond)
          a.str_post(Asm::X0, REG_VSP, 8)

          # --- Conversions ---
        when .i32_wrap_i64?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mov_w(Asm::X0, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_extend_i32_s?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.sxtw(Asm::X0, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_extend_i32_u?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mov_w(Asm::X0, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .f64_convert_i32_s?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.scvtf_d_w(Asm::D0, Asm::X0)
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .f64_convert_i32_u?
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.ucvtf_d_w(Asm::D0, Asm::X0)
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)

          # --- f64 arithmetic & comparisons (IEEE 754 NaN-exact) ---
        when .f64_add?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.fmov_d_from_x(Asm::D0, Asm::X0)
          a.fmov_d_from_x(Asm::D1, Asm::X1)
          a.fadd_d(Asm::D0, Asm::D0, Asm::D1)
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .f64_sub?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.fmov_d_from_x(Asm::D0, Asm::X0)
          a.fmov_d_from_x(Asm::D1, Asm::X1)
          a.fsub_d(Asm::D0, Asm::D0, Asm::D1)
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .f64_mul?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.fmov_d_from_x(Asm::D0, Asm::X0)
          a.fmov_d_from_x(Asm::D1, Asm::X1)
          a.fmul_d(Asm::D0, Asm::D0, Asm::D1)
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .f64_div?
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.fmov_d_from_x(Asm::D0, Asm::X0)
          a.fmov_d_from_x(Asm::D1, Asm::X1)
          a.fdiv_d(Asm::D0, Asm::D0, Asm::D1)
          a.fmov_x_from_d(Asm::X0, Asm::D0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .f64_eq?, .f64_ne?, .f64_lt?, .f64_gt?, .f64_le?, .f64_ge?
          cond = case instr.op
                 when .f64_eq? then Cond::EQ
                 when .f64_ne? then Cond::NE
                 when .f64_lt? then Cond::MI
                 when .f64_gt? then Cond::GT
                 when .f64_le? then Cond::LS
                 else               Cond::GE
                 end
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.fmov_d_from_x(Asm::D0, Asm::X0)
          a.fmov_d_from_x(Asm::D1, Asm::X1)
          a.fcmp_d(Asm::D0, Asm::D1)
          a.cset_w(Asm::X0, cond)
          a.str_post(Asm::X0, REG_VSP, 8)

          # --- Sandboxed Linear Memory Load/Store (bounds-checked before every access!) ---
        when .i32_load?
          offset = instr.b.unsafe_as(UInt64)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mov_w(Asm::X0, Asm::X0) # zero-extend u32 base -> u64
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32) # end_addr = eff_addr + 4
          a.cmp(Asm::X2, REG_MEM_SIZE)       # unsigned compare end_addr > mem_size
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldr_w_reg(Asm::X0, REG_MEM_BASE, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_store?
          offset = instr.b.unsafe_as(UInt64)
          a.ldr_pre(Asm::X1, REG_VSP, -8) # value
          a.ldr_pre(Asm::X0, REG_VSP, -8) # base
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 4_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.str_w_reg(Asm::X1, REG_MEM_BASE, Asm::X0)
        when .i64_load?
          offset = instr.b.unsafe_as(UInt64)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 8_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldr_reg(Asm::X0, REG_MEM_BASE, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i64_store?
          offset = instr.b.unsafe_as(UInt64)
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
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
        when .i32_load8_u?
          offset = instr.b.unsafe_as(UInt64)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
          a.mov_w(Asm::X0, Asm::X0)
          if offset != 0
            a.mov_imm64(Asm::X2, offset)
            a.add(Asm::X0, Asm::X0, Asm::X2)
          end
          a.add_imm(Asm::X2, Asm::X0, 1_u32)
          a.cmp(Asm::X2, REG_MEM_SIZE)
          trap_patches << {a.pos, TrapCode::OutOfBoundsMemory, Cond::HI, 0_u32}
          a.b_cond(Cond::HI, 0)
          a.ldrb_reg(Asm::X0, REG_MEM_BASE, Asm::X0)
          a.str_post(Asm::X0, REG_VSP, 8)
        when .i32_store8?
          offset = instr.b.unsafe_as(UInt64)
          a.ldr_pre(Asm::X1, REG_VSP, -8)
          a.ldr_pre(Asm::X0, REG_VSP, -8)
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

          # --- Direct Self-Recursion (native `bl`, zero allocations, stack-depth guarded!) ---
        when .call?
          return nil unless self_func_idx && instr.a == self_func_idx
          frame_bytes = (compiled.local_count * 8).to_u32
          # Check call depth limit
          a.cmp(REG_DEPTH, REG_MAX_DEPTH)
          trap_patches << {a.pos, TrapCode::CallStackOverflow, Cond::GE, 0_u32}
          a.b_cond(Cond::GE, 0)
          a.add_imm(REG_DEPTH, REG_DEPTH, 1_u32)

          # Cooperative fuel check on recursive calls
          a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
          skip_yield = a.pos
          a.b_cond(Cond::GT, 0)
          yield_patches << a.pos
          a.bl(0)
          a.patch_b_cond(skip_yield, Cond::GT, a.pos)

          # Spill caller's register-allocated locals into caller's locals frame
          num_reg_locals.times do |li|
            a.str(local_reg(li.to_u32, true).not_nil!, REG_LOCALS, li * 8)
          end

          # Advance locals pointer to callee frame
          a.add_imm(REG_LOCALS, REG_LOCALS, frame_bytes) if frame_bytes > 0
          # Pop params in reverse order into callee locals[param_count - 1 .. 0]
          (effective.param_count - 1).downto(0) do |pi|
            if r = local_reg(pi.to_u32, regalloc)
              a.ldr_pre(r, REG_VSP, -8)
            else
              a.ldr_pre(Asm::X0, REG_VSP, -8)
              a.str(Asm::X0, REG_LOCALS, pi * 8)
            end
          end
          # Zero extra locals
          (effective.param_count...effective.local_count).each do |li|
            if r = local_reg(li.to_u32, regalloc)
              a.movz(r, 0_u32, 0_u32)
            else
              a.str(Asm::XZR, REG_LOCALS, li * 8)
            end
          end

          # Native ARM64 `bl body_start`
          a.bl(body_start - a.pos)

          # Restore locals pointer, caller's register-allocated locals & call depth
          a.sub_imm(REG_LOCALS, REG_LOCALS, frame_bytes) if frame_bytes > 0
          num_reg_locals.times do |li|
            a.ldr(local_reg(li.to_u32, true).not_nil!, REG_LOCALS, li * 8)
          end
          a.sub_imm(REG_DEPTH, REG_DEPTH, 1_u32)

          # Propagate trap if callee trapped
          a.ldr_w(Asm::X0, REG_CTX, OFF_TRAP_CODE)
          skip_trap = a.pos
          a.cbz_w(Asm::X0, 0)
          return_patches << a.pos
          a.b(0)
          a.patch_cbz_w(skip_trap, Asm::X0, a.pos)

          # --- Direct Self Tail-Call (O(1) stack space, native `b`, cooperative yield!) ---
        when .return_call?
          return nil unless self_func_idx && instr.a == self_func_idx
          # Cooperative fuel check so infinite tail recursion still yields to Crystal Fibers!
          a.subs_imm(REG_FUEL, REG_FUEL, 1_u32)
          skip_yield = a.pos
          a.b_cond(Cond::GT, 0)
          yield_patches << a.pos
          a.bl(0)
          a.patch_b_cond(skip_yield, Cond::GT, a.pos)

          # Pop params directly into the SAME locals frame (O(1) stack!)
          (effective.param_count - 1).downto(0) do |pi|
            if r = local_reg(pi.to_u32, regalloc)
              a.ldr_pre(r, REG_VSP, -8)
            else
              a.ldr_pre(Asm::X0, REG_VSP, -8)
              a.str(Asm::X0, REG_LOCALS, pi * 8)
            end
          end
          (effective.param_count...effective.local_count).each do |li|
            if r = local_reg(li.to_u32, regalloc)
              a.movz(r, 0_u32, 0_u32)
            else
              a.str(Asm::XZR, REG_LOCALS, li * 8)
            end
          end
          a.b(body_tail_entry - a.pos)
        else
          # Any instruction not lowered by JIT -> fall back cleanly to FlatVM!
          return nil
        end
      end

      pc_to_native[ops.size] = a.pos

      # --- Internal Epilogue (shared return target) ---
      epilogue_pos = a.pos
      a.ldp_post(Asm::FP, Asm::LR, Asm::SP, 16)
      a.ret

      # --- Cooperative Fiber Yield Helper Stub ---
      # Called via `bl` when fuel <= 0; preserves X6..X15 (reg-allocated locals 2..11) and X19..X28!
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
       TrapCode::OutOfBoundsMemory, TrapCode::CallStackOverflow}.each do |code|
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
        target_native = trap_targets[code]
        if cond.nil?
          a.patch_b(asm_idx, target_native)
        elsif reg != 0_u32 && cond == Cond::EQ
          a.patch_cbz_w(asm_idx, reg, target_native)
        else
          a.patch_b_cond(asm_idx, cond, target_native)
        end
      end

      buffer = ExecutableBuffer.new(a.to_slice)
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
