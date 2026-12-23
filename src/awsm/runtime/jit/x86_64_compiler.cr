require "./context"
require "awsm-asm"
require "./optimizer"

module Awsm::Runtime::JIT
  # Sandboxed, Fiber-cooperative x86_64 (AMD64) 2-Tier JIT Compiler for Linux & macOS x86_64.
  #
  # Implements the System V AMD64 ABI with identical JitContext layout and sandbox guarantees
  # as the AArch64 backend:
  # - W^X executable memory (`mmap(RW)` -> `mprotect(RX)` on Linux, `MAP_JIT` on macOS)
  # - Explicit unsigned bounds checking on every linear memory load/store
  # - Explicit division-by-zero & INT32_MIN/-1 overflow checks
  # - Explicit call-depth protection (never overflows Fiber host stack)
  # - Cooperative Fiber preemption (`fuel` check on every loop back-edge and tail-call)
  # - 2-Tier compilation:
  #   - `Tier::Baseline`: fast 1-pass stack-machine lowering
  #   - `Tier::Optimized`: IR optimizer + fused super-instructions + hardware register-allocated
  #     locals (`R8`, `R9`, `R10`, `R11` for locals 0..3)!
  module X86_64Compiler
    alias Asm = X86_64Assembler
    alias Cond = X86_64Assembler::Cond

    # Pinned System V AMD64 callee-saved registers
    REG_CTX      = Asm::R12 # JitContext*
    REG_VSP      = Asm::R13 # Virtual Wasm operand stack pointer
    REG_LOCALS   = Asm::R14 # Current function's locals frame pointer
    REG_FUEL     = Asm::R15 # Cooperative Fiber preemption fuel counter
    REG_MEM_BASE = Asm::RBX # Cached linear memory 0 base pointer

    # Register-allocated hot locals in Tier::Optimized (locals 0..3 -> R8..R11!)
    REG_LOCAL_0 = Asm::R8
    REG_LOCAL_1 = Asm::R9
    REG_LOCAL_2 = Asm::R10
    REG_LOCAL_3 = Asm::R11

    OFF_MEM_BASE   =  0
    OFF_MEM_SIZE   =  8
    OFF_STACK_PTR  = 16
    OFF_LOCALS_PTR = 24
    OFF_YIELD_FN   = 32
    OFF_FUEL       = 40
    OFF_TRAP_CODE  = 48
    OFF_CALL_DEPTH = 52
    OFF_MAX_DEPTH  = 56

    FUEL_REFILL = 10_000_i32

    def self.supported? : Bool
      {% if flag?(:x86_64) && (flag?(:linux) || flag?(:darwin)) %}
        true
      {% else %}
        false
      {% end %}
    end

    @[AlwaysInline]
    private def self.local_reg(idx : UInt32, regalloc : Bool) : UInt8?
      return nil unless regalloc
      case idx
      when 0_u32 then REG_LOCAL_0
      when 1_u32 then REG_LOCAL_1
      when 2_u32 then REG_LOCAL_2
      when 3_u32 then REG_LOCAL_3
      else            nil
      end
    end

    # Emit x86_64 machine code bytes (callable on ANY host architecture for cross-arch testing!).
    def self.emit_code(compiled : CompiledFunction, self_func_idx : UInt32? = nil, tier : Tier = Tier::Baseline) : Bytes?
      return nil if compiled.local_count > 256

      regalloc = tier.optimized?
      effective = regalloc ? Optimizer.optimize(compiled) : compiled
      ops = effective.ops
      a = Asm.new(ops.size * 12 + 128)
      num_reg_locals = regalloc ? Math.min(effective.local_count, 4) : 0

      # --- Outer Entry Prologue (System V AMD64: RDI = JitContext*) ---
      # Push 6 callee-saved regs (RBP, RBX, R12, R13, R14, R15) + 8-byte align pad -> RSP 16-byte aligned!
      a.push(Asm::RBP)
      a.mov(Asm::RBP, Asm::RSP)
      a.push(Asm::RBX)
      a.push(Asm::R12)
      a.push(Asm::R13)
      a.push(Asm::R14)
      a.push(Asm::R15)
      a.sub_imm(Asm::RSP, 8) # maintain 16-byte stack alignment before calls

      # Pin JitContext fields
      a.mov(REG_CTX, Asm::RDI)
      a.mov_load64(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
      a.mov_load64(REG_VSP, REG_CTX, OFF_STACK_PTR)
      a.mov_load64(REG_LOCALS, REG_CTX, OFF_LOCALS_PTR)
      a.mov_load64(REG_FUEL, REG_CTX, OFF_FUEL)

      # Load hot locals 0..3 into hardware registers R8..R11 for Tier::Optimized
      num_reg_locals.times do |li|
        a.mov_load64(local_reg(li.to_u32, true).not_nil!, REG_LOCALS, li * 8)
      end

      call_body_patch = a.call_rel32(0)

      # --- Outer Epilogue ---
      a.mov_store64(REG_CTX, OFF_STACK_PTR, REG_VSP)
      a.mov_store64(REG_CTX, OFF_FUEL, REG_FUEL)
      a.add_imm(Asm::RSP, 8)
      a.pop(Asm::R15)
      a.pop(Asm::R14)
      a.pop(Asm::R13)
      a.pop(Asm::R12)
      a.pop(Asm::RBX)
      a.pop(Asm::RBP)
      a.ret

      # --- Internal Function Body ---
      body_start = a.pos
      a.patch_rel32(call_body_patch, body_start)

      pc_to_native = Array(Int32).new(ops.size + 1, 0)
      branch_patches = [] of {Int32, Int32}
      return_patches = [] of Int32
      trap_patches = [] of {Int32, TrapCode}
      yield_patches = [] of Int32

      ops.each_with_index do |instr, bc_pc|
        pc_to_native[bc_pc] = a.pos

        case instr.op
        when .nop?
          # no-op
        when .unreachable?
          trap_patches << {a.jmp_rel32(0), TrapCode::Unreachable}
        when .const64?
          a.mov_imm64(Asm::RAX, instr.b.unsafe_as(UInt64))
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get?
          if r = local_reg(instr.a, regalloc)
            a.mov_store64(REG_VSP, 0, r)
          else
            a.mov_load64(Asm::RAX, REG_LOCALS, instr.a.to_i32 * 8)
            a.mov_store64(REG_VSP, 0, Asm::RAX)
          end
          a.add_imm(REG_VSP, 8)
        when .local_set?
          a.sub_imm(REG_VSP, 8)
          if r = local_reg(instr.a, regalloc)
            a.mov_load64(r, REG_VSP, 0)
          else
            a.mov_load64(Asm::RAX, REG_VSP, 0)
            a.mov_store64(REG_LOCALS, instr.a.to_i32 * 8, Asm::RAX)
          end
        when .local_tee?
          if r = local_reg(instr.a, regalloc)
            a.mov_load64(r, REG_VSP, -8)
          else
            a.mov_load64(Asm::RAX, REG_VSP, -8)
            a.mov_store64(REG_LOCALS, instr.a.to_i32 * 8, Asm::RAX)
          end
        when .drop?
          a.sub_imm(REG_VSP, 8)
        when .select?
          a.sub_imm(REG_VSP, 24)
          a.mov_load32(Asm::RCX, REG_VSP, 16) # cond
          a.mov_load64(Asm::RDX, REG_VSP, 8)  # val2
          a.mov_load64(Asm::RAX, REG_VSP, 0)  # val1
          a.test_w(Asm::RCX, Asm::RCX)
          a.cmovne(Asm::RDX, Asm::RAX)
          a.mov_store64(REG_VSP, 0, Asm::RDX)
          a.add_imm(REG_VSP, 8)

          # --- Fused Super-Instructions (Tier::Optimized, ZERO virtual stack traffic!) ---
        when .local_inc_i32?
          delta = instr.b.to_i32!
          if r = local_reg(instr.a, regalloc)
            a.mov_imm32(Asm::RAX, delta.unsafe_as(UInt32))
            a.add_w(r, Asm::RAX)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, instr.a.to_i32 * 8)
            a.mov_imm32(Asm::RCX, delta.unsafe_as(UInt32))
            a.add_w(Asm::RAX, Asm::RCX)
            a.mov_store64(REG_LOCALS, instr.a.to_i32 * 8, Asm::RAX)
          end
        when .local_add_local_i32?
          dst_i = instr.a >> 16
          src_i = instr.a & 0xFFFF_u32
          rd = local_reg(dst_i, regalloc)
          rs = local_reg(src_i, regalloc)
          if rd && rs
            a.add_w(rd, rs)
          else
            if rd
              a.mov_load32(Asm::RAX, REG_LOCALS, src_i.to_i32 * 8)
              a.add_w(rd, Asm::RAX)
            elsif rs
              a.mov_load32(Asm::RAX, REG_LOCALS, dst_i.to_i32 * 8)
              a.add_w(Asm::RAX, rs)
              a.mov_store64(REG_LOCALS, dst_i.to_i32 * 8, Asm::RAX)
            else
              a.mov_load32(Asm::RAX, REG_LOCALS, dst_i.to_i32 * 8)
              a.mov_load32(Asm::RCX, REG_LOCALS, src_i.to_i32 * 8)
              a.add_w(Asm::RAX, Asm::RCX)
              a.mov_store64(REG_LOCALS, dst_i.to_i32 * 8, Asm::RAX)
            end
          end
        when .branch_local_ge_u?
          la = instr.a >> 16
          lb = instr.a & 0xFFFF_u32
          target_bc = instr.b.to_i32
          ra = local_reg(la, regalloc) || (a.mov_load32(Asm::RAX, REG_LOCALS, la.to_i32 * 8); Asm::RAX)
          rb = local_reg(lb, regalloc) || (a.mov_load32(Asm::RCX, REG_LOCALS, lb.to_i32 * 8); Asm::RCX)
          a.cmp_w(ra, rb)
          branch_patches << {a.jcc_rel32(Cond::AE, 0), target_bc}
        when .branch_local_ge_u_imm?
          la = instr.a & 0xFFFF_u32
          imm = (instr.a >> 16).to_i32
          target_bc = instr.b.to_i32
          ra = local_reg(la, regalloc) || (a.mov_load32(Asm::RAX, REG_LOCALS, la.to_i32 * 8); Asm::RAX)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.jcc_rel32(Cond::AE, 0), target_bc}
        when .branch_local_lt_s_imm_zero?
          la = instr.a & 0xFFFF_u32
          imm = (instr.a >> 16).to_i32
          target_bc = instr.b.to_i32
          ra = local_reg(la, regalloc) || (a.mov_load32(Asm::RAX, REG_LOCALS, la.to_i32 * 8); Asm::RAX)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.jcc_rel32(Cond::GE, 0), target_bc}
        when .local_get_sub_const_i32?
          if r = local_reg(instr.a, regalloc)
            a.mov_w(Asm::RAX, r)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, instr.a.to_i32 * 8)
          end
          a.mov_imm32(Asm::RCX, instr.b.to_u32!)
          a.sub_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get_add_const_i32?
          if r = local_reg(instr.a, regalloc)
            a.mov_w(Asm::RAX, r)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, instr.a.to_i32 * 8)
          end
          a.mov_imm32(Asm::RCX, instr.b.to_u32!)
          a.add_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get_i32_load?
          if r = local_reg(instr.a, regalloc)
            a.mov_w(Asm::RAX, r)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, instr.a.to_i32 * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::RCX, off)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 4)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_load32_idx(Asm::RAX, REG_MEM_BASE, Asm::RAX)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get_local_get_i32_store?
          addr_i = instr.a >> 16
          val_i = instr.a & 0xFFFF_u32
          if ra = local_reg(addr_i, regalloc)
            a.mov_w(Asm::RAX, ra)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, addr_i.to_i32 * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::RCX, off)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 4)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          rv = local_reg(val_i, regalloc) || (a.mov_load32(Asm::RCX, REG_LOCALS, val_i.to_i32 * 8); Asm::RCX)
          a.mov_store32_idx(REG_MEM_BASE, Asm::RAX, rv)
        when .local_get_i32_load8_u?
          if r = local_reg(instr.a, regalloc)
            a.mov_w(Asm::RAX, r)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, instr.a.to_i32 * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::RCX, off)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 1)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.movzx_load8_idx(Asm::RAX, REG_MEM_BASE, Asm::RAX)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get_const_i32_store8?
          addr_i = instr.a & 0xFFFF_u32
          val8 = (instr.a >> 16) & 0xFF_u32
          if ra = local_reg(addr_i, regalloc)
            a.mov_w(Asm::RAX, ra)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, addr_i.to_i32 * 8)
          end
          off = instr.b.to_u64!
          if off != 0
            a.mov_imm64(Asm::RCX, off)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 1)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_imm32(Asm::RCX, val8)
          a.mov_store8_idx(REG_MEM_BASE, Asm::RAX, Asm::RCX)
        when .local_get_local_get_i32_add?
          la = instr.a >> 16; lb = instr.a & 0xFFFF_u32
          if ra = local_reg(la, regalloc)
            a.mov_w(Asm::RAX, ra)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, la.to_i32 * 8)
          end
          rb = local_reg(lb, regalloc) || (a.mov_load32(Asm::RCX, REG_LOCALS, lb.to_i32 * 8); Asm::RCX)
          a.add_w(Asm::RAX, rb)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get_local_get_i32_mul?
          la = instr.a >> 16; lb = instr.a & 0xFFFF_u32
          if ra = local_reg(la, regalloc)
            a.mov_w(Asm::RAX, ra)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, la.to_i32 * 8)
          end
          rb = local_reg(lb, regalloc) || (a.mov_load32(Asm::RCX, REG_LOCALS, lb.to_i32 * 8); Asm::RCX)
          a.imul_w(Asm::RAX, rb)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)
        when .local_get_local_get_f64_add?, .local_get_local_get_f64_sub?, .local_get_local_get_f64_mul?
          la = instr.a >> 16; lb = instr.a & 0xFFFF_u32
          ra = local_reg(la, regalloc) || (a.mov_load64(Asm::RAX, REG_LOCALS, la.to_i32 * 8); Asm::RAX)
          rb = local_reg(lb, regalloc) || (a.mov_load64(Asm::RCX, REG_LOCALS, lb.to_i32 * 8); Asm::RCX)
          a.movq_xmm_r64(Asm::XMM0, ra)
          a.movq_xmm_r64(Asm::XMM1, rb)
          case instr.op
          when .local_get_local_get_f64_add? then a.addsd(Asm::XMM0, Asm::XMM1)
          when .local_get_local_get_f64_sub? then a.subsd(Asm::XMM0, Asm::XMM1)
          else                                    a.mulsd(Asm::XMM0, Asm::XMM1)
          end
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, 0, Asm::RAX)
          a.add_imm(REG_VSP, 8)

          # --- Control Flow + Cooperative Fiber Preemption ---
        when .jump?
          target_bc = instr.a.to_i32
          if target_bc <= bc_pc
            a.sub_imm(REG_FUEL, 1)
            skip_yield = a.jcc_rel32(Cond::G, 0)
            yield_patches << a.call_rel32(0)
            a.patch_rel32(skip_yield, a.pos)
          end
          branch_patches << {a.jmp_rel32(0), target_bc}
        when .jump_if?
          target_bc = instr.a.to_i32
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RAX, REG_VSP, 0)
          a.test_w(Asm::RAX, Asm::RAX)
          if target_bc <= bc_pc
            skip_br = a.jcc_rel32(Cond::E, 0)
            a.sub_imm(REG_FUEL, 1)
            skip_yield = a.jcc_rel32(Cond::G, 0)
            yield_patches << a.call_rel32(0)
            a.patch_rel32(skip_yield, a.pos)
            branch_patches << {a.jmp_rel32(0), target_bc}
            a.patch_rel32(skip_br, a.pos)
          else
            branch_patches << {a.jcc_rel32(Cond::NE, 0), target_bc}
          end
        when .jump_if_zero?
          target_bc = instr.a.to_i32
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RAX, REG_VSP, 0)
          a.test_w(Asm::RAX, Asm::RAX)
          branch_patches << {a.jcc_rel32(Cond::E, 0), target_bc}
        when .return?
          return_patches << a.jmp_rel32(0)
          # --- i32 ALU ---
        when .i32_add?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.add_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_sub?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.sub_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_mul?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.imul_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_div_s?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.cmp_w_imm(Asm::RAX, Int32::MIN)
          skip_ovf = a.jcc_rel32(Cond::NE, 0)
          a.cmp_w_imm(Asm::RCX, -1)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::IntegerOverflow}
          a.patch_rel32(skip_ovf, a.pos)
          a.cdq
          a.idiv_w(Asm::RCX)
          a.mov_w(Asm::RAX, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_div_u?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.xor_w(Asm::RDX, Asm::RDX)
          a.div_w(Asm::RCX)
          a.mov_w(Asm::RAX, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_rem_s?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.cdq
          a.idiv_w(Asm::RCX)
          a.mov_w(Asm::RDX, Asm::RDX)
          a.mov_store64(REG_VSP, -8, Asm::RDX)
        when .i32_rem_u?
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.xor_w(Asm::RDX, Asm::RDX)
          a.div_w(Asm::RCX)
          a.mov_w(Asm::RDX, Asm::RDX)
          a.mov_store64(REG_VSP, -8, Asm::RDX)
        when .i32_and?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.and_w(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_or?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.or_w(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_xor?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.xor_w(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_shl?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.shl_w_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_shr_s?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.sar_w_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_shr_u?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.shr_w_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_rotr?
          a.sub_imm(REG_VSP, 8); a.mov_load32(Asm::RCX, REG_VSP, 0); a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.ror_w_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)

          # --- i32 comparisons ---
        when .i32_eqz?
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.test_w(Asm::RAX, Asm::RAX)
          a.setcc(Cond::E, Asm::RAX)
          a.movzx_r32_r8(Asm::RAX, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_eq?, .i32_ne?, .i32_lt_s?, .i32_lt_u?, .i32_gt_s?, .i32_gt_u?,
             .i32_le_s?, .i32_le_u?, .i32_ge_s?, .i32_ge_u?
          cc = case instr.op
               when .i32_eq?   then Cond::E
               when .i32_ne?   then Cond::NE
               when .i32_lt_s? then Cond::L
               when .i32_lt_u? then Cond::B
               when .i32_gt_s? then Cond::G
               when .i32_gt_u? then Cond::A
               when .i32_le_s? then Cond::LE
               when .i32_le_u? then Cond::BE
               when .i32_ge_s? then Cond::GE
               else                 Cond::AE
               end
          a.sub_imm(REG_VSP, 8)
          a.mov_load32(Asm::RCX, REG_VSP, 0)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.cmp_w(Asm::RAX, Asm::RCX)
          a.setcc(cc, Asm::RAX)
          a.movzx_r32_r8(Asm::RAX, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)

          # --- i64 ALU & comparisons ---
        when .i64_add?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.add(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_sub?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.sub(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_mul?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.imul(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_and?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.and_q(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_or?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.or_q(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_xor?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.xor_q(Asm::RAX, Asm::RCX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_shl?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.shl_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_shr_s?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.sar_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_shr_u?
          a.sub_imm(REG_VSP, 8); a.mov_load64(Asm::RCX, REG_VSP, 0); a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.shr_cl(Asm::RAX); a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_wrap_i64?
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_extend_i32_s?
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.movsxd(Asm::RAX, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_extend_i32_u?
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_convert_i32_s?
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          a.cvtsi2sd_w(Asm::XMM0, Asm::RAX)
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_convert_i32_u?
          a.mov_load32(Asm::RAX, REG_VSP, -8) # zero-extended to 64-bit non-negative int64
          a.cvtsi2sd_q(Asm::XMM0, Asm::RAX)
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, -8, Asm::RAX)

          # --- f64 arithmetic & comparisons (SSE2, IEEE 754 NaN-exact) ---
        when .f64_add?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          a.addsd(Asm::XMM0, Asm::XMM1)
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_sub?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          a.subsd(Asm::XMM0, Asm::XMM1)
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_mul?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          a.mulsd(Asm::XMM0, Asm::XMM1)
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_div?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          a.divsd(Asm::XMM0, Asm::XMM1)
          a.movq_r64_xmm(Asm::RAX, Asm::XMM0)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_eq?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          a.ucomisd(Asm::XMM0, Asm::XMM1)
          a.setcc(Cond::E, Asm::RAX)
          a.movzx_r32_r8(Asm::RAX, Asm::RAX)
          a.setcc(Cond::NP, Asm::RCX)
          a.movzx_r32_r8(Asm::RCX, Asm::RCX)
          a.and_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_ne?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          a.ucomisd(Asm::XMM0, Asm::XMM1)
          a.setcc(Cond::NE, Asm::RAX)
          a.movzx_r32_r8(Asm::RAX, Asm::RAX)
          a.setcc(Cond::P, Asm::RCX)
          a.movzx_r32_r8(Asm::RCX, Asm::RCX)
          a.or_w(Asm::RAX, Asm::RCX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .f64_gt?, .f64_ge?, .f64_lt?, .f64_le?
          a.sub_imm(REG_VSP, 8)
          a.mov_load64(Asm::RCX, REG_VSP, 0)
          a.mov_load64(Asm::RAX, REG_VSP, -8)
          a.movq_xmm_r64(Asm::XMM0, Asm::RAX)
          a.movq_xmm_r64(Asm::XMM1, Asm::RCX)
          case instr.op
          when .f64_gt?
            a.ucomisd(Asm::XMM0, Asm::XMM1)
            a.setcc(Cond::A, Asm::RAX)
          when .f64_ge?
            a.ucomisd(Asm::XMM0, Asm::XMM1)
            a.setcc(Cond::AE, Asm::RAX)
          when .f64_lt?
            a.ucomisd(Asm::XMM1, Asm::XMM0)
            a.setcc(Cond::A, Asm::RAX)
          else
            a.ucomisd(Asm::XMM1, Asm::XMM0)
            a.setcc(Cond::AE, Asm::RAX)
          end
          a.movzx_r32_r8(Asm::RAX, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)

          # --- Sandboxed Linear Memory Load/Store (bounds-checked against ctx->mem_size!) ---
        when .i32_load?
          offset = instr.b.unsafe_as(UInt64)
          a.mov_load32(Asm::RAX, REG_VSP, -8) # zero-extended u32 base -> u64
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 4)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_load32_idx(Asm::RAX, REG_MEM_BASE, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_store?
          offset = instr.b.unsafe_as(UInt64)
          a.sub_imm(REG_VSP, 16)
          a.mov_load32(Asm::RSI, REG_VSP, 8) # value
          a.mov_load32(Asm::RAX, REG_VSP, 0) # base (zero-extended)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 4)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_store32_idx(REG_MEM_BASE, Asm::RAX, Asm::RSI)
        when .i64_load?
          offset = instr.b.unsafe_as(UInt64)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 8)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_load64_idx(Asm::RAX, REG_MEM_BASE, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i64_store?
          offset = instr.b.unsafe_as(UInt64)
          a.sub_imm(REG_VSP, 16)
          a.mov_load64(Asm::RSI, REG_VSP, 8)
          a.mov_load32(Asm::RAX, REG_VSP, 0)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 8)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_store64_idx(REG_MEM_BASE, Asm::RAX, Asm::RSI)
        when .i32_load8_u?
          offset = instr.b.unsafe_as(UInt64)
          a.mov_load32(Asm::RAX, REG_VSP, -8)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 1)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.movzx_load8_idx(Asm::RAX, REG_MEM_BASE, Asm::RAX)
          a.mov_store64(REG_VSP, -8, Asm::RAX)
        when .i32_store8?
          offset = instr.b.unsafe_as(UInt64)
          a.sub_imm(REG_VSP, 16)
          a.mov_load32(Asm::RSI, REG_VSP, 8)
          a.mov_load32(Asm::RAX, REG_VSP, 0)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 1)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_store8_idx(REG_MEM_BASE, Asm::RAX, Asm::RSI)

          # --- Direct Self-Recursion (native `call rel32`, call-depth guarded!) ---
        when .call?
          return nil unless self_func_idx && instr.a == self_func_idx
          frame_bytes = effective.local_count * 8
          a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
          a.mov_load32(Asm::RCX, REG_CTX, OFF_MAX_DEPTH)
          a.cmp_w(Asm::RAX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::GE, 0), TrapCode::CallStackOverflow}
          a.add_imm(Asm::RAX, 1)
          a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)

          # Cooperative fuel check
          a.sub_imm(REG_FUEL, 1)
          skip_yield = a.jcc_rel32(Cond::G, 0)
          yield_patches << a.call_rel32(0)
          a.patch_rel32(skip_yield, a.pos)

          # Spill caller's register-allocated locals into caller's locals frame
          num_reg_locals.times do |li|
            a.mov_store64(REG_LOCALS, li * 8, local_reg(li.to_u32, true).not_nil!)
          end

          a.add_imm(REG_LOCALS, frame_bytes) if frame_bytes > 0
          (effective.param_count - 1).downto(0) do |pi|
            a.sub_imm(REG_VSP, 8)
            if r = local_reg(pi.to_u32, regalloc)
              a.mov_load64(r, REG_VSP, 0)
            else
              a.mov_load64(Asm::RAX, REG_VSP, 0)
              a.mov_store64(REG_LOCALS, pi * 8, Asm::RAX)
            end
          end
          (effective.param_count...effective.local_count).each do |li|
            if r = local_reg(li.to_u32, regalloc)
              a.xor_w(r, r)
            else
              a.xor_w(Asm::RAX, Asm::RAX)
              a.mov_store64(REG_LOCALS, li * 8, Asm::RAX)
            end
          end

          call_self = a.call_rel32(0)
          a.patch_rel32(call_self, body_start)

          a.sub_imm(REG_LOCALS, frame_bytes) if frame_bytes > 0
          # Restore caller's register-allocated locals
          num_reg_locals.times do |li|
            a.mov_load64(local_reg(li.to_u32, true).not_nil!, REG_LOCALS, li * 8)
          end

          a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
          a.sub_imm(Asm::RAX, 1)
          a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)

          a.mov_load32(Asm::RAX, REG_CTX, OFF_TRAP_CODE)
          a.test_w(Asm::RAX, Asm::RAX)
          skip_trap = a.jcc_rel32(Cond::E, 0)
          return_patches << a.jmp_rel32(0)
          a.patch_rel32(skip_trap, a.pos)

          # --- Direct Self Tail-Call (O(1) stack, native `jmp`, cooperative yield!) ---
        when .return_call?
          return nil unless self_func_idx && instr.a == self_func_idx
          a.sub_imm(REG_FUEL, 1)
          skip_yield = a.jcc_rel32(Cond::G, 0)
          yield_patches << a.call_rel32(0)
          a.patch_rel32(skip_yield, a.pos)

          (effective.param_count - 1).downto(0) do |pi|
            a.sub_imm(REG_VSP, 8)
            if r = local_reg(pi.to_u32, regalloc)
              a.mov_load64(r, REG_VSP, 0)
            else
              a.mov_load64(Asm::RAX, REG_VSP, 0)
              a.mov_store64(REG_LOCALS, pi * 8, Asm::RAX)
            end
          end
          (effective.param_count...effective.local_count).each do |li|
            if r = local_reg(li.to_u32, regalloc)
              a.xor_w(r, r)
            else
              a.xor_w(Asm::RAX, Asm::RAX)
              a.mov_store64(REG_LOCALS, li * 8, Asm::RAX)
            end
          end
          jmp_self = a.jmp_rel32(0)
          a.patch_rel32(jmp_self, body_start)
        else
          return nil
        end
      end

      pc_to_native[ops.size] = a.pos

      # --- Internal Epilogue ---
      epilogue_pos = a.pos
      a.ret

      # --- Cooperative Fiber Yield Stub (preserves R8..R11 & guarantees 16-byte RSP alignment!) ---
      yield_stub_pos = a.pos
      a.push(Asm::R8)
      a.push(Asm::R9)
      a.push(Asm::R10)
      a.push(Asm::R11)
      a.push(Asm::RBP)
      a.mov(Asm::RBP, Asm::RSP)
      a.and_imm8(Asm::RSP, -16_i8)
      a.mov(Asm::RDI, REG_CTX)
      a.mov_load64(Asm::RAX, REG_CTX, OFF_YIELD_FN)
      a.call_reg(Asm::RAX)
      a.mov(Asm::RSP, Asm::RBP)
      a.pop(Asm::RBP)
      a.pop(Asm::R11)
      a.pop(Asm::R10)
      a.pop(Asm::R9)
      a.pop(Asm::R8)
      a.mov_imm32(REG_FUEL, FUEL_REFILL.to_u32)
      a.ret

      # --- Trap Stubs ---
      trap_targets = {} of TrapCode => Int32
      {TrapCode::Unreachable, TrapCode::DivisionByZero, TrapCode::IntegerOverflow,
       TrapCode::OutOfBoundsMemory, TrapCode::CallStackOverflow}.each do |code|
        trap_targets[code] = a.pos
        a.mov_imm32(Asm::RAX, code.value.to_u32)
        a.mov_store32(REG_CTX, OFF_TRAP_CODE, Asm::RAX)
        jmp_ep = a.jmp_rel32(0)
        a.patch_rel32(jmp_ep, epilogue_pos)
      end

      # --- Patch all rel32 displacements ---
      branch_patches.each { |patch_pos, target_bc| a.patch_rel32(patch_pos, pc_to_native[target_bc]) }
      return_patches.each { |patch_pos| a.patch_rel32(patch_pos, epilogue_pos) }
      yield_patches.each { |patch_pos| a.patch_rel32(patch_pos, yield_stub_pos) }
      trap_patches.each { |patch_pos, code| a.patch_rel32(patch_pos, trap_targets[code]) }

      a.to_bytes
    end

    def self.compile(compiled : CompiledFunction, self_func_idx : UInt32? = nil, tier : Tier = Tier::Baseline) : CompiledJitFunction?
      return nil unless supported?
      bytes = emit_code(compiled, self_func_idx, tier)
      return nil unless bytes
      buffer = ExecutableBuffer.new(bytes)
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
