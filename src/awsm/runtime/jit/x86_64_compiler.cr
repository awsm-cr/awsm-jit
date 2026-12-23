require "./context"
require "awsm-asm"
require "./optimizer"

# Native multi-tier WebAssembly JIT compiler, IR optimizer, and execution runtime.
#
# ```
# bytes = Awsm::Runtime::JIT::X86_64Compiler.emit_code(compiled_fn)
# ```
module Awsm::Runtime::JIT
  # Sandboxed, Fiber-cooperative x86_64 (AMD64) 2-Tier JIT Compiler for Linux & macOS x86_64.
  #
  # Implements the System V AMD64 ABI with identical `JitContext` layout and sandbox guarantees
  # as the AArch64 backend:
  # - W^X executable memory (`mmap(RW)` -> `mprotect(RX)` on Linux, `MAP_JIT` on macOS)
  # - Explicit unsigned bounds checking on every linear memory load/store
  # - Explicit division-by-zero & `INT32_MIN / -1` overflow checks
  # - Explicit call-depth protection (never overflows Fiber host stack)
  # - Cooperative Fiber preemption (`fuel` check on every loop back-edge and tail-call)
  # - 2-Tier compilation:
  #   - `Tier::Baseline`: fast 1-pass stack-machine lowering
  #   - `Tier::Optimized`: IR optimizer + fused super-instructions + hardware GPR (`R8..R11`)
  #     & SSE2 FP (`XMM2..XMM6`) local register allocation + typed TOS register caching (`RDI`/`XMM7`)
  #     + direct cross-function JIT calls
  #
  # ```
  # if Awsm::Runtime::JIT::X86_64Compiler.supported?
  #   jit_fn = Awsm::Runtime::JIT::X86_64Compiler.compile(
  #     compiled_fn,
  #     tier: Awsm::Runtime::JIT::Tier::Optimized,
  #   )
  # end
  # ```
  # :nodoc:
  module X86_64Compiler
    alias Asm = X86_64Assembler
    alias Cond = X86_64Assembler::Cond

    # Pinned System V AMD64 callee-saved registers
    REG_CTX      = Asm::R12 # JitContext*
    REG_VSP      = Asm::R13 # Virtual Wasm operand stack pointer
    REG_LOCALS   = Asm::R14 # Current function's locals frame pointer
    REG_FUEL     = Asm::R15 # Cooperative Fiber preemption fuel counter
    REG_MEM_BASE = Asm::RBX # Cached linear memory 0 base pointer

    # Top-of-Stack (TOS) register cache (never live across branches, yields, or calls)
    REG_TOS = Asm::RDI
    FPR_TOS = Asm::XMM7

    # Hardware register pools for Tier::Optimized locals
    GPR_POOL = StaticArray[Asm::R8, Asm::R9, Asm::R10, Asm::R11]
    FPR_POOL = StaticArray[Asm::XMM2, Asm::XMM3, Asm::XMM4, Asm::XMM5, Asm::XMM6]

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
    private def self.op_gas_weight(op : FlatOpKind, is_trailing_return : Bool) : Int32
      return 0 if is_trailing_return
      case op
      when .local_inc_i32?, .local_add_local_i32?, .branch_local_ge_u?,
           .branch_local_ge_u_imm?, .branch_local_lt_s_imm_zero?
        4
      when .local_get_local_get_i32_store?, .local_get_const_i32_store8?,
           .local_get_sub_const_i32?, .local_get_add_const_i32?,
           .local_get_local_get_i32_add?, .local_get_local_get_i32_mul?,
           .local_get_local_get_f64_add?, .local_get_local_get_f64_sub?,
           .local_get_local_get_f64_mul?
        3
      when .local_get_i32_load?, .local_get_i32_load8_u?,
           .add_local_i32?, .shl_const_i32?, .f64_add_local?
        2
      else
        1
      end
    end

    FUEL_REFILL = 10_000_i32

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
          @a.mov_store64(REG_VSP, 0, REG_TOS)
          @a.add_imm(REG_VSP, 8)
          @kind = TosKind::None
        when .fpr?
          @a.movsd_store(REG_VSP, 0, FPR_TOS)
          @a.add_imm(REG_VSP, 8)
          @kind = TosKind::None
        end
      end

      # Pushes a 64-bit GPR value onto the top-of-stack cache, flushing any prior cached value.
      @[AlwaysInline]
      def push_gpr(src : UInt8) : Nil
        flush
        @a.mov(REG_TOS, src) if src != REG_TOS
        @kind = TosKind::Gpr
      end

      # Pushes an XMM floating-point value onto the top-of-stack cache, flushing any prior cached value.
      @[AlwaysInline]
      def push_fpr(src : UInt8) : Nil
        flush
        @a.movsd_reg(FPR_TOS, src) if src != FPR_TOS
        @kind = TosKind::Fpr
      end

      # Pops the 64-bit top-of-stack value into GPR `dst`.
      @[AlwaysInline]
      def pop_gpr(dst : UInt8) : Nil
        case @kind
        when .gpr?
          @a.mov(dst, REG_TOS) if dst != REG_TOS
          @kind = TosKind::None
        when .fpr?
          @a.movq_r64_xmm(dst, FPR_TOS)
          @kind = TosKind::None
        else
          @a.sub_imm(REG_VSP, 8)
          @a.mov_load64(dst, REG_VSP, 0)
        end
      end

      # Pops the lower 32 bits of the top-of-stack value (zero-extended) into GPR `dst`.
      @[AlwaysInline]
      def pop_gpr32(dst : UInt8) : Nil
        case @kind
        when .gpr?
          @a.mov_w(dst, REG_TOS)
          @kind = TosKind::None
        when .fpr?
          @a.movq_r64_xmm(dst, FPR_TOS)
          @a.mov_w(dst, dst)
          @kind = TosKind::None
        else
          @a.sub_imm(REG_VSP, 8)
          @a.mov_load32(dst, REG_VSP, 0)
        end
      end

      # Pops the top-of-stack value into XMM register `dst`.
      @[AlwaysInline]
      def pop_fpr(dst : UInt8) : Nil
        case @kind
        when .fpr?
          @a.movsd_reg(dst, FPR_TOS) if dst != FPR_TOS
          @kind = TosKind::None
        when .gpr?
          @a.movq_xmm_r64(dst, REG_TOS)
          @kind = TosKind::None
        else
          @a.sub_imm(REG_VSP, 8)
          @a.movsd_load(dst, REG_VSP, 0)
        end
      end

      # Copies the top-of-stack value into GPR `dst` without popping it.
      @[AlwaysInline]
      def peek_gpr(dst : UInt8) : Nil
        case @kind
        when .gpr?
          @a.mov(dst, REG_TOS) if dst != REG_TOS
        when .fpr?
          @a.movq_r64_xmm(dst, FPR_TOS)
        else
          @a.mov_load64(dst, REG_VSP, -8)
        end
      end

      # Copies the top-of-stack value into XMM register `dst` without popping it.
      @[AlwaysInline]
      def peek_fpr(dst : UInt8) : Nil
        case @kind
        when .fpr?
          @a.movsd_reg(dst, FPR_TOS) if dst != FPR_TOS
        when .gpr?
          @a.movq_xmm_r64(dst, REG_TOS)
        else
          @a.movsd_load(dst, REG_VSP, -8)
        end
      end

      # Discards the top-of-stack value.
      @[AlwaysInline]
      def drop : Nil
        if @kind.none?
          @a.sub_imm(REG_VSP, 8)
        else
          @kind = TosKind::None
        end
      end
    end

    # Returns `true` when compiled for x86_64 on Linux or macOS (`darwin`).
    def self.supported? : Bool
      {% if flag?(:x86_64) && (flag?(:linux) || flag?(:darwin)) %}
        true
      {% else %}
        false
      {% end %}
    end

    # Emits raw x86_64 machine code bytes for `compiled`.
    #
    # Callable on any host architecture (including AArch64) to support cross-architecture
    # code-generation testing without executing the emitted bytes.
    #
    # - `compiled`: Flat bytecode `CompiledFunction` to lower.
    # - `self_func_idx`: Optional module-local function index for fast self-calls and self-tail-calls.
    # - `tier`: Optimization tier (`Tier::Baseline` or `Tier::Optimized`). Defaults to `Tier::Baseline`.
    # - `module_func_sigs`: Optional array of `{param_count, local_count}` per module function for direct cross-function JIT calls.
    # - `gas_metering`: When `true`, emits inline gas accounting and `TrapCode::GasExhausted` checks. Defaults to `false`.
    # - `memory64`: When `true`, enables 64-bit linear memory addressing. Defaults to `false`.
    #
    # Returns the encoded x86_64 machine code `Bytes`, or `nil` if `compiled.local_count > 256`
    # or any instruction is not lowered by the x86_64 backend.
    #
    # ```
    # bytes = Awsm::Runtime::JIT::X86_64Compiler.emit_code(
    #   compiled_fn,
    #   tier: Awsm::Runtime::JIT::Tier::Optimized,
    # )
    # ```
    def self.emit_code(
      compiled : CompiledFunction,
      self_func_idx : UInt32? = nil,
      tier : Tier = Tier::Baseline,
      module_func_sigs : Array({Int32, Int32})? = nil,
      gas_metering : Bool = false,
      memory64 : Bool = false,
    ) : Bytes?
      return nil if compiled.local_count > 256

      regalloc = tier.optimized?
      effective = regalloc ? Optimizer.optimize(compiled) : compiled
      ops = effective.ops
      a = Asm.new(ops.size * 12 + 192)
      tos = TosState.new(a)

      # Allocate GPR & SSE2 FPR registers to locals for Tier::Optimized
      gpr_map = Array(UInt8?).new(effective.local_count, nil)
      fpr_map = Array(UInt8?).new(effective.local_count, nil)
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

      # Precompute jump targets so TOS cache flushes cleanly at every merge point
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

      catch_pcs = [] of Int32
      unless effective.try_tables.empty?
        effective.try_tables.each do |tbl|
          tbl.each do |c|
            catch_pcs << c.target_pc unless catch_pcs.includes?(c.target_pc)
          end
        end
      end

      # --- Outer Entry Prologue (System V AMD64: RDI = JitContext*) ---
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

      # Pre-load register-allocated GPR & FPR locals
      effective.local_count.times do |li|
        if r = gpr_map[li]
          a.mov_load64(r, REG_LOCALS, li * 8)
        elsif d = fpr_map[li]
          a.movsd_load(d, REG_LOCALS, li * 8)
        end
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
        tos.flush if jump_targets[bc_pc]
        pc_to_native[bc_pc] = a.pos

        # Optional native JIT gas metering (zero instructions emitted when disabled!)
        if gas_metering
          weight = op_gas_weight(instr.op, bc_pc == ops.size - 1 && instr.op.return?)
          if weight > 0
            a.mov_load64(Asm::RAX, REG_CTX, OFF_GAS_USED)
            a.add_imm(Asm::RAX, weight)
            a.mov_store64(REG_CTX, OFF_GAS_USED, Asm::RAX)
            a.mov_load64(Asm::RCX, REG_CTX, OFF_GAS_LIMIT)
            a.cmp(Asm::RAX, Asm::RCX)
            trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::GasExhausted}
          end
        end

        case instr.op
        when .nop?, .reinterpret_nop?
          # no-op
        when .runtime_helper?, .try_push?, .try_pop?
          tos.flush
          helper_arg = case instr.op
                       when .try_push? then HELPER_TAG_TRY_PUSH | instr.a
                       when .try_pop?  then HELPER_TAG_TRY_POP
                       else                 instr.a
                       end
          effective.local_count.times do |li|
            if r = gpr_map[li]
              a.mov_store64(REG_LOCALS, li * 8, r)
            elsif d = fpr_map[li]
              a.movsd_store(REG_LOCALS, li * 8, d)
            end
          end
          a.mov_store64(REG_CTX, OFF_STACK_PTR, REG_VSP)
          a.mov_store64(REG_CTX, OFF_LOCALS_PTR, REG_LOCALS)
          a.mov_store64(REG_CTX, OFF_FUEL, REG_FUEL)
          a.push(Asm::RBP)
          a.mov(Asm::RBP, Asm::RSP)
          a.and_imm8(Asm::RSP, -16_i8)
          a.mov(Asm::RDI, REG_CTX)
          a.mov_imm32(Asm::RSI, helper_arg)
          a.mov_load64(Asm::RAX, REG_CTX, OFF_HELPER_FN)
          a.call_reg(Asm::RAX)
          a.mov(Asm::RSP, Asm::RBP)
          a.pop(Asm::RBP)
          a.mov_load64(REG_VSP, REG_CTX, OFF_STACK_PTR)
          a.mov_load64(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
          a.mov_load64(REG_FUEL, REG_CTX, OFF_FUEL)
          effective.local_count.times do |li|
            if r = gpr_map[li]
              a.mov_load64(r, REG_LOCALS, li * 8)
            elsif d = fpr_map[li]
              a.movsd_load(d, REG_LOCALS, li * 8)
            end
          end
          unless catch_pcs.empty?
            a.mov_load32(Asm::RAX, REG_CTX, OFF_CATCH_TARGET_PC)
            a.cmp_w_imm(Asm::RAX, -1)
            skip_catch = a.jcc_rel32(Cond::E, 0)
            a.mov_imm32(Asm::RCX, 0xFFFF_FFFF_u32)
            a.mov_store32(REG_CTX, OFF_CATCH_TARGET_PC, Asm::RCX)
            catch_pcs.each do |cpc|
              a.cmp_w_imm(Asm::RAX, cpc)
              branch_patches << {a.jcc_rel32(Cond::E, 0), cpc}
            end
            a.patch_rel32(skip_catch, a.pos)
          end
          a.mov_load32(Asm::RAX, REG_CTX, OFF_TRAP_CODE)
          a.test_w(Asm::RAX, Asm::RAX)
          skip_trap = a.jcc_rel32(Cond::E, 0)
          return_patches << a.jmp_rel32(0)
          a.patch_rel32(skip_trap, a.pos)
        when .unreachable?
          tos.flush
          trap_patches << {a.jmp_rel32(0), TrapCode::Unreachable}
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
            a.mov_load64(REG_TOS, REG_LOCALS, idx * 8)
            tos.kind = TosKind::Gpr
          end
        when .local_set?
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            tos.pop_gpr(r)
          elsif d = fpr_map[idx]
            tos.pop_fpr(d)
          else
            tos.pop_gpr(Asm::RAX)
            a.mov_store64(REG_LOCALS, idx * 8, Asm::RAX)
          end
        when .local_tee?
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            tos.peek_gpr(r)
          elsif d = fpr_map[idx]
            tos.peek_fpr(d)
          else
            tos.peek_gpr(Asm::RAX)
            a.mov_store64(REG_LOCALS, idx * 8, Asm::RAX)
          end
        when .global_get?
          tos.flush
          a.mov_load64(Asm::RAX, REG_CTX, OFF_GLOBALS_PTR)
          a.mov_load64(REG_TOS, Asm::RAX, instr.a.to_i32 * 8)
          tos.kind = TosKind::Gpr
        when .global_set?
          tos.pop_gpr(Asm::RCX)
          a.mov_load64(Asm::RAX, REG_CTX, OFF_GLOBALS_PTR)
          a.mov_store64(Asm::RAX, instr.a.to_i32 * 8, Asm::RCX)
        when .memory_size?
          tos.flush
          a.mov_load64(REG_TOS, REG_CTX, OFF_MEM_SIZE)
          a.shr_imm(REG_TOS, 16_u8)
          tos.kind = TosKind::Gpr
        when .drop?
          tos.drop
        when .select?
          tos.pop_gpr32(Asm::RCX) # cond
          tos.pop_gpr(Asm::RDX)   # val2
          tos.pop_gpr(Asm::RAX)   # val1
          a.test_w(Asm::RCX, Asm::RCX)
          a.cmovne(Asm::RDX, Asm::RAX)
          a.mov(REG_TOS, Asm::RDX)
          tos.kind = TosKind::Gpr

          # --- Fused Super-Instructions (Tier::Optimized, ZERO virtual stack traffic!) ---
        when .local_inc_i32?
          delta = instr.b.to_i32!
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_imm32(Asm::RAX, delta.unsafe_as(UInt32))
            a.add_w(r, Asm::RAX)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, idx * 8)
            a.mov_imm32(Asm::RCX, delta.unsafe_as(UInt32))
            a.add_w(Asm::RAX, Asm::RCX)
            a.mov_store64(REG_LOCALS, idx * 8, Asm::RAX)
          end
        when .local_add_local_i32?
          dst_i = (instr.a >> 16).to_i32
          src_i = (instr.a & 0xFFFF_u32).to_i32
          rd = gpr_map[dst_i]
          rs = gpr_map[src_i]
          if rd && rs
            a.add_w(rd, rs)
          elsif rd
            a.mov_load32(Asm::RAX, REG_LOCALS, src_i * 8)
            a.add_w(rd, Asm::RAX)
          elsif rs
            a.mov_load32(Asm::RAX, REG_LOCALS, dst_i * 8)
            a.add_w(Asm::RAX, rs)
            a.mov_store64(REG_LOCALS, dst_i * 8, Asm::RAX)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, dst_i * 8)
            a.mov_load32(Asm::RCX, REG_LOCALS, src_i * 8)
            a.add_w(Asm::RAX, Asm::RCX)
            a.mov_store64(REG_LOCALS, dst_i * 8, Asm::RAX)
          end
        when .branch_local_ge_u?
          tos.flush
          la = (instr.a >> 16).to_i32
          lb = (instr.a & 0xFFFF_u32).to_i32
          target_bc = instr.b.to_i32
          ra = gpr_map[la] || (a.mov_load32(Asm::RAX, REG_LOCALS, la * 8); Asm::RAX)
          rb = gpr_map[lb] || (a.mov_load32(Asm::RCX, REG_LOCALS, lb * 8); Asm::RCX)
          a.cmp_w(ra, rb)
          branch_patches << {a.jcc_rel32(Cond::AE, 0), target_bc}
        when .branch_local_ge_u_imm?
          tos.flush
          la = (instr.a & 0xFFFF_u32).to_i32
          imm = (instr.a >> 16).to_i32
          target_bc = instr.b.to_i32
          ra = gpr_map[la] || (a.mov_load32(Asm::RAX, REG_LOCALS, la * 8); Asm::RAX)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.jcc_rel32(Cond::AE, 0), target_bc}
        when .branch_local_lt_s_imm_zero?
          tos.flush
          la = (instr.a & 0xFFFF_u32).to_i32
          imm = (instr.a >> 16).to_i32
          target_bc = instr.b.to_i32
          ra = gpr_map[la] || (a.mov_load32(Asm::RAX, REG_LOCALS, la * 8); Asm::RAX)
          a.cmp_w_imm(ra, imm)
          branch_patches << {a.jcc_rel32(Cond::GE, 0), target_bc}
        when .local_get_sub_const_i32?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_w(REG_TOS, r)
          else
            a.mov_load32(REG_TOS, REG_LOCALS, idx * 8)
          end
          a.mov_imm32(Asm::RCX, instr.b.to_u32!)
          a.sub_w(REG_TOS, Asm::RCX)
          tos.kind = TosKind::Gpr
        when .local_get_add_const_i32?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_w(REG_TOS, r)
          else
            a.mov_load32(REG_TOS, REG_LOCALS, idx * 8)
          end
          a.mov_imm32(Asm::RCX, instr.b.to_u32!)
          a.add_w(REG_TOS, Asm::RCX)
          tos.kind = TosKind::Gpr
        when .local_get_i32_load?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_w(Asm::RAX, r)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, idx * 8)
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
          a.mov_load32_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .local_get_local_get_i32_store?
          addr_i = (instr.a >> 16).to_i32
          val_i = (instr.a & 0xFFFF_u32).to_i32
          if ra = gpr_map[addr_i]
            a.mov_w(Asm::RAX, ra)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, addr_i * 8)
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
          rv = gpr_map[val_i] || (a.mov_load32(Asm::RCX, REG_LOCALS, val_i * 8); Asm::RCX)
          a.mov_store32_idx(REG_MEM_BASE, Asm::RAX, rv)
        when .local_get_i32_load8_u?
          tos.flush
          idx = instr.a.to_i32
          if r = gpr_map[idx]
            a.mov_w(Asm::RAX, r)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, idx * 8)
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
          a.movzx_load8_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .local_get_const_i32_store8?
          addr_i = (instr.a & 0xFFFF_u32).to_i32
          val8 = (instr.a >> 16) & 0xFF_u32
          if ra = gpr_map[addr_i]
            a.mov_w(Asm::RAX, ra)
          else
            a.mov_load32(Asm::RAX, REG_LOCALS, addr_i * 8)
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
          tos.flush
          la = (instr.a >> 16).to_i32; lb = (instr.a & 0xFFFF_u32).to_i32
          if ra = gpr_map[la]
            a.mov_w(REG_TOS, ra)
          else
            a.mov_load32(REG_TOS, REG_LOCALS, la * 8)
          end
          rb = gpr_map[lb] || (a.mov_load32(Asm::RCX, REG_LOCALS, lb * 8); Asm::RCX)
          a.add_w(REG_TOS, rb)
          tos.kind = TosKind::Gpr
        when .local_get_local_get_i32_mul?
          tos.flush
          la = (instr.a >> 16).to_i32; lb = (instr.a & 0xFFFF_u32).to_i32
          if ra = gpr_map[la]
            a.mov_w(REG_TOS, ra)
          else
            a.mov_load32(REG_TOS, REG_LOCALS, la * 8)
          end
          rb = gpr_map[lb] || (a.mov_load32(Asm::RCX, REG_LOCALS, lb * 8); Asm::RCX)
          a.imul_w(REG_TOS, rb)
          tos.kind = TosKind::Gpr
        when .local_get_local_get_f64_add?, .local_get_local_get_f64_sub?, .local_get_local_get_f64_mul?
          tos.flush
          la = (instr.a >> 16).to_i32; lb = (instr.a & 0xFFFF_u32).to_i32
          if da = fpr_map[la]
            a.movsd_reg(FPR_TOS, da)
          elsif ra = gpr_map[la]
            a.movq_xmm_r64(FPR_TOS, ra)
          else
            a.movsd_load(FPR_TOS, REG_LOCALS, la * 8)
          end
          db = fpr_map[lb] || begin
            if rb = gpr_map[lb]
              a.movq_xmm_r64(Asm::XMM1, rb)
            else
              a.movsd_load(Asm::XMM1, REG_LOCALS, lb * 8)
            end
            Asm::XMM1
          end
          case instr.op
          when .local_get_local_get_f64_add? then a.addsd(FPR_TOS, db)
          when .local_get_local_get_f64_sub? then a.subsd(FPR_TOS, db)
          else                                    a.mulsd(FPR_TOS, db)
          end
          tos.kind = TosKind::Fpr
        when .add_local_i32?
          tos.pop_gpr32(REG_TOS)
          idx = instr.a.to_i32
          rb = gpr_map[idx] || (a.mov_load32(Asm::RCX, REG_LOCALS, idx * 8); Asm::RCX)
          a.add_w(REG_TOS, rb)
          tos.kind = TosKind::Gpr
        when .shl_const_i32?
          tos.pop_gpr32(REG_TOS)
          a.shl_w_imm(REG_TOS, (instr.b & 31_i64).to_u8)
          tos.kind = TosKind::Gpr
        when .f64_add_local?
          tos.pop_fpr(FPR_TOS)
          idx = instr.a.to_i32
          db = fpr_map[idx] || begin
            if rb = gpr_map[idx]
              a.movq_xmm_r64(Asm::XMM1, rb)
            else
              a.movsd_load(Asm::XMM1, REG_LOCALS, idx * 8)
            end
            Asm::XMM1
          end
          a.addsd(FPR_TOS, db)
          tos.kind = TosKind::Fpr

          # --- Control Flow + Cooperative Fiber Preemption ---
        when .jump?
          tos.flush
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
          tos.pop_gpr32(Asm::RAX)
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
          tos.pop_gpr32(Asm::RAX)
          a.test_w(Asm::RAX, Asm::RAX)
          branch_patches << {a.jcc_rel32(Cond::E, 0), target_bc}
        when .br_table?
          tbl = effective.br_tables[instr.a]
          tos.pop_gpr32(Asm::RAX)
          if tbl.any? { |t| t <= bc_pc }
            a.sub_imm(REG_FUEL, 1)
            skip_yield = a.jcc_rel32(Cond::G, 0)
            yield_patches << a.call_rel32(0)
            a.patch_rel32(skip_yield, a.pos)
          end
          (0...(tbl.size - 1)).each do |case_i|
            a.cmp_w_imm(Asm::RAX, case_i)
            branch_patches << {a.jcc_rel32(Cond::E, 0), tbl[case_i]}
          end
          branch_patches << {a.jmp_rel32(0), tbl.last}
        when .return?
          tos.flush
          return_patches << a.jmp_rel32(0)

          # --- i32 ALU ---
        when .i32_add?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.add_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i32_sub?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.sub_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i32_mul?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.imul_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i32_div_s?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.cmp_w_imm(Asm::RAX, Int32::MIN)
          skip_ovf = a.jcc_rel32(Cond::NE, 0)
          a.cmp_w_imm(Asm::RCX, -1)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::IntegerOverflow}
          a.patch_rel32(skip_ovf, a.pos)
          a.cdq
          a.idiv_w(Asm::RCX)
          a.mov_w(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i32_div_u?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.xor_w(Asm::RDX, Asm::RDX)
          a.div_w(Asm::RCX)
          a.mov_w(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i32_rem_s?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          # Wasm spec: INT32_MIN % -1 == 0 (must not raise #DE!)
          a.cmp_w_imm(Asm::RAX, Int32::MIN)
          do_div1 = a.jcc_rel32(Cond::NE, 0)
          a.cmp_w_imm(Asm::RCX, -1)
          do_div2 = a.jcc_rel32(Cond::NE, 0)
          a.xor_w(REG_TOS, REG_TOS)
          done_rem = a.jmp_rel32(0)
          a.patch_rel32(do_div1, a.pos)
          a.patch_rel32(do_div2, a.pos)
          a.cdq
          a.idiv_w(Asm::RCX)
          a.mov_w(REG_TOS, Asm::RDX)
          a.patch_rel32(done_rem, a.pos)
          tos.kind = TosKind::Gpr
        when .i32_rem_u?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.test_w(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.xor_w(Asm::RDX, Asm::RDX)
          a.div_w(Asm::RCX)
          a.mov_w(REG_TOS, Asm::RDX); tos.kind = TosKind::Gpr
        when .i32_and?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.and_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i32_or?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.or_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i32_xor?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.xor_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i32_shl?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.shl_w_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i32_shr_s?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.sar_w_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i32_shr_u?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.shr_w_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i32_rotr?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.ror_w_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i32_rotl?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(REG_TOS)
          a.rol_w_cl(REG_TOS); tos.kind = TosKind::Gpr

          # --- i32 comparisons ---
        when .i32_eqz?
          tos.pop_gpr32(Asm::RAX)
          a.test_w(Asm::RAX, Asm::RAX)
          a.setcc(Cond::E, Asm::RAX)
          a.movzx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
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
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.cmp_w(Asm::RAX, Asm::RCX)
          a.setcc(cc, Asm::RAX)
          a.movzx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr

          # --- i64 ALU & conversions ---
        when .i64_add?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.add(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i64_sub?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.sub(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i64_mul?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.imul(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i64_div_s?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(Asm::RAX)
          a.test_q(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.mov_imm64(Asm::RDX, 0x8000_0000_0000_0000_u64)
          a.cmp(Asm::RAX, Asm::RDX)
          skip_ovf = a.jcc_rel32(Cond::NE, 0)
          a.cmp_imm(Asm::RCX, -1)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::IntegerOverflow}
          a.patch_rel32(skip_ovf, a.pos)
          a.cqo
          a.idiv_q(Asm::RCX)
          a.mov(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i64_div_u?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(Asm::RAX)
          a.test_q(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.xor_w(Asm::RDX, Asm::RDX)
          a.div_q(Asm::RCX)
          a.mov(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i64_rem_s?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(Asm::RAX)
          a.test_q(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.mov_imm64(Asm::RDX, 0x8000_0000_0000_0000_u64)
          a.cmp(Asm::RAX, Asm::RDX)
          do_div1 = a.jcc_rel32(Cond::NE, 0)
          a.cmp_imm(Asm::RCX, -1)
          do_div2 = a.jcc_rel32(Cond::NE, 0)
          a.xor_w(REG_TOS, REG_TOS)
          done_rem = a.jmp_rel32(0)
          a.patch_rel32(do_div1, a.pos)
          a.patch_rel32(do_div2, a.pos)
          a.cqo
          a.idiv_q(Asm::RCX)
          a.mov(REG_TOS, Asm::RDX)
          a.patch_rel32(done_rem, a.pos)
          tos.kind = TosKind::Gpr
        when .i64_rem_u?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(Asm::RAX)
          a.test_q(Asm::RCX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::E, 0), TrapCode::DivisionByZero}
          a.xor_w(Asm::RDX, Asm::RDX)
          a.div_q(Asm::RCX)
          a.mov(REG_TOS, Asm::RDX); tos.kind = TosKind::Gpr
        when .i64_and?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.and_q(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i64_or?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.or_q(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i64_xor?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.xor_q(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .i64_shl?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.shl_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i64_shr_s?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.sar_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i64_shr_u?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.shr_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i64_rotl?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.rol_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i64_rotr?
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(REG_TOS)
          a.ror_cl(REG_TOS); tos.kind = TosKind::Gpr
        when .i64_eqz?
          tos.pop_gpr(Asm::RAX)
          a.test_q(Asm::RAX, Asm::RAX)
          a.setcc(Cond::E, Asm::RAX)
          a.movzx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i64_eq?, .i64_ne?, .i64_lt_s?, .i64_lt_u?, .i64_gt_s?, .i64_gt_u?,
             .i64_le_s?, .i64_le_u?, .i64_ge_s?, .i64_ge_u?
          cc = case instr.op
               when .i64_eq?   then Cond::E
               when .i64_ne?   then Cond::NE
               when .i64_lt_s? then Cond::L
               when .i64_lt_u? then Cond::B
               when .i64_gt_s? then Cond::G
               when .i64_gt_u? then Cond::A
               when .i64_le_s? then Cond::LE
               when .i64_le_u? then Cond::BE
               when .i64_ge_s? then Cond::GE
               else                 Cond::AE
               end
          tos.pop_gpr(Asm::RCX); tos.pop_gpr(Asm::RAX)
          a.cmp(Asm::RAX, Asm::RCX)
          a.setcc(cc, Asm::RAX)
          a.movzx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i32_wrap_i64?
          tos.pop_gpr32(REG_TOS); tos.kind = TosKind::Gpr
        when .i64_extend_i32_s?, .i64_extend32_s?
          tos.pop_gpr32(Asm::RAX)
          a.movsxd(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i64_extend_i32_u?
          tos.pop_gpr32(REG_TOS); tos.kind = TosKind::Gpr
        when .i32_extend8_s?
          tos.pop_gpr32(Asm::RAX)
          a.movsx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i32_extend16_s?
          tos.pop_gpr32(Asm::RAX)
          a.movsx_r32_r16(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i64_extend8_s?
          tos.pop_gpr(Asm::RAX)
          a.movsx_r64_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .i64_extend16_s?
          tos.pop_gpr(Asm::RAX)
          a.movsx_r64_r16(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr
        when .f64_convert_i32_s?
          tos.pop_gpr32(Asm::RAX)
          a.cvtsi2sd_w(FPR_TOS, Asm::RAX); tos.kind = TosKind::Fpr
        when .f64_convert_i32_u?
          tos.pop_gpr32(Asm::RAX) # zero-extended to non-negative int64
          a.cvtsi2sd_q(FPR_TOS, Asm::RAX); tos.kind = TosKind::Fpr
        when .f64_convert_i64_s?
          tos.pop_gpr(Asm::RAX)
          a.cvtsi2sd_q(FPR_TOS, Asm::RAX); tos.kind = TosKind::Fpr
        when .f32_convert_i32_s?
          tos.pop_gpr32(Asm::RAX)
          a.cvtsi2ss_w(Asm::XMM0, Asm::RAX)
          a.movd_r32_xmm(REG_TOS, Asm::XMM0); tos.kind = TosKind::Gpr
        when .f32_convert_i32_u?
          tos.pop_gpr32(Asm::RAX)
          a.cvtsi2ss_q(Asm::XMM0, Asm::RAX)
          a.movd_r32_xmm(REG_TOS, Asm::XMM0); tos.kind = TosKind::Gpr
        when .f32_demote_f64?
          tos.pop_fpr(Asm::XMM0)
          a.cvtsd2ss(Asm::XMM0, Asm::XMM0)
          a.movd_r32_xmm(REG_TOS, Asm::XMM0); tos.kind = TosKind::Gpr
        when .f64_promote_f32?
          tos.pop_gpr32(Asm::RAX)
          a.movd_xmm_r32(Asm::XMM0, Asm::RAX)
          a.cvtss2sd(FPR_TOS, Asm::XMM0); tos.kind = TosKind::Fpr

          # --- f32 arithmetic & comparisons (SSE, IEEE 754 NaN-exact) ---
        when .f32_add?, .f32_sub?, .f32_mul?, .f32_div?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.movd_xmm_r32(Asm::XMM0, Asm::RAX)
          a.movd_xmm_r32(Asm::XMM1, Asm::RCX)
          case instr.op
          when .f32_add? then a.addss(Asm::XMM0, Asm::XMM1)
          when .f32_sub? then a.subss(Asm::XMM0, Asm::XMM1)
          when .f32_mul? then a.mulss(Asm::XMM0, Asm::XMM1)
          else                a.divss(Asm::XMM0, Asm::XMM1)
          end
          a.movd_r32_xmm(REG_TOS, Asm::XMM0); tos.kind = TosKind::Gpr
        when .f32_eq?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.movd_xmm_r32(Asm::XMM0, Asm::RAX); a.movd_xmm_r32(Asm::XMM1, Asm::RCX)
          a.ucomiss(Asm::XMM0, Asm::XMM1)
          a.setcc(Cond::E, Asm::RAX); a.movzx_r32_r8(REG_TOS, Asm::RAX)
          a.setcc(Cond::NP, Asm::RCX); a.movzx_r32_r8(Asm::RCX, Asm::RCX)
          a.and_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .f32_ne?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.movd_xmm_r32(Asm::XMM0, Asm::RAX); a.movd_xmm_r32(Asm::XMM1, Asm::RCX)
          a.ucomiss(Asm::XMM0, Asm::XMM1)
          a.setcc(Cond::NE, Asm::RAX); a.movzx_r32_r8(REG_TOS, Asm::RAX)
          a.setcc(Cond::P, Asm::RCX); a.movzx_r32_r8(Asm::RCX, Asm::RCX)
          a.or_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .f32_gt?, .f32_ge?, .f32_lt?, .f32_le?
          tos.pop_gpr32(Asm::RCX); tos.pop_gpr32(Asm::RAX)
          a.movd_xmm_r32(Asm::XMM0, Asm::RAX); a.movd_xmm_r32(Asm::XMM1, Asm::RCX)
          case instr.op
          when .f32_gt? then a.ucomiss(Asm::XMM0, Asm::XMM1); a.setcc(Cond::A, Asm::RAX)
          when .f32_ge? then a.ucomiss(Asm::XMM0, Asm::XMM1); a.setcc(Cond::AE, Asm::RAX)
          when .f32_lt? then a.ucomiss(Asm::XMM1, Asm::XMM0); a.setcc(Cond::A, Asm::RAX)
          else               a.ucomiss(Asm::XMM1, Asm::XMM0); a.setcc(Cond::AE, Asm::RAX)
          end
          a.movzx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr

          # --- f64 arithmetic & comparisons (SSE2, IEEE 754 NaN-exact) ---
        when .f64_add?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(FPR_TOS)
          a.addsd(FPR_TOS, Asm::XMM1); tos.kind = TosKind::Fpr
        when .f64_sub?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(FPR_TOS)
          a.subsd(FPR_TOS, Asm::XMM1); tos.kind = TosKind::Fpr
        when .f64_mul?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(FPR_TOS)
          a.mulsd(FPR_TOS, Asm::XMM1); tos.kind = TosKind::Fpr
        when .f64_div?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(FPR_TOS)
          a.divsd(FPR_TOS, Asm::XMM1); tos.kind = TosKind::Fpr
        when .f64_eq?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(Asm::XMM0)
          a.ucomisd(Asm::XMM0, Asm::XMM1)
          a.setcc(Cond::E, Asm::RAX)
          a.movzx_r32_r8(REG_TOS, Asm::RAX)
          a.setcc(Cond::NP, Asm::RCX)
          a.movzx_r32_r8(Asm::RCX, Asm::RCX)
          a.and_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .f64_ne?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(Asm::XMM0)
          a.ucomisd(Asm::XMM0, Asm::XMM1)
          a.setcc(Cond::NE, Asm::RAX)
          a.movzx_r32_r8(REG_TOS, Asm::RAX)
          a.setcc(Cond::P, Asm::RCX)
          a.movzx_r32_r8(Asm::RCX, Asm::RCX)
          a.or_w(REG_TOS, Asm::RCX); tos.kind = TosKind::Gpr
        when .f64_gt?, .f64_ge?, .f64_lt?, .f64_le?
          tos.pop_fpr(Asm::XMM1); tos.pop_fpr(Asm::XMM0)
          case instr.op
          when .f64_gt?
            a.ucomisd(Asm::XMM0, Asm::XMM1); a.setcc(Cond::A, Asm::RAX)
          when .f64_ge?
            a.ucomisd(Asm::XMM0, Asm::XMM1); a.setcc(Cond::AE, Asm::RAX)
          when .f64_lt?
            a.ucomisd(Asm::XMM1, Asm::XMM0); a.setcc(Cond::A, Asm::RAX)
          else
            a.ucomisd(Asm::XMM1, Asm::XMM0); a.setcc(Cond::AE, Asm::RAX)
          end
          a.movzx_r32_r8(REG_TOS, Asm::RAX); tos.kind = TosKind::Gpr

          # --- Sandboxed Linear Memory Load/Store ---
        when .i32_load?, .f32_load?, .i64_load32_u?
          offset = instr.b.unsafe_as(UInt64)
          memory64 ? tos.pop_gpr(Asm::RAX) : tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 4)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_load32_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .i64_load32_s?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 4)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.movsxd_load32_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .i32_store?, .f32_store?, .i64_store32?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RSI)                                    # value
          memory64 ? tos.pop_gpr(Asm::RAX) : tos.pop_gpr32(Asm::RAX) # base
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
        when .i64_load?, .f64_load?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 8)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_load64_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .i64_store?, .f64_store?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr(Asm::RSI)
          tos.pop_gpr32(Asm::RAX)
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
        when .i32_load8_u?, .i64_load8_u?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 1)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.movzx_load8_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .i32_load8_s?, .i64_load8_s?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 1)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          if instr.op.i32_load8_s?
            a.movsx_load8_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          else
            a.movsx_load8_q_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          end
          tos.kind = TosKind::Gpr
        when .i32_load16_u?, .i64_load16_u?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 2)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.movzx_load16_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          tos.kind = TosKind::Gpr
        when .i32_load16_s?, .i64_load16_s?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 2)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          if instr.op.i32_load16_s?
            a.movsx_load16_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          else
            a.movsx_load16_q_idx(REG_TOS, REG_MEM_BASE, Asm::RAX)
          end
          tos.kind = TosKind::Gpr
        when .i32_store8?, .i64_store8?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RSI)
          tos.pop_gpr32(Asm::RAX)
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
        when .i32_store16?, .i64_store16?
          offset = instr.b.unsafe_as(UInt64)
          tos.pop_gpr32(Asm::RSI)
          tos.pop_gpr32(Asm::RAX)
          if offset != 0
            a.mov_imm64(Asm::RCX, offset)
            a.add(Asm::RAX, Asm::RCX)
          end
          a.mov(Asm::RDX, Asm::RAX)
          a.add_imm(Asm::RDX, 2)
          a.mov_load64(Asm::RCX, REG_CTX, OFF_MEM_SIZE)
          a.cmp(Asm::RDX, Asm::RCX)
          trap_patches << {a.jcc_rel32(Cond::A, 0), TrapCode::OutOfBoundsMemory}
          a.mov_store16_idx(REG_MEM_BASE, Asm::RAX, Asm::RSI)

          # --- Direct Calls (Self-Recursion & Cross-Function Native JIT Calls!) ---
        when .call?
          tos.flush
          frame_bytes = effective.local_count * 8
          if self_func_idx && instr.a == self_func_idx
            a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
            a.mov_load32(Asm::RCX, REG_CTX, OFF_MAX_DEPTH)
            a.cmp_w(Asm::RAX, Asm::RCX)
            trap_patches << {a.jcc_rel32(Cond::GE, 0), TrapCode::CallStackOverflow}
            a.add_imm(Asm::RAX, 1)
            a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)

            a.sub_imm(REG_FUEL, 1)
            skip_yield = a.jcc_rel32(Cond::G, 0)
            yield_patches << a.call_rel32(0)
            a.patch_rel32(skip_yield, a.pos)

            # Spill caller's register-allocated GPR & FPR locals
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.mov_store64(REG_LOCALS, li * 8, r)
              elsif d = fpr_map[li]
                a.movsd_store(REG_LOCALS, li * 8, d)
              end
            end

            a.add_imm(REG_LOCALS, frame_bytes) if frame_bytes > 0
            (effective.param_count - 1).downto(0) do |pi|
              a.sub_imm(REG_VSP, 8)
              if r = gpr_map[pi]
                a.mov_load64(r, REG_VSP, 0)
              elsif d = fpr_map[pi]
                a.movsd_load(d, REG_VSP, 0)
              else
                a.mov_load64(Asm::RAX, REG_VSP, 0)
                a.mov_store64(REG_LOCALS, pi * 8, Asm::RAX)
              end
            end
            (effective.param_count...effective.local_count).each do |li|
              if r = gpr_map[li]
                a.xor_w(r, r)
              elsif d = fpr_map[li]
                a.xor_w(Asm::RAX, Asm::RAX)
                a.movq_xmm_r64(d, Asm::RAX)
              else
                a.xor_w(Asm::RAX, Asm::RAX)
                a.mov_store64(REG_LOCALS, li * 8, Asm::RAX)
              end
            end

            call_self = a.call_rel32(0)
            a.patch_rel32(call_self, body_start)

            a.sub_imm(REG_LOCALS, frame_bytes) if frame_bytes > 0
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.mov_load64(r, REG_LOCALS, li * 8)
              elsif d = fpr_map[li]
                a.movsd_load(d, REG_LOCALS, li * 8)
              end
            end

            a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
            a.sub_imm(Asm::RAX, 1)
            a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)

            a.mov_load32(Asm::RAX, REG_CTX, OFF_TRAP_CODE)
            a.test_w(Asm::RAX, Asm::RAX)
            skip_trap = a.jcc_rel32(Cond::E, 0)
            return_patches << a.jmp_rel32(0)
            a.patch_rel32(skip_trap, a.pos)
          elsif module_func_sigs && instr.a < module_func_sigs.size && module_func_sigs[instr.a][0] >= 0 && module_func_sigs[instr.a][1] <= 256
            callee_params, callee_locals = module_func_sigs[instr.a]

            a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
            a.mov_load32(Asm::RCX, REG_CTX, OFF_MAX_DEPTH)
            a.cmp_w(Asm::RAX, Asm::RCX)
            trap_patches << {a.jcc_rel32(Cond::GE, 0), TrapCode::CallStackOverflow}
            a.add_imm(Asm::RAX, 1)
            a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)

            a.sub_imm(REG_FUEL, 1)
            skip_yield = a.jcc_rel32(Cond::G, 0)
            yield_patches << a.call_rel32(0)
            a.patch_rel32(skip_yield, a.pos)

            # Spill caller's caller-saved GPR (R8..R11) & FPR (XMM2..XMM6) locals
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.mov_store64(REG_LOCALS, li * 8, r)
              elsif d = fpr_map[li]
                a.movsd_store(REG_LOCALS, li * 8, d)
              end
            end

            # Populate callee locals at RDX = REG_LOCALS + frame_bytes
            a.mov(Asm::RDX, REG_LOCALS)
            a.add_imm(Asm::RDX, frame_bytes) if frame_bytes > 0
            (callee_params - 1).downto(0) do |pi|
              a.sub_imm(REG_VSP, 8)
              a.mov_load64(Asm::RAX, REG_VSP, 0)
              a.mov_store64(Asm::RDX, pi * 8, Asm::RAX)
            end
            a.xor_w(Asm::RAX, Asm::RAX) if callee_locals > callee_params
            (callee_params...callee_locals).each do |li|
              a.mov_store64(Asm::RDX, li * 8, Asm::RAX)
            end

            # Sync JitContext for callee
            a.mov_store64(REG_CTX, OFF_STACK_PTR, REG_VSP)
            a.mov_store64(REG_CTX, OFF_LOCALS_PTR, Asm::RDX)
            a.mov_store64(REG_CTX, OFF_FUEL, REG_FUEL)

            # Load target entry = ctx->func_table[instr.a] and invoke target(REG_CTX)
            # Align RSP to 16 bytes around the indirect call (caller may be at odd recursion depth)
            a.mov_load64(Asm::RAX, REG_CTX, OFF_FUNC_TABLE)
            a.mov_imm32(Asm::RCX, instr.a * 8_u32)
            a.mov_load64_idx(Asm::RAX, Asm::RAX, Asm::RCX)
            a.push(Asm::RBP)
            a.mov(Asm::RBP, Asm::RSP)
            a.and_imm8(Asm::RSP, -16_i8)
            a.mov(Asm::RDI, REG_CTX)
            a.call_reg(Asm::RAX)
            a.mov(Asm::RSP, Asm::RBP)
            a.pop(Asm::RBP)

            # Restore caller state from JitContext
            a.mov_load64(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.mov_load64(REG_FUEL, REG_CTX, OFF_FUEL)
            a.mov_store64(REG_CTX, OFF_LOCALS_PTR, REG_LOCALS)

            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.mov_load64(r, REG_LOCALS, li * 8)
              elsif d = fpr_map[li]
                a.movsd_load(d, REG_LOCALS, li * 8)
              end
            end

            a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
            a.sub_imm(Asm::RAX, 1)
            a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)

            a.mov_load32(Asm::RAX, REG_CTX, OFF_TRAP_CODE)
            a.test_w(Asm::RAX, Asm::RAX)
            skip_trap = a.jcc_rel32(Cond::E, 0)
            return_patches << a.jmp_rel32(0)
            a.patch_rel32(skip_trap, a.pos)
          else
            # Host import or external function call via RuntimeHelper trampoline!
            a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
            a.mov_load32(Asm::RCX, REG_CTX, OFF_MAX_DEPTH)
            a.cmp_w(Asm::RAX, Asm::RCX)
            trap_patches << {a.jcc_rel32(Cond::GE, 0), TrapCode::CallStackOverflow}
            a.add_imm(Asm::RAX, 1)
            a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.mov_store64(REG_LOCALS, li * 8, r)
              elsif d = fpr_map[li]
                a.movsd_store(REG_LOCALS, li * 8, d)
              end
            end
            a.mov_store64(REG_CTX, OFF_STACK_PTR, REG_VSP)
            a.mov_store64(REG_CTX, OFF_LOCALS_PTR, REG_LOCALS)
            a.mov_store64(REG_CTX, OFF_FUEL, REG_FUEL)
            a.push(Asm::RBP)
            a.mov(Asm::RBP, Asm::RSP)
            a.and_imm8(Asm::RSP, -16_i8)
            a.mov(Asm::RDI, REG_CTX)
            a.mov_imm32(Asm::RSI, HELPER_TAG_HOST_CALL | instr.a)
            a.mov_load64(Asm::RAX, REG_CTX, OFF_HELPER_FN)
            a.call_reg(Asm::RAX)
            a.mov(Asm::RSP, Asm::RBP)
            a.pop(Asm::RBP)
            a.mov_load64(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.mov_load64(REG_MEM_BASE, REG_CTX, OFF_MEM_BASE)
            a.mov_load64(REG_FUEL, REG_CTX, OFF_FUEL)
            effective.local_count.times do |li|
              if r = gpr_map[li]
                a.mov_load64(r, REG_LOCALS, li * 8)
              elsif d = fpr_map[li]
                a.movsd_load(d, REG_LOCALS, li * 8)
              end
            end
            a.mov_load32(Asm::RAX, REG_CTX, OFF_CALL_DEPTH)
            a.sub_imm(Asm::RAX, 1)
            a.mov_store32(REG_CTX, OFF_CALL_DEPTH, Asm::RAX)
            a.mov_load32(Asm::RAX, REG_CTX, OFF_TRAP_CODE)
            a.test_w(Asm::RAX, Asm::RAX)
            skip_trap = a.jcc_rel32(Cond::E, 0)
            return_patches << a.jmp_rel32(0)
            a.patch_rel32(skip_trap, a.pos)
          end

          # --- Direct Self Tail-Call (O(1) stack, native `jmp`, cooperative yield!) ---
        when .return_call?
          tos.flush
          if self_func_idx && instr.a == self_func_idx
            a.sub_imm(REG_FUEL, 1)
            skip_yield = a.jcc_rel32(Cond::G, 0)
            yield_patches << a.call_rel32(0)
            a.patch_rel32(skip_yield, a.pos)

            (effective.param_count - 1).downto(0) do |pi|
              a.sub_imm(REG_VSP, 8)
              if r = gpr_map[pi]
                a.mov_load64(r, REG_VSP, 0)
              elsif d = fpr_map[pi]
                a.movsd_load(d, REG_VSP, 0)
              else
                a.mov_load64(Asm::RAX, REG_VSP, 0)
                a.mov_store64(REG_LOCALS, pi * 8, Asm::RAX)
              end
            end
            (effective.param_count...effective.local_count).each do |li|
              if r = gpr_map[li]
                a.xor_w(r, r)
              elsif d = fpr_map[li]
                a.xor_w(Asm::RAX, Asm::RAX)
                a.movq_xmm_r64(d, Asm::RAX)
              else
                a.xor_w(Asm::RAX, Asm::RAX)
                a.mov_store64(REG_LOCALS, li * 8, Asm::RAX)
              end
            end
            jmp_self = a.jmp_rel32(0)
            a.patch_rel32(jmp_self, body_start)
          else
            a.mov_store64(REG_CTX, OFF_STACK_PTR, REG_VSP)
            a.mov_store64(REG_CTX, OFF_LOCALS_PTR, REG_LOCALS)
            a.mov_store64(REG_CTX, OFF_FUEL, REG_FUEL)
            a.push(Asm::RBP)
            a.mov(Asm::RBP, Asm::RSP)
            a.and_imm8(Asm::RSP, -16_i8)
            a.mov(Asm::RDI, REG_CTX)
            a.mov_imm32(Asm::RSI, HELPER_TAG_HOST_CALL | instr.a)
            a.mov_load64(Asm::RAX, REG_CTX, OFF_HELPER_FN)
            a.call_reg(Asm::RAX)
            a.mov(Asm::RSP, Asm::RBP)
            a.pop(Asm::RBP)
            a.mov_load64(REG_VSP, REG_CTX, OFF_STACK_PTR)
            a.mov_load64(REG_FUEL, REG_CTX, OFF_FUEL)
            return_patches << a.jmp_rel32(0)
          end
        else
          return nil
        end
      end

      tos.flush
      pc_to_native[ops.size] = a.pos

      # --- Internal Epilogue ---
      epilogue_pos = a.pos
      a.ret

      # --- Cooperative Fiber Yield Stub (preserves R8..R11, XMM2..XMM6 & guarantees 16-byte RSP alignment!) ---
      yield_stub_pos = a.pos
      a.push(Asm::R8)
      a.push(Asm::R9)
      a.push(Asm::R10)
      a.push(Asm::R11)
      a.push(Asm::RBP)
      a.mov(Asm::RBP, Asm::RSP)
      a.and_imm8(Asm::RSP, -16_i8)
      if used_fpr > 0
        a.sub_imm(Asm::RSP, 48) # 5 * 8 = 40 -> 48 bytes (16-byte aligned!)
        a.movsd_store(Asm::RSP, 0, Asm::XMM2)
        a.movsd_store(Asm::RSP, 8, Asm::XMM3)
        a.movsd_store(Asm::RSP, 16, Asm::XMM4)
        a.movsd_store(Asm::RSP, 24, Asm::XMM5)
        a.movsd_store(Asm::RSP, 32, Asm::XMM6)
      end
      a.mov(Asm::RDI, REG_CTX)
      a.mov_load64(Asm::RAX, REG_CTX, OFF_YIELD_FN)
      a.call_reg(Asm::RAX)
      if used_fpr > 0
        a.movsd_load(Asm::XMM2, Asm::RSP, 0)
        a.movsd_load(Asm::XMM3, Asm::RSP, 8)
        a.movsd_load(Asm::XMM4, Asm::RSP, 16)
        a.movsd_load(Asm::XMM5, Asm::RSP, 24)
        a.movsd_load(Asm::XMM6, Asm::RSP, 32)
      end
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
       TrapCode::OutOfBoundsMemory, TrapCode::CallStackOverflow, TrapCode::GasExhausted}.each do |code|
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

    # Compiles a `CompiledFunction` into native x86_64 machine code wrapped in a `CompiledJitFunction`.
    #
    # - `compiled`: Flat bytecode `CompiledFunction` to lower.
    # - `self_func_idx`: Optional module-local function index for fast self-calls and self-tail-calls.
    # - `tier`: Optimization tier (`Tier::Baseline` or `Tier::Optimized`). Defaults to `Tier::Baseline`.
    # - `module_func_sigs`: Optional array of `{param_count, local_count}` per module function for direct cross-function JIT calls.
    # - `gas_metering`: When `true`, emits inline gas accounting and `TrapCode::GasExhausted` checks. Defaults to `false`.
    # - `memory64`: When `true`, enables 64-bit linear memory addressing. Defaults to `false`.
    #
    # Returns a `CompiledJitFunction`, or `nil` if the host is not x86_64 Linux/macOS,
    # `compiled.local_count > 256`, or any instruction is not lowered by the JIT backend.
    #
    # ```
    # if Awsm::Runtime::JIT::X86_64Compiler.supported?
    #   jit_fn = Awsm::Runtime::JIT::X86_64Compiler.compile(compiled_fn)
    # end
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
      bytes = emit_code(compiled, self_func_idx, tier, module_func_sigs, gas_metering, memory64)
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
