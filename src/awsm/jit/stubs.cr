require "./aarch64"
require "./x86_64"

module Awsm::JIT
  # :nodoc:
  # Native code shared by all functions: entry from the host, calls between
  # instances, and calls into the runtime.
  #
  # There is one copy per process. Its addresses are published in
  # `Abi::Context#table`, after those of the helpers.
  module Stubs
    # Signature of `Stub::Enter`. Returns zero, or one if execution was
    # abandoned. Arguments are the context, the code, the value frame, the
    # instance and the function object.
    alias Enter = Proc(Abi::Context*, Void*, UInt64*, Abi::Instance*, Abi::Function*, Int32)

    # Machine code and the offset of each stub.
    record Code, bytes : Bytes, offsets : Array(Int32)

    # Generates all shared runtime stubs for *architecture*.
    def self.generate(architecture : Architecture) : Code
      case architecture
      in .a_arch64? then AArch64.new.generate
      in .x86_64?   then X86_64.new.generate
      end
    end

    # Code that makes the compiler produce function *index* when it is first
    # called, for each of *indices*. Returns the offset of each.
    def self.lazy_entries(architecture : Architecture, indices : Range(Int32, Int32)) : Code
      case architecture
      in .a_arch64? then AArch64.new.lazy_entries(indices)
      in .x86_64?   then X86_64.new.lazy_entries(indices)
      end
    end

    # Loads code that has the layout of `Stub`.
    private module Emitter
      # Records the current assembler offset for *stub* and verifies enum order.
      private macro bind_stub(stub)
        @offsets << masm.offset
        raise "BUG: stubs out of order" unless @offsets.size - 1 == Stub::{{stub}}.value
      end
    end

    # Emits shared runtime stubs and lazy-entry trampolines for AArch64.
    class AArch64
      include Emitter

      # Fixed register holding the `Abi::Context*`.
      private CONTEXT = CodeGen::AArch64::CONTEXT
      # Fixed register holding the current `Abi::Instance*`.
      private INSTANCE = CodeGen::AArch64::INSTANCE
      # Fixed register holding the value frame pointer.
      private FRAME = CodeGen::AArch64::FRAME
      # Fixed register holding the base address of memory 0.
      private MEMORY = CodeGen::AArch64::MEMORY
      # Fixed register holding the byte size of memory 0.
      private MEMORY_SIZE = CodeGen::AArch64::MEMORY_SIZE
      # Fixed register holding the remaining execution quantum.
      private QUANTUM = CodeGen::AArch64::QUANTUM
      # First intra-stub scratch register (`x16`).
      private T0 = 16_u32
      # Second intra-stub scratch register (`x17`).
      private T1 = 17_u32
      # Frame pointer register (`x29`).
      private FP = Asm::AArch64::FP
      # Link register (`x30`).
      private LR = Asm::AArch64::LR
      # Stack pointer register.
      private SP = Asm::AArch64::SP
      # Stack frame size in bytes used by `Stub::Enter` to preserve callee-saved registers.
      private SAVED = 160

      # Underlying AArch64 macro-assembler.
      private getter masm = Asm::AArch64.new
      @offsets = [] of Int32

      # Emits a return followed by a speculation barrier when guarded.
      private def ret : Nil
        masm.ret
        masm.speculation_barrier if Asm::Speculation::GUARDED
      end

      # Emits an indirect branch to *target* followed by a speculation barrier when guarded.
      private def jump(target : UInt32) : Nil
        masm.br(target)
        masm.speculation_barrier if Asm::Speculation::GUARDED
      end

      # Assembles all `Stub` entry points and returns the resulting `Code`.
      def generate : Code
        returned = masm.label
        raise_pending = masm.label
        unwind = masm.label
        leave = masm.label

        bind_stub CallOther
        push_adapter
        store_context(INSTANCE, offsetof(Abi::Context, @caller))
        switch_instance
        masm.blr(T1)
        masm.bind(returned)
        masm.ldr(INSTANCE, SP, 16)
        masm.ldp_post(FP, LR, SP, 32)
        load_memory
        ret

        bind_stub TailCallOther
        other, adapted = masm.label, masm.label
        store_context(INSTANCE, offsetof(Abi::Context, @caller))
        masm.ldr(T1, T0, offsetof(Abi::Function, @instance).to_i64)
        masm.cmp(true, T1, INSTANCE)
        masm.b_cond(Asm::AArch64::Cond::NE, other)
        masm.csel(true, T0, T0, Asm::AArch64::ZR, Asm::AArch64::Cond::EQ) if Asm::Speculation::GUARDED
        masm.ldr(T1, T0, offsetof(Abi::Function, @code).to_i64)
        jump(T1)
        masm.bind(other)
        # Returning restores the caller's instance. If this frame was itself
        # tail called from another instance, that is arranged already.
        masm.adr(15, returned)
        masm.cmp(true, LR, 15)
        masm.b_cond(Asm::AArch64::Cond::EQ, adapted)
        push_adapter
        masm.mov(true, LR, 15)
        masm.bind(adapted)
        switch_instance
        jump(T1)

        bind_stub HostEntry
        enter_stub
        store_context(QUANTUM, offsetof(Abi::Context, @quantum))
        masm.mov(true, 1, T0)
        masm.mov(true, 2, FRAME)
        call_helper(Helper::CallHost)
        load_context(QUANTUM, offsetof(Abi::Context, @quantum))
        masm.cbnz(false, 0, raise_pending)
        leave_stub
        ret

        # Other fibers may run while this compiles, and change the size of memories.
        bind_stub LazyEntry
        enter_stub
        masm.mov(true, 1, INSTANCE)
        masm.mov(true, 2, T1)
        call_helper(Helper::Compile)
        masm.cbz(true, 0, raise_pending)
        load_memory
        masm.mov(true, T1, 0)
        leave_stub
        jump(T1)

        bind_stub Yield
        enter_stub
        store_context(QUANTUM, offsetof(Abi::Context, @quantum))
        masm.mov(true, 1, INSTANCE)
        call_helper(Helper::Yield)
        load_context(QUANTUM, offsetof(Abi::Context, @quantum))
        load_memory
        masm.cbnz(false, 0, raise_pending)
        leave_stub
        ret

        bind_stub GrowStack
        enter_stub
        masm.mov(true, 1, T1)
        call_helper(Helper::GrowStack)
        masm.cbnz(false, 0, raise_pending)
        leave_stub
        ret

        bind_stub Optimize
        enter_stub
        masm.mov(true, 1, INSTANCE)
        masm.mov(true, 2, T1)
        call_helper(Helper::Optimize)
        load_memory
        leave_stub
        ret

        # Continues in place of the caller unless there is no code for that.
        bind_stub EnterLoop
        enter_stub
        masm.mov(true, 1, INSTANCE)
        masm.mov(true, 2, T1)
        call_helper(Helper::EnterLoop)
        load_memory
        masm.mov(true, T1, 0)
        leave_stub
        stay = masm.label
        masm.cbz(true, T1, stay)
        jump(T1)
        masm.bind(stay)
        ret

        masm.bind(raise_pending)
        masm.mov_imm(T0, TrapCode::Pending.value.to_u64)
        masm.mov_imm(T1, 0_u64)
        masm.adr(15, raise_pending)
        masm.b(unwind)

        bind_stub Raise
        masm.bind(unwind)
        store_context(QUANTUM, offsetof(Abi::Context, @quantum))
        masm.mov(true, 1, T0)
        masm.mov(true, 2, T1)
        masm.mov(true, 3, 15)
        masm.mov(true, 4, FP)
        call_helper(Helper::Unwind)
        abandon = masm.label
        masm.cbz(false, 0, abandon)
        load_context(QUANTUM, offsetof(Abi::Context, @quantum))
        load_context(T0, offsetof(Abi::Context, @resume_frame))
        load_context(T1, offsetof(Abi::Context, @resume_code))
        masm.mov_sp(SP, T0)
        masm.mov_sp(FP, SP)
        jump(T1)
        masm.bind(abandon)
        load_context(T0, offsetof(Abi::Context, @entry_sp))
        masm.mov_sp(SP, T0)
        masm.mov_sp(FP, SP)
        masm.mov_imm(0, 1_u64)
        masm.b(leave)

        bind_stub Enter
        masm.stp_pre(FP, LR, SP, -SAVED)
        each_saved { |a, b, offset, fp| fp ? masm.stp_d(a, b, SP, offset) : masm.stp(a, b, SP, offset) }
        masm.mov_sp(FP, SP)
        masm.mov(true, CONTEXT, 0)
        store_context(FP, offsetof(Abi::Context, @entry_sp))
        masm.mov(true, FRAME, 2)
        masm.mov(true, INSTANCE, 3)
        masm.mov(true, T0, 4)
        masm.mov(true, T1, 1)
        load_context(QUANTUM, offsetof(Abi::Context, @quantum))
        masm.ldr(14, INSTANCE, offsetof(Abi::Instance, @memory0).to_i64)
        masm.ldp(MEMORY, MEMORY_SIZE, 14)
        masm.blr(T1)
        store_context(QUANTUM, offsetof(Abi::Context, @quantum))
        masm.mov_imm(0, 0_u64)
        masm.bind(leave)
        each_saved { |a, b, offset, fp| fp ? masm.ldp_d(a, b, SP, offset) : masm.ldp(a, b, SP, offset) }
        masm.ldp_post(FP, LR, SP, SAVED)
        ret

        # The address of the access is in T1.
        bind_stub Fault
        masm.stp_pre(T1, T1, SP, -16)
        masm.mov(true, 1, T1)
        call_helper(Helper::Fault)
        masm.ldp_post(15, T0, SP, 16)
        masm.mov(true, T1, 0)
        masm.mov_imm(T0, TrapCode::MemoryOutOfBounds.value.to_u64)
        masm.b(unwind)

        Code.new(masm.finish, @offsets)
      end

      # Assembles lazy-compilation entry trampolines for each function index in *indices*.
      def lazy_entries(indices : Range(Int32, Int32)) : Code
        common = masm.label
        indices.each do |index|
          @offsets << masm.offset
          masm.mov_imm(T1, index.to_u64)
          masm.b(common)
        end
        masm.bind(common)
        load_table(T0, Stub::LazyEntry.table_index)
        jump(T0)
        Code.new(masm.finish, @offsets)
      end

      # Yields the registers a C function must preserve, with their place.
      private def each_saved(& : UInt32, UInt32, Int32, Bool ->) : Nil
        offset = 16
        {19_u32, 21_u32, 23_u32, 25_u32, 27_u32}.each do |register|
          yield register, register + 1, offset, false
          offset += 16
        end
        {8_u32, 10_u32, 12_u32, 14_u32}.each do |register|
          yield register, register + 1, offset, true
          offset += 16
        end
      end

      # Pushes a minimal frame record (`fp` and `lr`) on entry to a stub.
      private def enter_stub : Nil
        masm.stp_pre(FP, LR, SP, -16)
        masm.mov_sp(FP, SP)
      end

      # Pops the frame record saved by `#enter_stub`.
      private def leave_stub : Nil
        masm.ldp_post(FP, LR, SP, 16)
      end

      # Saves the current instance in a frame of its own.
      private def push_adapter : Nil
        masm.stp_pre(FP, LR, SP, -32)
        masm.str(INSTANCE, SP, 16)
        masm.mov_sp(FP, SP)
      end

      # Enters the instance of the function in T0 and loads its code into T1.
      private def switch_instance : Nil
        masm.ldr(INSTANCE, T0, offsetof(Abi::Function, @instance).to_i64)
        load_memory
        masm.ldr(T1, T0, offsetof(Abi::Function, @code).to_i64)
      end

      # Reloads `MEMORY` and `MEMORY_SIZE` from the current `INSTANCE`'s memory 0.
      private def load_memory : Nil
        masm.ldr(T1, INSTANCE, offsetof(Abi::Instance, @memory0).to_i64)
        masm.ldp(MEMORY, MEMORY_SIZE, T1)
      end

      # Loads a 64-bit field at *offset* from `CONTEXT` into *register*.
      private def load_context(register : UInt32, offset : Int32) : Nil
        masm.ldr(register, CONTEXT, offset.to_i64)
      end

      # Stores a 64-bit *register* into `CONTEXT` at *offset*.
      private def store_context(register : UInt32, offset : Int32) : Nil
        masm.str(register, CONTEXT, offset.to_i64)
      end

      # Loads entry *index* from `Abi::Context#table` into *register*.
      private def load_table(register : UInt32, index : Int32) : Nil
        load_context(register, offsetof(Abi::Context, @table))
        masm.ldr(register, register, index.to_i64 * 8)
      end

      # Calls a helper with the context as first argument.
      private def call_helper(helper : Helper) : Nil
        masm.mov(true, 0, CONTEXT)
        load_table(T0, helper.value)
        masm.blr(T0)
      end
    end

    # Emits shared runtime stubs and lazy-entry trampolines for x86-64.
    class X86_64
      include Emitter

      # Memory operand helper alias.
      private alias Mem = Asm::X86_64::Mem
      # ALU opcode helper alias.
      private alias Alu = Asm::X86_64::Alu
      # Condition code helper alias.
      private alias Cond = Asm::X86_64::Cond

      # Fixed register holding the `Abi::Context*`.
      private CONTEXT = CodeGen::X86_64::CONTEXT
      # Fixed register holding the current `Abi::Instance*`.
      private INSTANCE = CodeGen::X86_64::INSTANCE
      # Fixed register holding the value frame pointer.
      private FRAME = CodeGen::X86_64::FRAME
      # Return-value and scratch register `rax`.
      private RAX = Asm::X86_64::RAX
      # Fourth argument / scratch register `rcx`.
      private RCX = Asm::X86_64::RCX
      # Third argument / scratch register `rdx`.
      private RDX = Asm::X86_64::RDX
      # Native stack pointer `rsp`.
      private RSP = Asm::X86_64::RSP
      # Native frame pointer `rbp`.
      private RBP = Asm::X86_64::RBP
      # Second argument register `rsi`.
      private RSI = Asm::X86_64::RSI
      # First argument register `rdi`.
      private RDI = Asm::X86_64::RDI
      # Fifth argument register `r8`.
      private R8 = Asm::X86_64::R8
      # First intra-stub scratch register (`r10`).
      private T0 = Asm::X86_64::R10
      # Second intra-stub scratch register (`r11`).
      private T1 = Asm::X86_64::R11
      # Registers that C functions preserve. rbp is saved separately.
      private SAVED = [Asm::X86_64::RBX, Asm::X86_64::R12, Asm::X86_64::R13, Asm::X86_64::R14, Asm::X86_64::R15]

      # Underlying x86-64 macro-assembler.
      private getter masm = Asm::X86_64.new
      @offsets = [] of Int32

      # Emits a return followed by `int3` as a speculation barrier when guarded.
      private def ret : Nil
        masm.ret
        masm.int3 if Asm::Speculation::GUARDED
      end

      # Emits an indirect jump to *target* followed by `int3` when guarded.
      private def jump(target : Asm::X86_64::Operand) : Nil
        masm.jmp_indirect(target)
        masm.int3 if Asm::Speculation::GUARDED
      end

      # Assembles all `Stub` entry points and returns the resulting `Code`.
      def generate : Code
        returned = masm.label
        raise_pending = masm.label
        unwind = masm.label
        leave = masm.label

        bind_stub CallOther
        push_adapter
        switch_instance
        masm.call_indirect(Mem.new(T0, offsetof(Abi::Function, @code)))
        masm.bind(returned)
        masm.load(true, INSTANCE, Mem.new(RBP, -8))
        enter_memory
        leave_stub
        ret

        bind_stub TailCallOther
        other, adapted = masm.label, masm.label
        masm.alu(Alu::Cmp, true, INSTANCE, Mem.new(T0, offsetof(Abi::Function, @instance)))
        masm.jcc(Cond::NE, other)
        if Asm::Speculation::GUARDED
          masm.mov_imm_keep_flags(T1, 0_u64)
          masm.cmov(Cond::NE, true, T0, T1)
        end
        jump(Mem.new(T0, offsetof(Abi::Function, @code)))
        masm.bind(other)
        # Returning restores the caller's instance. If this frame was itself
        # tail called from another instance, that is arranged already.
        masm.lea_label(T1, returned)
        masm.alu(Alu::Cmp, true, T1, Mem.new(RSP))
        masm.jcc(Cond::E, adapted)
        push_adapter
        masm.push(T1)
        masm.bind(adapted)
        switch_instance
        jump(Mem.new(T0, offsetof(Abi::Function, @code)))

        bind_stub HostEntry
        enter_stub
        masm.mov(true, RSI, T0)
        masm.mov(true, RDX, FRAME)
        call_helper(Helper::CallHost)
        masm.test(false, RAX, RAX)
        masm.jcc(Cond::NE, raise_pending)
        leave_stub
        ret

        bind_stub LazyEntry
        enter_stub
        masm.mov(true, RSI, INSTANCE)
        masm.mov(true, RDX, T1)
        call_helper(Helper::Compile)
        masm.test(true, RAX, RAX)
        masm.jcc(Cond::E, raise_pending)
        masm.mov(true, T1, RAX)
        enter_memory
        leave_stub
        jump(T1)

        bind_stub Yield
        enter_stub
        masm.mov(true, RSI, INSTANCE)
        call_helper(Helper::Yield)
        masm.test(false, RAX, RAX)
        masm.jcc(Cond::NE, raise_pending)
        enter_memory
        leave_stub
        ret

        bind_stub GrowStack
        enter_stub
        masm.mov(true, RSI, T1)
        call_helper(Helper::GrowStack)
        masm.test(false, RAX, RAX)
        masm.jcc(Cond::NE, raise_pending)
        leave_stub
        ret

        bind_stub Optimize
        enter_stub
        masm.mov(true, RSI, INSTANCE)
        masm.mov(true, RDX, T1)
        call_helper(Helper::Optimize)
        enter_memory
        leave_stub
        ret

        # Continues in place of the caller unless there is no code for that.
        bind_stub EnterLoop
        enter_stub
        masm.mov(true, RSI, INSTANCE)
        masm.mov(true, RDX, T1)
        call_helper(Helper::EnterLoop)
        masm.mov(true, T1, RAX)
        enter_memory
        leave_stub
        stay = masm.label
        masm.test(true, T1, T1)
        masm.jcc(Cond::E, stay)
        # The return address goes unused.
        masm.lea(true, RSP, Mem.new(RSP, 8))
        jump(T1)
        masm.bind(stay)
        ret

        masm.bind(raise_pending)
        masm.mov_imm(T0, TrapCode::Pending.value.to_u64)
        masm.mov_imm(T1, 0_u64)
        masm.lea_label(RAX, raise_pending)
        masm.jmp(unwind)

        bind_stub Raise
        masm.bind(unwind)
        masm.mov(true, RSI, T0)
        masm.mov(true, RDX, T1)
        masm.mov(true, RCX, RAX)
        masm.mov(true, R8, RBP)
        call_helper(Helper::Unwind)
        abandon = masm.label
        masm.test(false, RAX, RAX)
        masm.jcc(Cond::E, abandon)
        masm.load(true, RSP, context(offsetof(Abi::Context, @resume_frame)))
        masm.mov(true, RBP, RSP)
        jump(context(offsetof(Abi::Context, @resume_code)))
        masm.bind(abandon)
        masm.load(true, RSP, context(offsetof(Abi::Context, @entry_sp)))
        masm.mov_imm(RAX, 1_u64)
        masm.jmp(leave)

        bind_stub Enter
        masm.push(RBP)
        SAVED.each { |register| masm.push(register) }
        # Keeps the stack aligned to 16 bytes.
        masm.alu_imm(Alu::Sub, true, RSP, 8)
        masm.mov(true, RBP, RSP)
        masm.mov(true, CONTEXT, RDI)
        masm.store(true, context(offsetof(Abi::Context, @entry_sp)), RSP)
        masm.mov(true, FRAME, RDX)
        masm.mov(true, INSTANCE, RCX)
        masm.mov(true, T0, R8)
        enter_memory
        masm.call_indirect(RSI)
        masm.mov_imm(RAX, 0_u64)
        masm.bind(leave)
        masm.alu_imm(Alu::Add, true, RSP, 8)
        SAVED.reverse_each { |register| masm.pop(register) }
        masm.pop(RBP)
        ret

        # The address of the access is in T1. Any other register may have the
        # quantum.
        bind_stub Fault
        CodeGen::X86_64::INTS.reverse_each { |register| masm.push(register) }
        masm.push(T1)
        masm.mov(true, RSI, T1)
        masm.mov(true, RDX, RSP)
        call_helper(Helper::Fault)
        masm.mov(true, T1, RAX)
        masm.pop(RAX)
        masm.alu_imm(Alu::Add, true, RSP, CodeGen::X86_64::INTS.size * 8)
        masm.mov_imm(T0, TrapCode::MemoryOutOfBounds.value.to_u64)
        masm.jmp(unwind)

        Code.new(masm.finish, @offsets)
      end

      # Assembles lazy-compilation entry trampolines for each function index in *indices*.
      def lazy_entries(indices : Range(Int32, Int32)) : Code
        common = masm.label
        indices.each do |index|
          @offsets << masm.offset
          masm.mov_imm(T1, index.to_u64)
          masm.jmp(common)
        end
        masm.bind(common)
        masm.load(true, T0, context(offsetof(Abi::Context, @table)))
        jump(Mem.new(T0, Stub::LazyEntry.table_index * 8))
        Code.new(masm.finish, @offsets)
      end

      # Returns a memory operand addressing *offset* within `CONTEXT`.
      private def context(offset : Int32) : Mem
        Mem.new(CONTEXT, offset)
      end

      # Pushes `rbp` and establishes a stub stack frame.
      private def enter_stub : Nil
        masm.push(RBP)
        masm.mov(true, RBP, RSP)
      end

      # Tears down the stub stack frame created by `#enter_stub`.
      private def leave_stub : Nil
        masm.mov(true, RSP, RBP)
        masm.pop(RBP)
      end

      # Saves the current instance in a frame of its own.
      private def push_adapter : Nil
        enter_stub
        masm.push(INSTANCE)
        masm.push(INSTANCE)
      end

      # Enters the instance of the function in T0.
      private def switch_instance : Nil
        masm.store(true, context(offsetof(Abi::Context, @caller)), INSTANCE)
        masm.load(true, INSTANCE, Mem.new(T0, offsetof(Abi::Function, @instance)))
        enter_memory
      end

      # Reloads `MEMORY` and `Abi::Context#memory_size` for the active `INSTANCE`.
      private def enter_memory : Nil
        CodeGen::X86_64.enter_memory(masm)
      end

      # Calls a helper with the context as first argument.
      private def call_helper(helper : Helper) : Nil
        masm.mov(true, RDI, CONTEXT)
        masm.load(true, RAX, context(offsetof(Abi::Context, @table)))
        masm.call_indirect(Mem.new(RAX, helper.value * 8))
      end
    end
  end
end
