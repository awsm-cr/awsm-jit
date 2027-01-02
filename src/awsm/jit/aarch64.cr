require "./code_gen"

module Awsm::JIT
  # :nodoc:
  # Encodes operations for AArch64.
  #
  # x16 and x17 are free for use inside a single operation, as are v26 and v27.
  # x18 belongs to the operating system.
  class CodeGen::AArch64 < CodeGen
    # Condition code alias for `Asm::AArch64::Cond`.
    alias Cond = Asm::AArch64::Cond

    # Fixed register holding the `Abi::Context*` (`x19`).
    CONTEXT = 19_u32
    # Fixed register holding the current `Abi::Instance*` (`x20`).
    INSTANCE = 20_u32
    # Fixed register holding the value frame pointer (`x21`).
    FRAME = 21_u32
    # Fixed register holding the base pointer of memory 0 (`x22`).
    MEMORY = 22_u32
    # Fixed register holding the byte size of memory 0 (`x23`).
    MEMORY_SIZE = 23_u32
    # Fixed register holding the remaining execution quantum (`x28`).
    QUANTUM = 28_u32

    # First intra-operation integer scratch register (`x16`).
    private T0 = 16_u32
    # Second intra-operation integer scratch register (`x17`).
    private T1 = 17_u32
    # First intra-operation vector/float scratch register (`v26`).
    private V0 = 26_u32
    # Second intra-operation vector/float scratch register (`v27`).
    private V1 = 27_u32
    # Zero register (`xzr`/`wzr`).
    private ZR = Asm::AArch64::ZR
    # Frame pointer register (`x29`).
    private FP = Asm::AArch64::FP
    # Link register (`x30`).
    private LR = Asm::AArch64::LR
    # Stack pointer register (`sp`).
    private SP = Asm::AArch64::SP
    # Allocatable general-purpose integer registers.
    private INTS = (0_u32..11_u32).to_a + (24_u32..27_u32).to_a
    # Allocatable floating-point and SIMD registers.
    private FLOATS = (0_u32..25_u32).to_a

    @masm = Asm::AArch64.new

    # With *far*, conditional branches reach further than 1 MiB.
    def initialize(mod : ModuleInfo, function : IR::Function, optimize : Bool, @far : Bool = false)
      super(mod, function, optimize)
    end

    # Underlying AArch64 macro-assembler.
    private getter masm

    # Returns the allocatable integer registers (`INTS`).
    private def int_registers : Array(UInt32)
      INTS
    end

    # Returns the allocatable floating-point/vector registers (`FLOATS`).
    private def float_registers : Array(UInt32)
      FLOATS
    end

    # Returns integer scratch register *n* (`x12`..`x15`).
    private def int_scratch(n : Int32) : UInt32
      12_u32 + n
    end

    # Returns floating-point/vector scratch register *n* (`v28`..`v31`).
    private def float_scratch(n : Int32) : UInt32
      28_u32 + n
    end

    # :section: Moves

    # Loads or stores at any distance from *base*.
    private def access(size : Int32, opc : UInt32, register : UInt32, base : UInt32, offset : Int64, fp : Bool = false) : Nil
      return if masm.ldst(size, opc, register, base, offset, fp)
      masm.mov_imm(T0, offset.to_u64!)
      masm.ldst_reg(size, opc, register, base, T0, fp)
    end

    # Loads or stores a 128-bit vector register at any *offset* from *base*.
    private def access_vector(load : Bool, register : UInt32, base : UInt32, offset : Int64) : Nil
      return if masm.ldst_q(load, register, base, offset)
      masm.mov_imm(T0, offset.to_u64!)
      masm.ldst_q_reg(load, register, base, T0)
    end

    # Loads value-frame *slot* into *register*.
    private def load_slot(reg_class : IR::RegClass, register : UInt32, slot : Int32) : Nil
      if reg_class.vector?
        access_vector(true, register, FRAME, slot.to_i64 * 8)
      else
        access(3, 1_u32, register, FRAME, slot.to_i64 * 8, reg_class.float?)
      end
    end

    # Stores *register* into value-frame *slot*.
    private def store_slot(reg_class : IR::RegClass, register : UInt32, slot : Int32) : Nil
      if reg_class.vector?
        access_vector(false, register, FRAME, slot.to_i64 * 8)
      else
        access(3, 0_u32, register, FRAME, slot.to_i64 * 8, reg_class.float?)
      end
    end

    # Stores 64-bit immediate *value* into value-frame *slot*.
    private def store_slot_constant(slot : Int32, value : UInt64) : Nil
      if value == 0
        access(3, 0_u32, ZR, FRAME, slot.to_i64 * 8)
      else
        masm.mov_imm(T1, value)
        access(3, 0_u32, T1, FRAME, slot.to_i64 * 8)
      end
    end

    # Moves *src* into *dst* within *reg_class*.
    private def move(reg_class : IR::RegClass, dst : UInt32, src : UInt32) : Nil
      case reg_class
      in .int?    then masm.mov(true, dst, src)
      in .float?  then masm.fmov(true, dst, src)
      in .vector? then masm.vmov(dst, src)
      end
    end

    # Materializes 64-bit integer *value* into *dst*.
    private def load_constant(dst : UInt32, value : UInt64) : Nil
      masm.mov_imm(dst, value)
    end

    # Materializes a scalar float or 128-bit vector constant (*low*, *high*) into *dst*.
    private def load_float_constant(reg_class : IR::RegClass, dst : UInt32, low : UInt64, high : UInt64) : Nil
      return masm.vzero(dst) if low == 0 && high == 0
      vector = reg_class.vector?
      # One instruction is enough for numbers with few digits.
      if (!vector || low == high) && (0..3).count { |i| low >> (16 * i) & 0xFFFF != 0 } == 1
        masm.mov_imm(T0, low)
        return vector ? masm.dup(3, dst, T0) : masm.fmov_from_int(true, dst, T0)
      end
      return masm.ldr_label(vector, dst, constant_label(low, vector ? high : 0_u64)) unless @far
      # The constants behind the code may be further away than an instruction reaches.
      masm.mov_imm(T0, low)
      masm.fmov_from_int(true, dst, T0)
      return unless vector
      masm.mov_imm(T0, high)
      masm.ins(3, dst, 1, T0)
    end

    # Emits *value* as two 32-bit little-endian words in the constant pool.
    private def emit_number(value : UInt64) : Nil
      masm.word(value.to_u32!)
      masm.word((value >> 32).to_u32!)
    end

    # Computes the high 64 bits of `a * value` into *dst* using `smulh` or `umulh`.
    private def multiply_high(dst : UInt32, a : UInt32, value : UInt64, signed : Bool) : Nil
      masm.mov_imm(T0, value)
      signed ? masm.smulh(dst, a, T0) : masm.umulh(dst, a, T0)
    end

    # Loads the 64-bit word at *offset* from `INSTANCE` into *dst*.
    private def load_instance(dst : UInt32, offset : Int32) : Nil
      access(3, 1_u32, dst, INSTANCE, offset.to_i64)
    end

    # Computes `INSTANCE + offset` into *dst*.
    private def address_instance(dst : UInt32, offset : Int32) : Nil
      add_constant(dst, INSTANCE, offset.to_u64)
    end

    # dst = src + value. Uses T0 for large values.
    private def add_constant(dst : UInt32, src : UInt32, value : UInt64) : Nil
      if Asm::AArch64.arith_imm?(value)
        masm.add_imm(true, dst, src, value)
      else
        masm.mov_imm(T0, value)
        masm.add(true, dst, src, T0)
      end
    end

    # Loads the pending exception pointer from `CONTEXT` into *dst*.
    private def load_exception(dst : UInt32) : Nil
      masm.ldr(dst, CONTEXT, offsetof(Abi::Context, @exception).to_i64)
    end

    # Loads a field of *storage* width at `base + offset` into *dst*.
    private def load_field(storage : Storage, signed : Bool, reg_class : IR::RegClass, dst : UInt32, base : UInt32, offset : Int32) : Nil
      return access_vector(true, dst, base, offset.to_i64) if storage.b128?
      access(storage.shift, signed ? 3_u32 : 1_u32, dst, base, offset.to_i64, reg_class.fp?)
    end

    # Stores *src* into a field of *storage* width at `base + offset`.
    private def store_field(storage : Storage, reg_class : IR::RegClass, src : UInt32, base : UInt32, offset : Int32) : Nil
      return access_vector(false, src, base, offset.to_i64) if storage.b128?
      access(storage.shift, 0_u32, src, base, offset.to_i64, reg_class.fp?)
    end

    # :section: Speculation

    # dst = src if *passed* holds, zero otherwise. Belongs after the branch for
    # when it does not hold, which leaves the flags alone.
    #
    # Arm recommends the instruction `csdb` after this, for processors that guess
    # the results of conditional selects too. It is left out, as in Wasmtime, since
    # it made loops that access memory more than twenty times slower.
    private def guard(dst : UInt32, src : UInt32, passed : Cond) : Nil
      if GUARDED
        masm.csel(true, dst, src, ZR, passed)
      elsif dst != src
        masm.mov(true, dst, src)
      end
    end

    # Conditionally keeps *a* in *dst* when *test* holds, or zeroes *dst* otherwise.
    private def keep_if(test : Test, dst : UInt32, a : UInt32) : Nil
      guard(dst, a, Cond.new(test.cond))
    end

    # Jumps to the address in *target*.
    private def jump_register(target : UInt32) : Nil
      masm.br(target)
      masm.speculation_barrier if GUARDED
    end

    # :section: Control flow

    # Emits the AArch64 function prologue, stack check, and baseline countdown.
    private def emit_entry : Nil
      masm.stp_pre(FP, LR, SP, -16)
      masm.mov_sp(FP, SP)
      unless @function.handlers.empty?
        # An exception handler finds its frame and instance here.
        masm.stp_pre(FRAME, INSTANCE, SP, -16)
      end
      add_constant(T0, FRAME, @frame_size.to_u64 * 8)
      masm.ldr(T1, CONTEXT, offsetof(Abi::Context, @stack_limit).to_i64)
      masm.cmp(true, T0, T1)
      defer do |slow, resume|
        emit_jump_if(Test.new(Cond::HI.value), slow)
        defer_stub(slow, resume, Stub::GrowStack)
      end
      return if @optimize
      defer do |slow, resume|
        count_down(@function.insts.size, slow)
        index = @function.index
        @deferred << -> do
          masm.bind(slow)
          masm.mov_imm(T1, index.to_u64)
          call_stub(Stub::Optimize)
          masm.b(resume)
          nil
        end
      end
    end

    # Returns the register (`T1`) used to pass an argument to runtime stubs.
    private def stub_argument : UInt32
      T1
    end

    # Decrements the function's optimization countdown by `#share(size)` and branches to *slow* if <= 0.
    private def count_down(size : Int32, slow : Asm::Label) : Nil
      countdown = @layout.function(@function.index) + offsetof(Abi::Function, @countdown)
      access(2, 1_u32, T1, INSTANCE, countdown.to_i64)
      masm.subs_imm(false, T1, T1, share(size).to_u64)
      access(2, 0_u32, T1, INSTANCE, countdown.to_i64)
      emit_jump_if(Test.new(Cond::LE.value), slow)
    end

    # Queues a deferred slow-path block that invokes *stub* with `T0` in `T1` and jumps to *resume*.
    private def defer_stub(slow, resume, stub : Stub) : Nil
      @deferred << -> do
        masm.bind(slow)
        masm.mov(true, T1, T0)
        call_stub(stub)
        record_site(0_u32)
        masm.b(resume)
        nil
      end
    end

    # Tears down the native stack frame before returning or tail-calling.
    private def emit_leave : Nil
      masm.mov_sp(SP, FP) unless @function.handlers.empty?
      masm.ldp_post(FP, LR, SP, 16)
    end

    # Emits the function epilogue, `ret`, and speculation barrier when guarded.
    private def emit_return : Nil
      emit_leave
      masm.ret
      masm.speculation_barrier if GUARDED
    end

    # Restores `FRAME`, `INSTANCE`, `MEMORY`, and `MEMORY_SIZE` at an exception handler landing pad.
    private def emit_landing : Nil
      # The stack pointer was reset to the frame record.
      masm.sub_imm(true, SP, FP, 16_u64)
      masm.ldp(FRAME, INSTANCE, SP)
      masm.ldr(T0, INSTANCE, offsetof(Abi::Instance, @memory0).to_i64)
      masm.ldp(MEMORY, MEMORY_SIZE, T0)
    end

    # Emits an unconditional branch to *label*.
    private def emit_jump(label : Asm::Label) : Nil
      masm.b(label)
    end

    # Emits a conditional branch to *label* for *test*, using a long branch sequence when `@far`.
    private def emit_jump_if(test : Test, label : Asm::Label) : Nil
      unless @far
        masm.b_cond(Cond.new(test.cond), label)
      else
        over = masm.label
        masm.b_cond(Cond.new(test.cond).invert, over)
        masm.b(label)
        masm.bind(over)
      end
    end

    # Emits a PC-relative 32-bit jump table for `IR::Op::BranchTable`.
    private def emit_jump_table(index : UInt32, targets : Array(Asm::Label)) : Nil
      return masm.b(targets[0]) if targets.size == 1
      table = masm.label
      masm.mov_imm(T1, (targets.size - 1).to_u64)
      masm.cmp(false, index, T1)
      masm.csel(true, T1, index, T1, Cond::LO)
      masm.adr(T0, table)
      # Sign extending 32-bit load.
      masm.ldst_reg(2, 2_u32, T1, T0, T1, scaled: true)
      masm.add(true, T0, T0, T1)
      jump_register(T0)
      masm.bind(table)
      targets.each { |target| masm.table_entry(target, table) }
    end

    @raise : Asm::Label?

    # Emits a trap stub loading *code* and *position* and branching to the shared raise tail.
    private def emit_trap(code : UInt32, position : UInt32) : Nil
      masm.mov_imm(T0, code.to_u64)
      masm.mov_imm(T1, position.to_u64)
      masm.b(@raise ||= masm.label)
    end

    # Emits the shared tail that jumps to `Stub::Raise`.
    private def emit_traps_end : Nil
      return unless label = @raise
      masm.bind(label)
      masm.adr(15, label)
      load_table(14_u32, Stub::Raise.table_index)
      jump_register(14)
    end

    # Loads entry *index* from `Abi::Context#table` into *dst*.
    private def load_table(dst : UInt32, index : Int32) : Nil
      masm.ldr(dst, CONTEXT, offsetof(Abi::Context, @table).to_i64)
      masm.ldr(dst, dst, index.to_i64 * 8)
    end

    # Stubs find their return address in the link register and preserve T1.
    private def call_stub(stub : Stub) : Nil
      load_table(T0, stub.table_index)
      masm.blr(T0)
    end

    # Subtracts *cost* from `QUANTUM` and branches to *slow* if negative.
    private def charge(cost : UInt64, slow : Asm::Label) : Nil
      if Asm::AArch64.arith_imm?(cost)
        masm.subs_imm(true, QUANTUM, QUANTUM, cost)
      else
        masm.mov_imm(T0, cost)
        masm.subs(true, QUANTUM, QUANTUM, T0)
      end
      emit_jump_if(Test.new(Cond::MI.value), slow)
    end

    # :section: Calls

    # Advances `FRAME` by *base* slots before a non-tail call.
    private def enter_frame(base : Int32) : Nil
      add_constant(FRAME, FRAME, base.to_u64 * 8) if base > 0
    end

    # Restores `FRAME` by subtracting *base* slots after a non-tail call.
    private def leave_frame(base : Int32) : Nil
      return if base == 0
      bytes = base.to_u64 * 8
      return masm.sub_imm(true, FRAME, FRAME, bytes) if Asm::AArch64.arith_imm?(bytes)
      masm.mov_imm(T0, bytes)
      masm.sub(true, FRAME, FRAME, T0)
    end

    # Emits a direct (or *tail*) call to function *index* with arguments at frame slot *base*.
    private def call(index : Int32, base : Int32, tail : Bool) : Nil
      own = index >= @layout.import_count
      if own
        access(3, 1_u32, T1, INSTANCE, (@layout.function(index) + offsetof(Abi::Function, @code)).to_i64)
      else
        load_instance(T0, @layout.import(index))
      end
      if tail
        emit_leave
        load_table(T1, Stub::TailCallOther.table_index) unless own
        jump_register(T1)
      else
        enter_frame_keeping(base, own ? nil : T0)
        load_table(T1, Stub::CallOther.table_index) unless own
        masm.blr(T1)
        record_site
        leave_frame(base)
      end
    end

    # Like `enter_frame`, without changing *keep*.
    private def enter_frame_keeping(base : Int32, keep : UInt32?) : Nil
      bytes = base.to_u64 * 8
      if keep && !Asm::AArch64.arith_imm?(bytes)
        masm.mov_imm(T1, bytes)
        masm.add(true, FRAME, FRAME, T1)
      else
        enter_frame(base)
      end
    end

    # Calls the function in T0, which may belong to another instance.
    private def call_function(base : Int32, tail : Bool) : Nil
      if tail
        emit_leave
        load_table(T1, Stub::TailCallOther.table_index)
        jump_register(T1)
        return
      end
      enter_frame_keeping(base, T0)
      masm.ldr(T1, T0, offsetof(Abi::Function, @instance).to_i64)
      masm.cmp(true, T1, INSTANCE)
      position = @inst.position
      defer do |slow, resume|
        emit_jump_if(Test.new(Cond::NE.value), slow)
        # Code of another module would misinterpret this instance.
        guard(T0, T0, Cond::EQ)
        masm.ldr(T1, T0, offsetof(Abi::Function, @code).to_i64)
        masm.blr(T1)
        record_site
        @deferred << -> do
          masm.bind(slow)
          load_table(T1, Stub::CallOther.table_index)
          masm.blr(T1)
          record_site(position)
          masm.b(resume)
          nil
        end
      end
      leave_frame(base)
    end

    # Emits a null-checked call (or tail call) through function reference *function*.
    private def call_ref(inst : IR::Inst, function : UInt32) : Nil
      masm.cmp_imm(true, function, 0_u64)
      emit_jump_if(Test.new(Cond::EQ.value), trap_label(TrapCode::NullFunctionReference))
      masm.mov(true, T0, function)
      call_function(inst.imm.to_i32, inst.flag)
    end

    # Emits a table lookup, null check, type check, and call for `IR::Op::CallIndirect`.
    private def call_indirect(inst : IR::Inst, index : UInt32) : Nil
      function = 15_u32
      table_address(inst.aux, index, TrapCode::UndefinedElement)
      masm.ldr(function, T0)
      masm.cmp_imm(true, function, 0_u64)
      emit_jump_if(Test.new(Cond::EQ.value), trap_label(TrapCode::UninitializedElement))
      compare_function_type(function, inst.code.to_i32)
      return call_checked(inst.imm.to_i32, function, inst.code.to_i32) unless inst.flag
      emit_jump_if(Test.new(Cond::NE.value), trap_label(TrapCode::IndirectCallTypeMismatch))
      guard(T0, function, Cond::EQ)
      call_function(inst.imm.to_i32, true)
    end

    # Sets the flags to equal if *function* is of a subtype of type *index*.
    private def compare_function_type(function : UInt32, index : Int32) : Nil
      done = masm.label
      masm.ldr(T0, function)
      compare_type(T0, index, @mod.types[index].depth, @mod.types.section[index].final?, done)
      masm.bind(done)
    end

    # Calls *function* if the flags say that its type is right. Looks at its
    # instance too before branching, so that one branch and one guard do for both.
    private def call_checked(base : Int32, function : UInt32, index : Int32) : Nil
      masm.ldr(T1, function, offsetof(Abi::Function, @instance).to_i64)
      masm.ccmp(true, T1, INSTANCE, Cond::EQ)
      position = @inst.position
      defer do |slow, resume|
        emit_jump_if(Test.new(Cond::NE.value), slow)
        guard(T0, function, Cond::EQ)
        enter_frame_keeping(base, T0)
        masm.ldr(T1, T0, offsetof(Abi::Function, @code).to_i64)
        masm.blr(T1)
        record_site
        mismatch = trap_label(TrapCode::IndirectCallTypeMismatch)
        @deferred << -> do
          masm.bind(slow)
          compare_function_type(function, index)
          masm.b_cond(Cond::NE, mismatch)
          guard(T0, function, Cond::EQ)
          enter_frame_keeping(base, T0)
          load_table(T1, Stub::CallOther.table_index)
          masm.blr(T1)
          record_site(position)
          masm.b(resume)
          nil
        end
      end
      leave_frame(base)
    end

    # Sets the flags to equal if the runtime type in *type* is a subtype of type
    # *index*. May go to *done* early. Changes *type*.
    private def compare_type(type : UInt32, index : Int32, depth : Int32, final : Bool, done : Asm::Label) : Nil
      expected = 14_u32
      load_type(expected, index)
      return masm.cmp(true, type, expected) if final
      if depth >= MIN_ANCESTORS
        masm.ldst(2, 1_u32, T1, type, offsetof(Abi::TypeInfo, @depth).to_i64)
        masm.cmp_imm(false, T1, depth.to_u64)
        # Not equal, because a lower depth differs.
        masm.b_cond(Cond::LO, done)
        guard(type, type, Cond::HS)
      end
      masm.ldr(T1, type, sizeof(Abi::TypeInfo).to_i64 + depth * 8)
      masm.cmp(true, T1, expected)
    end

    # Loads the `Abi::TypeInfo*` pointer for module type *index* into *dst*.
    private def load_type(dst : UInt32, index : Int32) : Nil
      offset = (@layout.types + index * 8).to_i64
      return if masm.ldst(3, 1_u32, dst, INSTANCE, offset)
      masm.mov_imm(dst, offset.to_u64)
      masm.ldst_reg(3, 1_u32, dst, INSTANCE, dst)
    end

    # Calls runtime *helper* with `CONTEXT`, `INSTANCE`, slot pointer *base*, and *imm*.
    private def call_helper(helper : Helper, base : Int32, imm : UInt64) : Nil
      masm.mov(true, 0, CONTEXT)
      masm.mov(true, 1, INSTANCE)
      add_constant(2_u32, FRAME, base.to_u64 * 8)
      masm.mov_imm(3, imm)
      load_table(T1, helper.value)
      # Helpers charge for work that depends on their operands.
      masm.str(QUANTUM, CONTEXT, offsetof(Abi::Context, @quantum).to_i64)
      masm.blr(T1)
      masm.ldr(QUANTUM, CONTEXT, offsetof(Abi::Context, @quantum).to_i64)
      masm.cmp_imm(false, 0, 0_u64)
      emit_jump_if(Test.new(Cond::NE.value), trap_label(TrapCode::Pending))
      # Most helpers let other fibers run now and then, and these can grow memory.
      masm.ldr(T0, INSTANCE, offsetof(Abi::Instance, @memory0).to_i64)
      masm.ldp(MEMORY, MEMORY_SIZE, T0)
    end

    # :section: Comparisons

    # Emits an integer or floating-point comparison for opcode *code* and returns the `Test`.
    private def compare(code : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Test
      opcode = AST::Opcode.new(code.to_u16)
      if opcode.value >= AST::Opcode::F32Eq.value
        masm.fcmp(opcode.value >= AST::Opcode::F64Eq.value, a, b.not_nil!)
        return Test.new(FLOAT_CONDITIONS[(code - AST::Opcode::F32Eq.value) % 6].value)
      end
      wide = opcode.value >= AST::Opcode::I64Eqz.value
      return compare_zero(wide, a) if opcode.i32_eqz? || opcode.i64_eqz?
      if b
        masm.cmp(wide, a, b)
      else
        compare_constant(wide, a, imm)
      end
      first = wide ? AST::Opcode::I64Eq : AST::Opcode::I32Eq
      Test.new(INT_CONDITIONS[code - first.value].value)
    end

    # AArch64 condition codes for integer comparisons in Wasm opcode order.
    private INT_CONDITIONS = [Cond::EQ, Cond::NE, Cond::LT, Cond::LO, Cond::GT, Cond::HI, Cond::LE, Cond::LS, Cond::GE, Cond::HS]
    # AArch64 condition codes for floating-point comparisons in Wasm opcode order.
    private FLOAT_CONDITIONS = [Cond::EQ, Cond::NE, Cond::MI, Cond::GT, Cond::LS, Cond::GE]

    # Compares integer register *a* against zero.
    private def compare_zero(wide : Bool, a : UInt32) : Test
      masm.cmp_imm(wide, a, 0_u64)
      Test.new(Cond::EQ.value)
    end

    # Compares integer register *a* against immediate *imm*.
    private def compare_constant(wide : Bool, a : UInt32, imm : UInt64) : Nil
      negated = wide ? 0_u64 &- imm : (0_u32 &- imm.to_u32!).to_u64
      if Asm::AArch64.arith_imm?(imm)
        masm.cmp_imm(wide, a, imm)
      elsif Asm::AArch64.arith_imm?(negated)
        masm.adds_imm(wide, ZR, a, negated)
      else
        masm.mov_imm(T0, imm)
        masm.cmp(wide, a, T0)
      end
    end

    # Returns *test* with its AArch64 condition code inverted.
    private def invert(test : Test) : Test
      Test.new(Cond.new(test.cond).invert.value)
    end

    # Materializes boolean *test* (0 or 1) into *dst* via `cset`.
    private def set_if(test : Test, dst : UInt32) : Nil
      masm.cset(dst, Cond.new(test.cond))
    end

    # Selects *a* when *test* holds or *b* otherwise into *dst* without branching.
    private def select_if(reg_class : IR::RegClass, test : Test, dst : UInt32, a : UInt32, b : UInt32) : Nil
      cond = Cond.new(test.cond)
      case reg_class
      in .int?   then masm.csel(true, dst, a, b, cond)
      in .float? then masm.fcsel(true, dst, a, b, cond)
      in .vector?
        # Without a branch, like the others: a program may rely on the time not
        # depending on the condition.
        masm.csetm(T0, cond)
        masm.dup(3, V0, T0)
        masm.vbsl(V0, a, b)
        masm.vmov(dst, V0)
      end
    end

    # :section: Numbers

    # Emits a non-comparison numeric instruction *code* into *dst*.
    private def numeric(code : UInt32, dst : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Nil
      return truncate_saturating(code - Numeric::SATURATING, dst, a) if code >= Numeric::SATURATING
      opcode = AST::Opcode.new(code.to_u16)
      case code
      when 0x67..0x69 then count_bits(false, code - 0x67, dst, a)
      when 0x79..0x7B then count_bits(true, code - 0x79, dst, a)
      when 0x6A..0x78 then int_binary(false, code - 0x6A, dst, a, b, imm)
      when 0x7C..0x8A then int_binary(true, code - 0x7C, dst, a, b, imm)
      when 0x8B..0x98 then float(false, code - 0x8B, dst, a, b)
      when 0x99..0xA6 then float(true, code - 0x99, dst, a, b)
      else                 convert(opcode, dst, a)
      end
    end

    # Emits `clz` (*op* == 0), `ctz` (*op* == 1), or `popcnt` (*op* == 2) on *a* into *dst*.
    private def count_bits(wide : Bool, op : UInt32, dst : UInt32, a : UInt32) : Nil
      case op
      when 0
        masm.clz(wide, dst, a)
      when 1
        masm.rbit(wide, dst, a)
        masm.clz(wide, dst, dst)
      else
        masm.fmov_from_int(wide, V0, a)
        masm.simd_misc(0, 0, 0x05, V0, V0)   # cnt
        masm.simd_across(0, 0, 0x1B, V0, V0) # addv
        masm.fmov_to_int(false, dst, V0)
      end
    end

    # *op* counts from `add` in the order of the opcodes.
    private def int_binary(wide : Bool, op : UInt32, dst : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Nil
      return if b.nil? && int_constant(wide, op, dst, a, imm)
      unless b
        masm.mov_imm(T0, imm)
        b = T0
      end
      case op
      when  0 then masm.add(wide, dst, a, b)
      when  1 then masm.sub(wide, dst, a, b)
      when  2 then masm.mul(wide, dst, a, b)
      when  3 then divide_signed(wide, dst, a, b)
      when  4 then check_divisor(wide, b) && masm.udiv(wide, dst, a, b)
      when  5 then check_divisor(wide, b) && remainder(wide, dst, a, b) { masm.sdiv(wide, T1, a, b) }
      when  6 then check_divisor(wide, b) && remainder(wide, dst, a, b) { masm.udiv(wide, T1, a, b) }
      when  7 then masm.and(wide, dst, a, b)
      when  8 then masm.orr(wide, dst, a, b)
      when  9 then masm.eor(wide, dst, a, b)
      when 10 then masm.lslv(wide, dst, a, b)
      when 11 then masm.asrv(wide, dst, a, b)
      when 12 then masm.lsrv(wide, dst, a, b)
      when 13
        masm.sub(wide, T1, ZR, b)
        masm.rorv(wide, dst, a, T1)
      else masm.rorv(wide, dst, a, b)
      end
    end

    # Emits an operation with a constant operand if there is a short form.
    private def int_constant(wide : Bool, op : UInt32, dst : UInt32, a : UInt32, imm : UInt64) : Bool
      width = wide ? 64 : 32
      negated = wide ? 0_u64 &- imm : (0_u32 &- imm.to_u32!).to_u64
      shift = (imm & (width - 1)).to_i32
      case op
      when 0, 1
        plus, minus = op == 0 ? {imm, negated} : {negated, imm}
        if Asm::AArch64.arith_imm?(plus)
          masm.add_imm(wide, dst, a, plus)
        elsif Asm::AArch64.arith_imm?(minus)
          masm.sub_imm(wide, dst, a, minus)
        else
          return false
        end
      when 2
        return false unless imm.popcount == 1
        masm.lsl_imm(wide, dst, a, imm.trailing_zeros_count.to_i32)
      when 7 then return masm.and_imm(wide, dst, a, imm)
      when 8 then return masm.orr_imm(wide, dst, a, imm)
      when 9 then return masm.eor_imm(wide, dst, a, imm)
      when 4, 6
        return false unless imm.popcount == 1
        bits = imm.trailing_zeros_count.to_i32
        if op == 4
          masm.lsr_imm(wide, dst, a, bits)
        elsif bits == 0
          masm.mov_imm(dst, 0_u64)
        else
          masm.and_imm(wide, dst, a, imm - 1)
        end
      when 10 then masm.lsl_imm(wide, dst, a, shift)
      when 11 then masm.asr_imm(wide, dst, a, shift)
      when 12 then masm.lsr_imm(wide, dst, a, shift)
      when 13 then masm.ror_imm(wide, dst, a, (width - shift) % width)
      when 14 then masm.ror_imm(wide, dst, a, shift)
      else         return false
      end
      true
    end

    # Traps with `TrapCode::IntegerDivideByZero` if divisor *b* is zero.
    private def check_divisor(wide : Bool, b : UInt32) : Bool
      masm.cmp_imm(wide, b, 0_u64)
      emit_jump_if(Test.new(Cond::EQ.value), trap_label(TrapCode::IntegerDivideByZero))
      true
    end

    # Emits signed integer division `dst = a / b` with zero-divisor and `MIN / -1` overflow checks.
    private def divide_signed(wide : Bool, dst : UInt32, a : UInt32, b : UInt32) : Nil
      check_divisor(wide, b)
      safe = masm.label
      masm.adds_imm(wide, ZR, b, 1_u64)
      masm.b_cond(Cond::NE, safe)
      # Only the lowest number overflows when one is subtracted.
      masm.subs_imm(wide, ZR, a, 1_u64)
      emit_jump_if(Test.new(Cond::VS.value), trap_label(TrapCode::IntegerOverflow))
      masm.bind(safe)
      masm.sdiv(wide, dst, a, b)
    end

    # Computes `dst = a - (quotient * b)` after yielding to compute the quotient into `T1`.
    private def remainder(wide : Bool, dst : UInt32, a : UInt32, b : UInt32, &) : Nil
      yield
      masm.msub(wide, dst, T1, b, a)
    end

    # *op* counts from `abs` in the order of the opcodes.
    private def float(double : Bool, op : UInt32, dst : UInt32, a : UInt32, b : UInt32?) : Nil
      case op
      when 0 then masm.fabs(double, dst, a)
      when 1 then masm.fneg(double, dst, a)
      when 2 then masm.frintp(double, dst, a)
      when 3 then masm.frintm(double, dst, a)
      when 4 then masm.frintz(double, dst, a)
      when 5 then masm.frintn(double, dst, a)
      when 6 then masm.fsqrt(double, dst, a)
      else
        b = b.not_nil!
        case op
        when  7 then masm.fadd(double, dst, a, b)
        when  8 then masm.fsub(double, dst, a, b)
        when  9 then masm.fmul(double, dst, a, b)
        when 10 then masm.fdiv(double, dst, a, b)
        when 11 then masm.fmin(double, dst, a, b)
        when 12 then masm.fmax(double, dst, a, b)
        else
          masm.mov_imm(T0, double ? 1_u64 << 63 : 1_u64 << 31)
          masm.fmov_from_int(true, V0, T0)
          masm.vbsl(V0, b, a)
          masm.fmov(true, dst, V0)
        end
      end
    end

    # Emits scalar integer/float conversion, sign-extension, reinterpret, or trapping truncation.
    private def convert(opcode : AST::Opcode, dst : UInt32, a : UInt32) : Nil
      case opcode
      when .i32_wrap_i64?, .i64_extend_i32_u? then masm.mov(false, dst, a)
      when .i64_extend_i32_s?                 then masm.sxt(true, dst, a, 32)
      when .i32_extend8_s?                    then masm.sxt(false, dst, a, 8)
      when .i32_extend16_s?                   then masm.sxt(false, dst, a, 16)
      when .i64_extend8_s?                    then masm.sxt(true, dst, a, 8)
      when .i64_extend16_s?                   then masm.sxt(true, dst, a, 16)
      when .i64_extend32_s?                   then masm.sxt(true, dst, a, 32)
      when .f32_convert_i32_s?                then masm.scvtf(false, false, dst, a)
      when .f32_convert_i32_u?                then masm.ucvtf(false, false, dst, a)
      when .f32_convert_i64_s?                then masm.scvtf(true, false, dst, a)
      when .f32_convert_i64_u?                then masm.ucvtf(true, false, dst, a)
      when .f64_convert_i32_s?                then masm.scvtf(false, true, dst, a)
      when .f64_convert_i32_u?                then masm.ucvtf(false, true, dst, a)
      when .f64_convert_i64_s?                then masm.scvtf(true, true, dst, a)
      when .f64_convert_i64_u?                then masm.ucvtf(true, true, dst, a)
      when .f32_demote_f64?                   then masm.fcvt(false, dst, a)
      when .f64_promote_f32?                  then masm.fcvt(true, dst, a)
      when .i32_reinterpret_f32?              then masm.fmov_to_int(false, dst, a)
      when .i64_reinterpret_f64?              then masm.fmov_to_int(true, dst, a)
      when .f32_reinterpret_i32?              then masm.fmov_from_int(false, dst, a)
      when .f64_reinterpret_i64?              then masm.fmov_from_int(true, dst, a)
      when .i32_trunc_f32_s?                  then truncate(0_u32, dst, a)
      when .i32_trunc_f32_u?                  then truncate(1_u32, dst, a)
      when .i32_trunc_f64_s?                  then truncate(2_u32, dst, a)
      when .i32_trunc_f64_u?                  then truncate(3_u32, dst, a)
      when .i64_trunc_f32_s?                  then truncate(4_u32, dst, a)
      when .i64_trunc_f32_u?                  then truncate(5_u32, dst, a)
      when .i64_trunc_f64_s?                  then truncate(6_u32, dst, a)
      when .i64_trunc_f64_u?                  then truncate(7_u32, dst, a)
      else                                         raise "BUG: unexpected numeric instruction #{opcode}"
      end
    end

    # *op* is the value of an `AST::FcOpcode`: bit 0 unsigned, bit 1 from f64,
    # bit 2 to i64.
    private def truncate_saturating(op : UInt32, dst : UInt32, a : UInt32) : Nil
      wide, double = op.bit(2) == 1, op.bit(1) == 1
      if op.bit(0) == 1
        masm.fcvtzu(wide, double, dst, a)
      else
        masm.fcvtzs(wide, double, dst, a)
      end
    end

    # Emits a trapping float-to-integer truncation with NaN and range checks.
    private def truncate(op : UInt32, dst : UInt32, a : UInt32) : Nil
      double = op.bit(1) == 1
      masm.fcmp(double, a, a)
      emit_jump_if(Test.new(Cond::VS.value), trap_label(TrapCode::InvalidConversionToInteger))
      low, inclusive, high = TruncationLimits.for(op)
      overflow = trap_label(TrapCode::IntegerOverflow)
      load_limit(double, low)
      masm.fcmp(double, a, V0)
      emit_jump_if(Test.new((inclusive ? Cond::LT : Cond::LE).value), overflow)
      load_limit(double, high)
      masm.fcmp(double, a, V0)
      emit_jump_if(Test.new(Cond::GE.value), overflow)
      truncate_saturating(op, dst, a)
    end

    # Loads floating-point bound *value* into scratch register `V0`.
    private def load_limit(double : Bool, value : Float64) : Nil
      masm.mov_imm(T0, double ? value.unsafe_as(UInt64) : value.to_f32.unsafe_as(UInt32).to_u64)
      masm.fmov_from_int(double, V0, T0)
    end

    # :section: Memories, tables and objects

    # Where a checked access goes: `base + index` or `base + offset`. If *narrow*,
    # only the low half of the index counts.
    private record Address, base : UInt32, index : UInt32?, offset : Int64, narrow : Bool = false

    # Checks that *size* bytes at *address* plus the offset are in bounds.
    private def memory_address(inst : IR::Inst, address : UInt32, size : Int32) : Address
      base, limit = MEMORY, MEMORY_SIZE
      if inst.aux != 0
        load_instance(T1, @layout.memories + inst.aux * 8)
        base = limit = T1
      end
      ending = inst.imm &+ size
      if inst.imm <= UInt32::MAX && checked?(inst.a, inst.aux, ending)
        masm.ldr(T1, T1) if inst.aux != 0
        return present_address(base, address, inst.imm, size, narrow?(inst.aux))
      end
      if faults?(inst, ending)
        if !torn?(inst, size, 1)
          record_access(inst, ending)
          return present_address(base, address, inst.imm, size, true)
        elsif ending <= 4096
          record_access(inst, ending)
          masm.add_narrow(T0, base, address)
          # The last byte tells about all.
          masm.ldst(0, 1_u32, ZR, T0, ending.to_i64 - 1)
          return Address.new(T0, nil, inst.imm.to_i64) if direct_offset?(inst.imm, size)
          masm.add_imm(true, T0, T0, inst.imm)
          return Address.new(T0, nil, 0_i64)
        end
      end

      out_of_bounds = trap_label(TrapCode::MemoryOutOfBounds)
      if inst.imm > UInt64::MAX - size
        masm.b(out_of_bounds)
        return Address.new(MEMORY, ZR, 0_i64)
      end
      if Asm::AArch64.arith_imm?(ending)
        inst.flag ? masm.adds_imm(true, T0, address, ending) : masm.add_imm(true, T0, address, ending)
      else
        masm.mov_imm(T0, ending)
        inst.flag ? masm.adds(true, T0, address, T0) : masm.add_narrow(T0, T0, address)
      end
      # The highest number is always out of bounds.
      masm.csinv(true, T0, T0, ZR, Cond::LO) if inst.flag
      if inst.aux != 0
        # The base is loaded over the pointer once the size is compared.
        masm.ldr(15, T1, offsetof(Abi::Memory, @size).to_i64)
        masm.cmp(true, T0, 15)
        masm.ldr(T1, T1)
        emit_jump_if(Test.new(Cond::HI.value), out_of_bounds)
      else
        masm.cmp(true, T0, limit)
        shared?(0) ? check_grown(out_of_bounds) : emit_jump_if(Test.new(Cond::HI.value), out_of_bounds)
      end
      if reserved?(inst.aux, ending)
        @checked[inst.a] = Checked.new(inst.aux, ending)
        if Asm::AArch64.arith_imm?(ending) || direct_offset?(inst.imm, size)
          return present_address(base, address, inst.imm, size, true)
        end
        masm.add(true, T0, T0, base)
        Address.new(T0, nil, -size.to_i64)
      elsif !GUARDED
        remember_check(inst, ending) if inst.imm <= UInt32::MAX
        return Address.new(base, address, 0_i64) if inst.imm == 0
        masm.add(true, T0, T0, base)
        Address.new(T0, nil, -size.to_i64)
      elsif inst.imm <= UInt32::MAX && always_present?(inst.aux, ending)
        # An address of zero is harmless.
        index = shared_check?(inst, ending) ? address : T0
        guard(index, address, Cond::LS)
        remember_check(inst, ending) if index == address
        present_address(base, index, inst.imm, size)
      else
        # The offset alone may be out of bounds, so clear all of it.
        masm.add(true, T0, T0, base)
        masm.sub_imm(true, T0, T0, size.to_u64)
        guard(T0, T0, Cond::LS)
        Address.new(T0, nil, 0_i64)
      end
    end

    # Address of *size* bytes in bounds. *base* may be T1 and *index* T0.
    private def present_address(base : UInt32, index : UInt32, offset : UInt64, size : Int32, narrow : Bool = false) : Address
      return Address.new(base, index, 0_i64, narrow) if offset == 0
      narrow ? masm.add_narrow(T0, base, index) : masm.add(true, T0, base, index)
      return Address.new(T0, nil, offset.to_i64) if direct_offset?(offset, size)
      masm.mov_imm(T1, offset)
      Address.new(T0, T1, 0_i64)
    end

    # Whether loads and stores have room for *offset*.
    private def direct_offset?(offset : UInt64, size : Int32) : Bool
      offset < 256 || (offset < 4096 * size && offset % size == 0)
    end

    # Goes to *out_of_bounds* if T0 is above the current size of the first memory,
    # after it was compared with the last known one.
    private def check_grown(out_of_bounds : Asm::Label) : Nil
      defer do |slow, resume|
        emit_jump_if(Test.new(Cond::HI.value), slow)
        @deferred << -> do
          masm.bind(slow)
          load_shared_size(0, MEMORY_SIZE, T1)
          masm.cmp(true, T0, MEMORY_SIZE)
          emit_jump_if(Test.new(Cond::HI.value), out_of_bounds)
          emit_jump(resume)
          nil
        end
      end
    end

    # dst = size in bytes that a thread sees which knows of the last growth.
    private def load_shared_size(memory : Int32, dst : UInt32, temporary : UInt32) : Nil
      load_instance(temporary, @layout.memories + memory * 8)
      masm.add_imm(true, temporary, temporary, offsetof(Abi::Memory, @size).to_u64)
      masm.ldar(3, dst, temporary)
    end

    # Emits a scalar load or store at *address*.
    private def at(address : Address, size : Int32, opc : UInt32, register : UInt32, fp : Bool = false) : Nil
      if index = address.index
        masm.ldst_reg(size, opc, register, address.base, index, fp, narrow: address.narrow)
      else
        masm.ldst(size, opc, register, address.base, address.offset, fp) || raise "BUG: unencodable offset"
      end
    end

    # Emits a 128-bit vector load or store at *address*.
    private def vector_at(address : Address, load : Bool, register : UInt32) : Nil
      if index = address.index
        masm.ldst_q_reg(load, register, address.base, index, address.narrow)
      else
        masm.ldst_q(load, register, address.base, address.offset) || raise "BUG: unencodable offset"
      end
    end

    # Size and `opc` field of the loads and stores, from `i32.load` on.
    private ACCESSES = [
      {2, 1, false}, {3, 1, false}, {2, 1, true}, {3, 1, true},
      {0, 3, false}, {0, 1, false}, {1, 3, false}, {1, 1, false},
      {0, 2, false}, {0, 1, false}, {1, 2, false}, {1, 1, false}, {2, 2, false}, {2, 1, false},
      {2, 0, false}, {3, 0, false}, {2, 0, true}, {3, 0, true},
      {0, 0, false}, {1, 0, false}, {0, 0, false}, {1, 0, false}, {2, 0, false},
    ]

    # Emits a linear memory load (scalar or vector) for *inst* into *dst*.
    private def load_memory(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      return load_vector(inst, address, dst) if inst.code >= Vector::ACCESS
      size, opc, fp = ACCESSES[inst.code - AST::Opcode::I32Load.value]
      at(memory_address(inst, address, 1 << size), size, opc.to_u32, dst, fp)
    end

    # Emits a linear memory store (scalar or vector) of *value* for *inst*.
    private def store_memory(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      return vector_at(memory_address(inst, address, 16), false, value) if inst.code >= Vector::ACCESS
      size, opc, fp = ACCESSES[inst.code - AST::Opcode::I32Load.value]
      at(memory_address(inst, address, 1 << size), size, opc.to_u32, value, fp)
    end

    # Emits a SIMD vector load (full, zero-extended, splat, or widening) into *dst*.
    private def load_vector(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      opcode = AST::SimdOpcode.new(inst.code - Vector::ACCESS)
      case opcode
      when .v128_load?
        vector_at(memory_address(inst, address, 16), true, dst)
      when .v128_load32_zero?
        at(memory_address(inst, address, 4), 2, 1_u32, dst, fp: true)
      when .v128_load64_zero?
        at(memory_address(inst, address, 8), 3, 1_u32, dst, fp: true)
      when .v128_load8_splat?, .v128_load16_splat?, .v128_load32_splat?, .v128_load64_splat?
        size = (opcode.value - AST::SimdOpcode::V128Load8Splat.value).to_i32
        at(memory_address(inst, address, 1 << size), size, 1_u32, dst, fp: true)
        masm.dup_lane(size, dst, dst, 0)
      else
        # Widening loads, in pairs of signed and unsigned.
        kind = opcode.value - AST::SimdOpcode::V128Load8x8S.value
        at(memory_address(inst, address, 8), 3, 1_u32, dst, fp: true)
        masm.simd_shift_imm((kind & 1).to_i32, 8 << (kind >> 1), 0x14, dst, dst, q: false)
      end
    end

    # Loads a single lane from memory into *vector* and writes the result to *dst*.
    private def load_lane(inst : IR::Inst, address : UInt32, vector : UInt32, dst : UInt32) : Nil
      size = (inst.code - AST::SimdOpcode::V128Load8Lane.value).to_i32
      at(memory_address(inst, address, 1 << size), size, 1_u32, T0)
      masm.vmov(dst, vector)
      masm.ins(size, dst, inst.imm2.to_i32, T0)
    end

    # Stores a single lane of *vector* to linear memory.
    private def store_lane(inst : IR::Inst, address : UInt32, vector : UInt32) : Nil
      size = (inst.code - AST::SimdOpcode::V128Store8Lane.value).to_i32
      masm.dup_lane(size, V0, vector, inst.imm2.to_i32)
      at(memory_address(inst, address, 1 << size), size, 0_u32, V0, fp: true)
    end

    # Loads the current page count of *memory* into *dst*.
    private def memory_size(memory : Int32, dst : UInt32) : Nil
      size = MEMORY_SIZE
      if shared?(memory)
        load_shared_size(memory, T0, T0)
        size = T0
      elsif memory != 0
        load_instance(T0, @layout.memories + memory * 8)
        masm.ldr(T0, T0, offsetof(Abi::Memory, @size).to_i64)
        size = T0
      end
      masm.lsr_imm(true, dst, size, 16)
    end

    # Leaves the address of an element in T0 after checking the index.
    private def table_address(table : Int32, index : UInt32, trap : TrapCode) : Nil
      load_instance(T1, @layout.tables + table * 8)
      if @mod.tables[table].shared?
        # The base never changes.
        masm.ldr(T0, T1)
        load_shared_table_size(T1, T1)
      else
        masm.ldp(T0, T1, T1)
      end
      masm.cmp(true, index, T1)
      emit_jump_if(Test.new(Cond::HS.value), trap_label(trap))
      masm.add_lsl(true, T0, T0, index, 3)
      guard(T0, T0, Cond::LO)
    end

    # Atomically loads the size of shared *table* with acquire semantics (`ldar`) into *dst*.
    private def load_shared_table_size(dst : UInt32, table : UInt32) : Nil
      masm.add_imm(true, dst, table, offsetof(Abi::Table, @size).to_u64)
      masm.ldar(3, dst, dst)
    end

    # Loads element *index* of table `inst.aux` into *dst*.
    private def table_get(inst : IR::Inst, index : UInt32, dst : UInt32) : Nil
      table_address(inst.aux, index, TrapCode::TableOutOfBounds)
      masm.ldr(dst, T0)
    end

    # Stores *value* at *index* in table `inst.aux`.
    private def table_set(inst : IR::Inst, index : UInt32, value : UInt32) : Nil
      table_address(inst.aux, index, TrapCode::TableOutOfBounds)
      masm.str(value, T0)
    end

    # Leaves the address of an element in T0, short of the array header.
    private def element_address(array : UInt32, index : UInt32, storage : Storage) : Nil
      masm.cmp_imm(true, array, 0_u64)
      emit_jump_if(Test.new(Cond::EQ.value), trap_label(TrapCode::NullArrayReference))
      masm.ldst(2, 1_u32, T1, array, offsetof(Abi::ArrayObject, @size).to_i64)
      masm.cmp(false, index, T1)
      emit_jump_if(Test.new(Cond::HS.value), trap_label(TrapCode::ArrayOutOfBounds))
      masm.add_lsl(true, T0, array, index, storage.shift)
      guard(T0, T0, Cond::LO)
    end

    # Loads element *index* of *array* into *dst*.
    private def array_get(inst : IR::Inst, array : UInt32, index : UInt32, dst : UInt32) : Nil
      storage = Storage.new(inst.code)
      element_address(array, index, storage)
      load_field(storage, inst.flag, @registers[inst.dst].reg_class, dst, T0, sizeof(Abi::ArrayObject))
    end

    # Stores *value* into element *index* of *array*.
    private def array_set(inst : IR::Inst, array : UInt32, index : UInt32, value : UInt32) : Nil
      storage = Storage.new(inst.code)
      element_address(array, index, storage)
      store_field(storage, @registers[inst.c].reg_class, value, T0, sizeof(Abi::ArrayObject))
    end

    # Tests whether *value* matches the reference type in *inst*, storing 0 or 1 in *dst*.
    private def type_test(inst : IR::Inst, value : UInt32, dst : UInt32) : Nil
      done = masm.label
      kind = IR::TestKind.new(inst.code)
      return masm.mov_imm(dst, 1_u64) if kind.all? && inst.flag
      if inst.flag
        # Computed, so that it is right even if the branch was guessed wrong.
        masm.cmp_imm(true, value, 0_u64)
        masm.cset(dst, Cond::EQ)
        masm.b_cond(Cond::EQ, done)
      end
      case kind
      in .all?
        masm.cmp_imm(true, value, 0_u64)
        masm.cset(dst, Cond::NE)
      in .none?
        masm.mov_imm(dst, 0_u64)
      in .i31?
        masm.ands_imm(true, ZR, value, 1_u64)
        masm.cset(dst, Cond::NE)
      in .eq?
        # Neither null nor a host value.
        masm.ands_imm(true, T0, value, 3_u64)
        masm.cmp_imm(true, T0, 2_u64)
        masm.cset(dst, Cond::NE)
        unless inst.flag
          masm.cmp_imm(true, value, 0_u64)
          masm.csel(true, dst, ZR, dst, Cond::EQ)
        end
      in .struct?, .array?
        object_type(value, dst, done, inst.flag)
        masm.ldst(2, 1_u32, T0, T0, offsetof(Abi::TypeInfo, @kind).to_i64)
        masm.cmp_imm(false, T0, (kind.struct? ? ObjectKind::Struct : ObjectKind::Array).value.to_u64)
        masm.cset(dst, Cond::EQ)
      in .concrete?, .final?
        object_type(value, dst, done, inst.flag)
        compared = masm.label
        compare_type(T0, inst.aux, inst.imm.to_i32, kind.final?, compared)
        masm.bind(compared)
        masm.cset(dst, Cond::EQ)
      end
      masm.bind(done)
    end

    # Loads the runtime type of an object into T0. Leaves with a result of zero
    # if the value is not an object.
    private def object_type(value : UInt32, dst : UInt32, done : Asm::Label, not_null : Bool) : Nil
      masm.mov_imm(dst, 0_u64)
      masm.cbz(true, value, done) unless not_null
      masm.ands_imm(true, ZR, value, 3_u64)
      masm.b_cond(Cond::NE, done)
      guard(T0, value, Cond::EQ)
      masm.ldr(T0, T0)
    end
  end

  # :nodoc:
  # Range of floating point numbers that convert to an integer.
  module TruncationLimits
    # Lower limit, whether it is included, and the excluded upper limit for a
    # conversion numbered like `AST::FcOpcode`.
    def self.for(op : UInt32) : {Float64, Bool, Float64}
      bits = op.bit(2) == 1 ? 64 : 32
      return {-1.0, false, 2.0 ** bits} if op.bit(0) == 1
      # Only f64 has numbers between the lowest i32 and the integer below it.
      return {-2.0 ** 31 - 1, false, 2.0 ** 31} if bits == 32 && op.bit(1) == 1
      {-(2.0 ** (bits - 1)), true, 2.0 ** (bits - 1)}
    end
  end
end
