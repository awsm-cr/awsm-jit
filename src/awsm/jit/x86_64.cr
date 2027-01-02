require "./code_gen"

module Awsm::JIT
  # :nodoc:
  # Encodes operations for x86-64 processors with SSE4.2 and POPCNT, which is
  # what the baseline "x86-64-v2" promises.
  #
  # rax, r10 and r11 are free for use inside a single operation, as are xmm10 to
  # xmm15. rax holds operands and results that live in slots. Where there are more
  # of them, instructions use them in memory, or what `taken_registers` says.
  # There are too few registers to keep the size of the memory
  # and the quantum in one, so these are in the context.
  class CodeGen::X86_64 < CodeGen
    # Condition code alias for `Asm::X86_64::Cond`.
    alias Cond = Asm::X86_64::Cond
    # Memory operand alias for `Asm::X86_64::Mem`.
    alias Mem = Asm::X86_64::Mem
    # ALU opcode alias for `Asm::X86_64::Alu`.
    private alias Alu = Asm::X86_64::Alu
    # Shift opcode alias for `Asm::X86_64::Shift`.
    private alias Shift = Asm::X86_64::Shift
    # SSE prefix alias for `Asm::X86_64::Prefix`.
    private alias Prefix = Asm::X86_64::Prefix

    # Fixed register holding the `Abi::Context*` (`r15`).
    CONTEXT = Asm::X86_64::R15
    # Fixed register holding the current `Abi::Instance*` (`r14`).
    INSTANCE = Asm::X86_64::R14
    # Fixed register holding the value frame pointer (`r13`).
    FRAME = Asm::X86_64::R13
    # Fixed register holding the base pointer of memory 0 (`r12`).
    MEMORY = Asm::X86_64::R12

    # Scratch and dividend/return register `rax`.
    private RAX = Asm::X86_64::RAX
    # Shift-count and scratch register `rcx`.
    private RCX = Asm::X86_64::RCX
    # High-dividend/remainder and scratch register `rdx`.
    private RDX = Asm::X86_64::RDX
    # Native stack pointer `rsp`.
    private RSP = Asm::X86_64::RSP
    # Native frame pointer `rbp`.
    private RBP = Asm::X86_64::RBP
    # General-purpose register `rsi`.
    private RSI = Asm::X86_64::RSI
    # General-purpose register `rdi`.
    private RDI = Asm::X86_64::RDI
    # First intra-operation integer scratch register (`r10`).
    private T0 = Asm::X86_64::R10
    # Second intra-operation integer scratch register (`r11`).
    private T1 = Asm::X86_64::R11
    # First intra-operation XMM scratch register (`xmm14`).
    private V0 = 14_u32
    # Second intra-operation XMM scratch register (`xmm15`).
    private V1 = 15_u32
    # Allocatable integer registers; those needed by specific instructions come first.
    INTS = [RDX, RCX, Asm::X86_64::RBX, RSI, RDI, Asm::X86_64::R8, Asm::X86_64::R9]
    # Allocatable XMM registers (`xmm0`..`xmm9`).
    private FLOATS = (0_u32..9_u32).to_a

    @masm = Asm::X86_64.new
    # Where the quantum is, if the function has loops and a register to spare.
    # Counting in memory takes longer than a short loop otherwise would.
    @quantum : UInt32?
    # The offset after an instruction whose result decides the zero flag, its
    # register, and whether it had 64 bits.
    @zero_flag = {-1, 0_u32, false}
    # Registers that an instruction with 32-bit operands wrote since the last label,
    # so that their high halves are zero whatever the processor guesses.
    @narrow = Set(Int32).new

    # Underlying x86-64 macro-assembler.
    private getter masm

    # Returns the allocatable integer registers (`INTS`).
    private def int_registers : Array(UInt32)
      INTS
    end

    # Returns the allocatable XMM registers (`FLOATS`).
    private def float_registers : Array(UInt32)
      FLOATS
    end

    # Returns `true` because x86-64 two-address instructions overwrite their first operand.
    private def tied? : Bool
      true
    end

    # Bitmask marking `rcx` as reserved for an instruction.
    private RCX_BIT = 1_u32 << 1
    # Bitmask marking both `rcx` and `rdx` as reserved for an instruction.
    private RCX_RDX_BIT = 1_u32 << 1 | 1_u32 << 2

    # Returns the bitmask of allocatable integer registers clobbered internally by *inst*.
    private def taken_registers(inst : IR::Inst) : UInt32
      case inst.op
      when .numeric?
        return 0_u32 if Numeric.comparison?(inst.code) || inst.b == IR::NONE
        case inst.code
        when 0x6D..0x70, 0x7F..0x82 then 1_u32 << 2
        when 0x74..0x78, 0x86..0x8A then inst.b >= 0 ? RCX_BIT : 0_u32
        else                             0_u32
        end
      when .multiply_high?
        1_u32 << 2
      when .label?, .catch?, .jump?, .branch_compare?, .branch_table?, .return?, .trap?, .trap_unless?, .guard?, .move?,
           .const?, .const_vector?, .spill?, .reload?, .select?, .shuffle?, .load?, .load_lane?, .store_lane?, .memory_size?,
           .fence?, .pause?, .publish?, .global_get?, .global_set?, .table_get?, .table_set?, .table_size?,
           .call?, .call_indirect?, .call_ref?, .helper?, .function_ref?, .field_get?, .field_set?, .array_get?, .array_set?,
           .array_size?, .tag_ref?, .charge?
        0_u32
      when .store?
        late_value?(inst) ? 0_u32 : RCX_BIT
      when .vector?
        int = {inst.dst, inst.a, inst.b, inst.c}.any? { |register| register >= 0 && @registers[register].reg_class.int? }
        int ? RCX_RDX_BIT : 0_u32
      when .type_test?
        RCX_BIT
      else
        RCX_RDX_BIT
      end
    end

    # Relaxes `EarlyResult` for integer `IR::Op::Select`, which `select_int` handles directly.
    private def constraint(inst : IR::Inst) : Allocation::Constraint
      return Allocation::Constraint::None if inst.op.select? && @registers[inst.dst].reg_class.int?
      super
    end

    # Returns integer scratch register *n* (`rax`, `rcx`, `rdx`, or `T1`).
    private def int_scratch(n : Int32) : UInt32
      case n
      when 0 then RAX
      when 1 then RCX
      when 2 then RDX
      else        T1
      end
    end

    # Returns XMM scratch register *n* (`xmm10`..`xmm13`).
    private def float_scratch(n : Int32) : UInt32
      10_u32 + n
    end

    # :section: Operands in slots

    # Where the value of *register* is.
    private def operand(register : Int32) : Asm::X86_64::Operand
      location = @locations[register]
      location >= 0 ? location.to_u32 : slot(slot_of(register))
    end

    # The value of *register* in its machine register, or in *scratch*.
    private def fetch(register : Int32, scratch : UInt32) : UInt32
      location = @locations[register]
      return location.to_u32 if location >= 0
      masm.load(true, scratch, slot(slot_of(register)))
      scratch
    end

    # Clears tracked clean slots, bounds checks, narrow registers, and cached zero-flag state.
    private def forget : Nil
      super
      @narrow.clear
      @zero_flag = {-1, 0_u32, false}
    end

    # Reloads live registers after a call and clears `@narrow`.
    private def restore_live : Nil
      super
      @narrow.clear
    end

    # Defines virtual *register* and removes it from `@narrow`.
    private def define(register : Int32, n : Int32 = 0, & : UInt32 ->) : Nil
      super(register, n) { |dst| yield dst }
      @narrow.delete(register)
    end

    # Notes that *inst* wrote its result with a 32-bit instruction.
    private def note_narrow(inst : IR::Inst) : Nil
      @narrow << inst.dst if @locations[inst.dst] >= 0
    end

    # Translates *inst* using x86-64 memory-operand fast paths where available.
    private def translate(inst : IR::Inst) : Nil
      case inst.op
      when .label?
        # Short loops can take twice as long if they cross such a border.
        masm.align(32) if loop_labels.includes?(inst.aux)
        super
      when .charge?
        super
        # Registers may come from slots now.
        @narrow.clear
      when .numeric?
        return super if Numeric.comparison?(inst.code) || inst.b == IR::NONE
        translate_binary(inst)
        note_narrow(inst) if 0x6A <= inst.code <= 0x78
      when .select?
        return super unless @registers[inst.dst].reg_class.int?
        test = compare(inst.code, inst.c, inst.aux, inst.imm)
        test = invert(test) if inst.flag
        a, b = operand(inst.a), operand(inst.b)
        define(inst.dst) { |dst| select_int(test, dst, a, b) }
      when .guard?
        test = compare(inst.code, inst.c, inst.aux, inst.imm)
        test = invert(test) if inst.flag
        value = use(inst.a, 0)
        define(inst.dst) { |dst| keep_if(test, dst, value) }
      when .load?
        address = use(inst.a, 0)
        define(inst.dst) { |dst| load_memory(inst, address, dst) }
        note_narrow(inst) if {AST::Opcode::I32Load.value, AST::Opcode::I32Load8U.value, AST::Opcode::I32Load16U.value}.includes?(inst.code)
      when .store?
        address = use(inst.a, 0)
        return store_memory(inst, address, use(inst.b, 1)) unless late_value?(inst)
        vector = inst.code >= Vector::ACCESS
        storage = vector ? Storage::B128 : ACCESSES[inst.code - AST::Opcode::I32Load.value][0]
        mem = memory_address(inst, address, storage.size)
        # The address is in T0 now.
        store(storage, @registers[inst.b].reg_class, use(inst.b, 0), mem)
      when .global_set?
        value = @registers[inst.a].reg_class.int? ? fetch(inst.a, T1) : use(inst.a, 0)
        global(inst) { |cell, storage| store_field(storage, @registers[inst.a].reg_class, value, cell, 0) }
      when .table_get?
        index = use(inst.a, 0)
        define(inst.dst) { |dst| table_get(inst, index, dst) }
      when .table_set?
        table_address(inst.aux, use(inst.a, 0), TrapCode::TableOutOfBounds)
        masm.store(true, Mem.new(T1), use(inst.b, 0))
      when .field_get?
        object = use(inst.a, 0)
        check_null(inst, object)
        define(inst.dst) do |dst|
          load_field(Storage.new(inst.code), inst.flag, @registers[inst.dst].reg_class, dst, object, inst.imm.to_i32)
        end
      when .field_set?
        object = use(inst.a, 0)
        check_null(inst, object)
        reg_class = @registers[inst.b].reg_class
        value = reg_class.int? ? fetch(inst.b, T1) : use(inst.b, 0)
        store_field(Storage.new(inst.code), reg_class, value, object, inst.imm.to_i32)
      when .array_get?
        array, index = use(inst.a, 0), fetch(inst.b, T1)
        define(inst.dst) { |dst| array_get(inst, array, index, dst) }
      when .array_set?
        storage = Storage.new(inst.code)
        mem = element_address(use(inst.a, 0), fetch(inst.b, T1), storage)
        store(storage, @registers[inst.c].reg_class, use(inst.c, 0), mem)
      when .array_size?
        array = use(inst.a, 0)
        emit_jump_if(compare(EQZ64, array, nil, 0_u64), trap_label(TrapCode::NullArrayReference))
        define(inst.dst) { |dst| masm.load(false, dst, Mem.new(array, offsetof(Abi::ArrayObject, @size))) }
      else
        super
      end
    end

    # Labels that later instructions go back to, if they are worth aligning.
    private getter loop_labels : Set(Int32) do
      labels = Set(Int32).new
      return labels unless @optimize && @function.has_loop?
      placed = BitSet.new(@function.label_count)
      @function.insts.each do |inst|
        case inst.op
        when .label?                  then placed.add(inst.aux)
        when .jump?, .branch_compare? then labels << inst.aux if placed.includes?(inst.aux)
        when .branch_table?
          @function.tables[inst.aux].each { |label| labels << label if placed.includes?(label) }
        end
      end
      labels
    end

    # Whether the address of a store no longer depends on the register of its first
    # operand once it is checked, which leaves that to the value.
    private def late_value?(inst : IR::Inst) : Bool
      storage = inst.code >= Vector::ACCESS ? Storage::B128 : ACCESSES[inst.code - AST::Opcode::I32Load.value][0]
      inst.imm <= UInt32::MAX && reserved?(inst.aux, inst.imm + storage.size)
    end

    # Translates a binary integer `IR::Op::Numeric`, keeping the right operand in memory when possible.
    private def translate_binary(inst : IR::Inst) : Nil
      return super_numeric(inst) unless @registers[inst.dst].reg_class.int?
      op = (inst.code >= 0x7C ? inst.code - 0x7C : inst.code - 0x6A)
      b = inst.b >= 0 ? operand(inst.b) : nil
      if b.is_a?(Mem)
        scratch = case op
                  when 3..6   then T1
                  when 10..14 then RCX
                  end
        b = fetch(inst.b, scratch) if scratch
      end
      # The first operand can be loaded right where the result will be.
      into = @locations[inst.dst]
      into = RAX.to_i32 if into < 0 || into == b || (3..6).includes?(op)
      a = fetch(inst.a, into.to_u32)
      define(inst.dst) { |dst| int_binary(inst.code >= 0x7C, op, dst, a, b, inst.imm) }
    end

    # Translates a non-integer binary `IR::Op::Numeric` via the generic `#numeric` path.
    private def super_numeric(inst : IR::Inst) : Nil
      a, b = use(inst.a, 0), inst.b >= 0 ? use(inst.b, 1) : nil
      define(inst.dst) { |dst| numeric(inst.code, dst, a, b, inst.imm) }
    end

    # Compares virtual registers, with at most one of them in a scratch register.
    private def compare(code : UInt32, a : Int32, b : Int32, imm : UInt64, n : Int32 = 0) : Test
      return super if @registers[a].reg_class.fp?
      left = operand(a)
      right = b >= 0 ? operand(b) : nil
      left = use(a, 0) if left.is_a?(Mem) && right.is_a?(Mem)
      compare_ints(AST::Opcode.new(code.to_u16), left, right, imm)
    end

    # :section: Moves

    # Returns a `Mem` operand addressing *offset* within `CONTEXT`.
    private def context(offset : Int32) : Mem
      Mem.new(CONTEXT, offset)
    end

    # Returns a `Mem` operand addressing value-frame *slot*, raising if it exceeds 32-bit displacement.
    private def slot(slot : Int32) : Mem
      offset = slot.to_i64 * 8
      raise CompilationError.new("Frame is too large") if offset > Int32::MAX
      Mem.new(FRAME, offset.to_i32)
    end

    # Returns whether 64-bit *value* fits in a sign-extended 32-bit immediate.
    private def fits?(value : UInt64) : Bool
      Int32::MIN <= value.to_i64! <= Int32::MAX
    end

    # Loads value-frame *slot* into *register*.
    private def load_slot(reg_class : IR::RegClass, register : UInt32, slot : Int32) : Nil
      load(Storage::B64, false, reg_class, register, slot(slot))
    end

    # Stores *register* into value-frame *slot*.
    private def store_slot(reg_class : IR::RegClass, register : UInt32, slot : Int32) : Nil
      store(Storage::B64, reg_class, register, slot(slot))
    end

    # Stores 64-bit immediate *value* into value-frame *slot*.
    private def store_slot_constant(slot : Int32, value : UInt64) : Nil
      if fits?(value)
        masm.store_imm(true, slot(slot), value.to_i32!)
      else
        masm.mov_imm(T0, value)
        masm.store(true, slot(slot), T0)
      end
    end

    # Copies *src* to *dst* within *reg_class*.
    private def move(reg_class : IR::RegClass, dst : UInt32, src : UInt32) : Nil
      return if dst == src
      reg_class.int? ? masm.mov(true, dst, src) : masm.movaps(dst, src)
    end

    # Materializes 64-bit integer *value* into *dst*.
    private def load_constant(dst : UInt32, value : UInt64) : Nil
      masm.mov_imm(dst, value)
    end

    # Materializes a scalar float or 128-bit vector constant (*low*, *high*) into *dst*.
    private def load_float_constant(reg_class : IR::RegClass, dst : UInt32, low : UInt64, high : UInt64) : Nil
      return p66(0xEF, dst, dst) if low == 0 && high == 0
      if reg_class.vector?
        masm.sse_label(Prefix::None, 0x28, dst, constant_label(low, high)) # movaps
      else
        masm.sse_label(Prefix::F3, 0x7E, dst, constant_label(low, 0_u64)) # movq
      end
    end

    # Emits *value* as two 32-bit little-endian dwords in the constant pool.
    private def emit_number(value : UInt64) : Nil
      masm.dword(value)
      masm.dword(value >> 32)
    end

    # Computes the high 64 bits of `a * value` into *dst* using `imul`/`mul`.
    private def multiply_high(dst : UInt32, a : UInt32, value : UInt64, signed : Bool) : Nil
      masm.mov(true, RAX, a)
      masm.mov_imm(T0, value)
      signed ? masm.imul_wide(T0) : masm.mul_wide(T0)
      masm.mov(true, dst, RDX)
    end

    # Loads the 64-bit word at *offset* from `INSTANCE` into *dst*.
    private def load_instance(dst : UInt32, offset : Int32) : Nil
      masm.load(true, dst, Mem.new(INSTANCE, offset))
    end

    # Computes `INSTANCE + offset` into *dst* via `lea`.
    private def address_instance(dst : UInt32, offset : Int32) : Nil
      masm.lea(true, dst, Mem.new(INSTANCE, offset))
    end

    # Loads the pending exception pointer from `CONTEXT` into *dst*.
    private def load_exception(dst : UInt32) : Nil
      masm.load(true, dst, context(offsetof(Abi::Context, @exception)))
    end

    # Loads a value from memory. Vectors are always 128 bits, floating point
    # numbers may be 32 or 64.
    private def load(storage : Storage, signed : Bool, reg_class : IR::RegClass, dst : UInt32, mem : Mem) : Nil
      case reg_class
      in .vector? then masm.sse(Prefix::None, 0x10, dst, mem) # movups
      in .float?  then storage.b32? ? p66(0x6E, dst, mem) : masm.sse(Prefix::F3, 0x7E, dst, mem)
      in .int?
        case storage
        when .i8?, .i16?
          bits = 8 << storage.shift
          signed ? masm.movsx(false, bits, dst, mem) : masm.movzx(bits, dst, mem)
        else
          masm.load(storage.b64?, dst, mem)
        end
      end
    end

    # Stores *src* to *mem* according to *storage* and *reg_class*.
    private def store(storage : Storage, reg_class : IR::RegClass, src : UInt32, mem : Mem) : Nil
      case reg_class
      in .vector? then masm.sse(Prefix::None, 0x11, src, mem) # movups
      in .float?  then storage.b32? ? p66(0x7E, src, mem) : p66(0xD6, src, mem)
      in .int?
        case storage
        when .i8?  then masm.store8(mem, src)
        when .i16? then masm.store16(mem, src)
        else            masm.store(storage.b64?, mem, src)
        end
      end
    end

    # Loads a field of *storage* width at `base + offset` into *dst*.
    private def load_field(storage : Storage, signed : Bool, reg_class : IR::RegClass, dst : UInt32, base : UInt32, offset : Int32) : Nil
      load(storage, signed, reg_class, dst, Mem.new(base, offset))
    end

    # Stores *src* into a field of *storage* width at `base + offset`.
    private def store_field(storage : Storage, reg_class : IR::RegClass, src : UInt32, base : UInt32, offset : Int32) : Nil
      store(storage, reg_class, src, Mem.new(base, offset))
    end

    # An SSE instruction with prefix 66.
    private def p66(opcode : Int, dst : UInt32, src : Asm::X86_64::Operand, wide : Bool = false) : Nil
      masm.sse(Prefix::P66, opcode, dst, src, wide)
    end

    # Sets up the registers for the memory of the current instance. Changes
    # rax.
    def self.enter_memory(masm : Asm::X86_64) : Nil
      masm.load(true, RAX, Mem.new(INSTANCE, offsetof(Abi::Instance, @memory0)))
      masm.load(true, MEMORY, Mem.new(RAX))
      masm.load(true, RAX, Mem.new(RAX, offsetof(Abi::Memory, @size)))
      masm.store(true, Mem.new(CONTEXT, offsetof(Abi::Context, @memory_size)), RAX)
    end

    # :section: Speculation

    # Clears *register* if *failed* holds. Belongs after the branch for that,
    # which leaves the flags alone. *zero* is a register to put zero in.
    private def guard(register : UInt32, failed : Cond, zero : UInt32) : Nil
      return unless GUARDED
      masm.mov_imm_keep_flags(zero, 0_u64)
      masm.cmov(failed, true, register, zero)
    end

    # Copies *a* to *dst* and zeroes *dst* if *test* does not hold.
    private def keep_if(test : Test, dst : UInt32, a : UInt32) : Nil
      move(IR::RegClass::Int, dst, a)
      guard(dst, Cond.new(test.cond.to_u8).invert, T0)
    end

    # Goes where *target* says.
    private def jump_indirect(target : Asm::X86_64::Operand) : Nil
      masm.jmp_indirect(target)
      masm.int3 if GUARDED
    end

    # :section: Control flow

    # Emits the x86-64 function prologue, stack check, and baseline countdown.
    private def emit_entry : Nil
      @quantum = find_quantum
      masm.push(RBP)
      masm.mov(true, RBP, RSP)
      unless @function.handlers.empty?
        # An exception handler finds its frame and instance here.
        masm.push(INSTANCE)
        masm.push(FRAME)
      end
      masm.lea(true, T0, slot(@frame_size))
      masm.alu(Alu::Cmp, true, T0, context(offsetof(Abi::Context, @stack_limit)))
      defer do |slow, resume|
        masm.jcc(Cond::A, slow)
        @deferred << -> do
          masm.bind(slow)
          masm.mov(true, T1, T0)
          call_stub(Stub::GrowStack)
          record_site(0_u32)
          masm.jmp(resume)
          nil
        end
      end
      return load_quantum if @optimize
      defer do |slow, resume|
        count_down(@function.insts.size, slow)
        index = @function.index
        @deferred << -> do
          masm.bind(slow)
          masm.mov_imm(T1, index.to_u64)
          call_stub(Stub::Optimize)
          masm.jmp(resume)
          nil
        end
      end
    end

    # Returns the register (`T1`) used to pass an argument to runtime stubs.
    private def stub_argument : UInt32
      T1
    end

    # Decrements the function's optimization countdown by `#share(size)` and jumps to *slow* if <= 0.
    private def count_down(size : Int32, slow : Asm::Label) : Nil
      countdown = @layout.function(@function.index) + offsetof(Abi::Function, @countdown)
      masm.alu_imm(Alu::Sub, false, Mem.new(INSTANCE, countdown), share(size))
      masm.jcc(Cond::LE, slow)
    end

    # Finds a register that no value and no instruction uses.
    private def find_quantum : UInt32?
      return unless @optimize && @function.has_loop?
      used = 0_u32
      @locations.each_with_index { |location, i| used |= 1_u32 << location if location >= 0 && @registers[i].reg_class.int? }
      @function.insts.each { |inst| used |= taken_registers(inst) }
      INTS.find { |register| used.bit(register) == 0 }
    end

    # Stores `@quantum` back to `Abi::Context#quantum` if a register was assigned to it.
    private def store_quantum : Nil
      @quantum.try { |register| masm.store(true, context(offsetof(Abi::Context, @quantum)), register) }
    end

    # Reloads `@quantum` from `Abi::Context#quantum` if a register was assigned to it.
    private def load_quantum : Nil
      @quantum.try { |register| masm.load(true, register, context(offsetof(Abi::Context, @quantum))) }
    end

    # Returns the 1-based index of `@quantum` in `INTS` for `Stub::Fault`, or 0.
    private def saved_quantum : UInt32
      (@quantum.try { |register| INTS.index!(register) + 1 } || 0).to_u32
    end

    # Flushes `@quantum` and tears down the native stack frame before returning or tail-calling.
    private def emit_leave : Nil
      store_quantum
      masm.mov(true, RSP, RBP) unless @function.handlers.empty?
      masm.pop(RBP)
    end

    # Emits the function epilogue, `ret`, and `int3` speculation barrier when guarded.
    private def emit_return : Nil
      emit_leave
      masm.ret
      masm.int3 if GUARDED
    end

    # Restores `FRAME`, `INSTANCE`, memory registers, and `@quantum` at an exception landing pad.
    private def emit_landing : Nil
      # The stack pointer was reset to the frame record.
      masm.lea(true, RSP, Mem.new(RBP, -16))
      masm.load(true, FRAME, Mem.new(RBP, -16))
      masm.load(true, INSTANCE, Mem.new(RBP, -8))
      X86_64.enter_memory(masm)
      load_quantum
    end

    # Emits an unconditional jump to *label*.
    private def emit_jump(label : Asm::Label) : Nil
      masm.jmp(label)
    end

    # The processor reports unordered numbers as equal, with the parity flag.
    # `Test#unordered` is positive if that must not count as success, and
    # negative if it must.
    private def emit_jump_if(test : Test, label : Asm::Label) : Nil
      if test.unordered > 0
        over = masm.label
        masm.jcc(Cond::P, over)
        masm.jcc(Cond.new(test.cond.to_u8), label)
        masm.bind(over)
      else
        masm.jcc(Cond::P, label) if test.unordered < 0
        masm.jcc(Cond.new(test.cond.to_u8), label)
      end
    end

    # Emits a conditional jump `jcc` to *label* on *cond*.
    private def jump_if(cond : Cond, label : Asm::Label) : Nil
      masm.jcc(cond, label)
    end

    # Emits a RIP-relative 32-bit jump table for `IR::Op::BranchTable`.
    private def emit_jump_table(index : UInt32, targets : Array(Asm::Label)) : Nil
      return masm.jmp(targets[0]) if targets.size == 1
      table = masm.label
      masm.mov_imm(T1, (targets.size - 1).to_u64)
      masm.alu(Alu::Cmp, false, index, T1)
      masm.cmov(Cond::B, false, T1, index)
      masm.lea_label(T0, table)
      masm.movsx(true, 32, T1, Mem.new(T0, 0, T1, 2))
      masm.alu(Alu::Add, true, T0, T1)
      jump_indirect(T0)
      masm.bind(table)
      targets.each { |target| masm.table_entry(target, table) }
    end

    @raise : Asm::Label?
    @raise_pending : Asm::Label?

    # Emits a trap stub loading *code* and *position* and jumping to the shared raise tail.
    private def emit_trap(code : UInt32, position : UInt32) : Nil
      masm.mov_imm(T0, code.to_u64)
      masm.mov_imm(T1, position.to_u64)
      if code == TrapCode::Pending.value
        masm.jmp(@raise_pending ||= masm.label)
      else
        masm.jmp(@raise ||= masm.label)
      end
    end

    # Emits the shared tail that flushes `@quantum` (when needed) and jumps to `Stub::Raise`.
    private def emit_traps_end : Nil
      return unless @raise || @raise_pending
      @raise.try do |label|
        masm.bind(label)
        store_quantum
      end
      # What a helper left in the context is newer than the register.
      label = @raise_pending || masm.label
      masm.bind(label)
      masm.lea_label(RAX, label)
      masm.load(true, RCX, context(offsetof(Abi::Context, @table)))
      jump_indirect(Mem.new(RCX, Stub::Raise.table_index * 8))
    end

    # Calls through the table. Changes rax.
    private def call_table(index : Int32) : Nil
      masm.load(true, RAX, context(offsetof(Abi::Context, @table)))
      masm.call_indirect(Mem.new(RAX, index * 8))
    end

    # Stubs take an argument in T1.
    private def call_stub(stub : Stub) : Nil
      call_table(stub.table_index)
    end

    # Subtracts *cost* from `@quantum` (or `Abi::Context#quantum`) and jumps to *slow* if negative.
    private def charge(cost : UInt64, slow : Asm::Label) : Nil
      raise CompilationError.new("Function is too large to meter") if cost > Int32::MAX
      masm.alu_imm(Alu::Sub, true, @quantum || context(offsetof(Abi::Context, @quantum)), cost.to_i32)
      masm.jcc(Cond::S, slow)
    end

    # :section: Calls

    # Advances `FRAME` by *base* slots before a non-tail call.
    private def enter_frame(base : Int32) : Nil
      masm.alu_imm(Alu::Add, true, FRAME, slot(base).disp) if base > 0
    end

    # Restores `FRAME` by subtracting *base* slots after a non-tail call.
    private def leave_frame(base : Int32) : Nil
      masm.alu_imm(Alu::Sub, true, FRAME, slot(base).disp) if base > 0
    end

    # Emits a direct (or *tail*) call to function *index* with arguments at frame slot *base*.
    private def call(index : Int32, base : Int32, tail : Bool) : Nil
      own = index >= @layout.import_count
      code = Mem.new(INSTANCE, @layout.function(index) + offsetof(Abi::Function, @code)) if own
      load_instance(T0, @layout.import(index)) unless own
      return tail_call(code) if tail
      enter_frame(base)
      code ? masm.call_indirect(code) : call_stub(Stub::CallOther)
      record_site
      leave_frame(base)
    end

    # Replaces the frame by one of the function with *code*, or of the function
    # in T0.
    private def tail_call(code : Mem?) : Nil
      emit_leave
      return jump_indirect(code) if code
      masm.load(true, RAX, context(offsetof(Abi::Context, @table)))
      jump_indirect(Mem.new(RAX, Stub::TailCallOther.table_index * 8))
    end

    # Calls the function in T0, which may belong to another instance.
    private def call_function(base : Int32, tail : Bool) : Nil
      return tail_call(nil) if tail
      enter_frame(base)
      masm.alu(Alu::Cmp, true, INSTANCE, Mem.new(T0, offsetof(Abi::Function, @instance)))
      position = @inst.position
      defer do |slow, resume|
        masm.jcc(Cond::NE, slow)
        # Code of another module would misinterpret this instance.
        guard(T0, Cond::NE, T1)
        masm.call_indirect(Mem.new(T0, offsetof(Abi::Function, @code)))
        record_site
        @deferred << -> do
          masm.bind(slow)
          call_stub(Stub::CallOther)
          record_site(position)
          masm.jmp(resume)
          nil
        end
      end
      leave_frame(base)
    end

    # Emits a null-checked call (or tail call) through function reference *function*.
    private def call_ref(inst : IR::Inst, function : UInt32) : Nil
      masm.test(true, function, function)
      jump_if(Cond::E, trap_label(TrapCode::NullFunctionReference))
      masm.mov(true, T0, function)
      call_function(inst.imm.to_i32, inst.flag)
    end

    # Emits a table lookup, null check, type check, and call for `IR::Op::CallIndirect`.
    private def call_indirect(inst : IR::Inst, index : UInt32) : Nil
      table_address(inst.aux, index, TrapCode::UndefinedElement)
      masm.load(true, RDX, Mem.new(T1))
      masm.test(true, RDX, RDX)
      jump_if(Cond::E, trap_label(TrapCode::UninitializedElement))
      depth, final = @mod.types[inst.code].depth, @mod.types.section[inst.code].final?
      return call_checked(inst.imm.to_i32, inst.code.to_i32, depth, final) unless inst.flag
      compare_function_type(inst.code.to_i32, depth, final)
      jump_if(Cond::NE, trap_label(TrapCode::IndirectCallTypeMismatch))
      masm.mov(true, T0, RDX)
      guard(T0, Cond::NE, T1)
      tail_call(nil)
    end

    # Sets the flags to equal if the function in `rdx` is of a subtype of type
    # *index*.
    private def compare_function_type(index : Int32, depth : Int32, final : Bool) : Nil
      done = masm.label
      masm.load(true, T0, Mem.new(RDX))
      compare_type(T0, index, depth, final, done)
      masm.bind(done)
    end

    # Calls the function in `rdx` if it is of a subtype of type *index*. Looks at
    # its type and its instance before branching, so that one branch and one guard
    # do for both.
    private def call_checked(base : Int32, index : Int32, depth : Int32, final : Bool) : Nil
      if !final && depth >= MIN_ANCESTORS
        compare_function_type(index, depth, final)
        jump_if(Cond::NE, trap_label(TrapCode::IndirectCallTypeMismatch))
        masm.mov(true, T0, RDX)
        guard(T0, Cond::NE, T1)
        return call_function(base, false)
      end
      masm.load(true, T1, Mem.new(RDX))
      masm.load(true, T1, Mem.new(T1, sizeof(Abi::TypeInfo) + depth * 8)) unless final
      masm.alu(Alu::Xor, true, T1, Mem.new(INSTANCE, @layout.types + index * 8))
      masm.mov(true, T0, INSTANCE)
      masm.alu(Alu::Xor, true, T0, Mem.new(RDX, offsetof(Abi::Function, @instance)))
      masm.alu(Alu::Or, true, T1, T0)
      position = @inst.position
      defer do |slow, resume|
        masm.jcc(Cond::NE, slow)
        masm.mov(true, T0, RDX)
        guard(T0, Cond::NE, T1)
        enter_frame(base)
        masm.call_indirect(Mem.new(T0, offsetof(Abi::Function, @code)))
        record_site
        mismatch = trap_label(TrapCode::IndirectCallTypeMismatch)
        @deferred << -> do
          masm.bind(slow)
          compare_function_type(index, depth, final)
          masm.jcc(Cond::NE, mismatch)
          masm.mov(true, T0, RDX)
          guard(T0, Cond::NE, T1)
          enter_frame(base)
          call_stub(Stub::CallOther)
          record_site(position)
          masm.jmp(resume)
          nil
        end
      end
      leave_frame(base)
    end

    # Sets the flags to equal if the runtime type in *type* is a subtype of type
    # *index*. May go to *done* early. Changes *type* and T1.
    private def compare_type(type : UInt32, index : Int32, depth : Int32, final : Bool, done : Asm::Label) : Nil
      return masm.alu(Alu::Cmp, true, type, Mem.new(INSTANCE, @layout.types + index * 8)) if final
      if depth >= MIN_ANCESTORS
        masm.alu_imm(Alu::Cmp, false, Mem.new(type, offsetof(Abi::TypeInfo, @depth)), depth)
        # Not equal, because a lower depth differs.
        masm.jcc(Cond::B, done)
        guard(type, Cond::B, T1)
      end
      load_instance(T1, @layout.types + index * 8)
      masm.alu(Alu::Cmp, true, T1, Mem.new(type, sizeof(Abi::TypeInfo) + depth * 8))
    end

    # Calls runtime *helper* with `CONTEXT`, `INSTANCE`, slot pointer *base*, and *imm*.
    private def call_helper(helper : Helper, base : Int32, imm : UInt64) : Nil
      masm.mov(true, RDI, CONTEXT)
      masm.mov(true, RSI, INSTANCE)
      masm.lea(true, RDX, slot(base))
      masm.mov_imm(RCX, imm)
      call_table(helper.value)
      masm.test(false, RAX, RAX)
      jump_if(Cond::NE, trap_label(TrapCode::Pending))
      # Most helpers let other fibers run now and then, and these can grow memory.
      X86_64.enter_memory(masm)
    end

    # :section: Comparisons

    # Emits an integer or floating-point comparison for opcode *code* and returns the `Test`.
    private def compare(code : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Test
      opcode = AST::Opcode.new(code.to_u16)
      if opcode.value >= AST::Opcode::F32Eq.value
        return compare_floats(opcode.value >= AST::Opcode::F64Eq.value, (code - AST::Opcode::F32Eq.value) % 6, a, b.not_nil!)
      end
      compare_ints(opcode, a, b, imm)
    end

    # Emits an integer comparison for *opcode* on register/memory operands *a* and *b* (or *imm*).
    private def compare_ints(opcode : AST::Opcode, a : Asm::X86_64::Operand, b : Asm::X86_64::Operand?, imm : UInt64) : Test
      wide = opcode.value >= AST::Opcode::I64Eqz.value
      if opcode.i32_eqz? || opcode.i64_eqz?
        return Test.new(Cond::E.value.to_u32) if a.is_a?(UInt32) && zero_flag?(a, wide)
        a.is_a?(Mem) ? masm.alu_imm(Alu::Cmp, wide, a, 0) : masm.test(wide, a, a)
        return Test.new(Cond::E.value.to_u32)
      end
      if b.nil? && wide && !fits?(imm)
        masm.mov_imm(T0, imm)
        b = T0
      end
      case b
      in Nil
        imm == 0 && a.is_a?(UInt32) ? masm.test(wide, a, a) : masm.alu_imm(Alu::Cmp, wide, a, imm.to_i32!)
      in UInt32
        # Both forms have the operands in this order.
        a.is_a?(Mem) ? masm.alu(Alu::Cmp, wide, a, b) : masm.alu(Alu::Cmp, wide, a, b)
      in Mem
        masm.alu(Alu::Cmp, wide, a.as(UInt32), b)
      end
      first = wide ? AST::Opcode::I64Eq : AST::Opcode::I32Eq
      Test.new(CONDITIONS[opcode.value - first.value].value.to_u32)
    end

    # Notes that the last instruction left *register* in the zero flag.
    private def note_zero_flag(register : UInt32, wide : Bool) : Nil
      @zero_flag = {masm.offset, register, wide}
    end

    # Whether the zero flag tells if *register* is zero.
    private def zero_flag?(register : UInt32, wide : Bool) : Bool
      offset, written, all = @zero_flag
      offset == masm.offset && written == register && (wide || !all)
    end

    # x86-64 condition codes for integer comparisons in Wasm opcode order.
    private CONDITIONS = [Cond::E, Cond::NE, Cond::L, Cond::B, Cond::G, Cond::A, Cond::LE, Cond::BE, Cond::GE, Cond::AE]

    # *op* counts from `eq` in the order of the opcodes.
    private def compare_floats(double : Bool, op : UInt32, a : UInt32, b : UInt32) : Test
      # "Above" fails for unordered numbers and "below" does not.
      a, b = b, a if op == 2 || op == 4
      compare_floats(double, a, b)
      case op
      when 0    then Test.new(Cond::E.value.to_u32, 1)
      when 1    then Test.new(Cond::NE.value.to_u32, -1)
      when 2, 3 then Test.new(Cond::A.value.to_u32)
      else           Test.new(Cond::AE.value.to_u32)
      end
    end

    # Emits `ucomiss` or `ucomisd` comparing *a* and *b*.
    private def compare_floats(double : Bool, a : UInt32, b : UInt32) : Nil
      masm.sse(double ? Prefix::P66 : Prefix::None, 0x2E, a, b) # ucomis
    end

    # Returns *test* with its condition code and unordered parity flag negated.
    private def invert(test : Test) : Test
      Test.new(Cond.new(test.cond.to_u8).invert.value.to_u32, -test.unordered)
    end

    # Materializes boolean *test* (0 or 1) into *dst*, handling unordered float parity.
    private def set_if(test : Test, dst : UInt32) : Nil
      set_if(Cond.new(test.cond.to_u8), dst)
      return if test.unordered == 0
      # The flags are intact.
      masm.setcc(test.unordered > 0 ? Cond::NP : Cond::P, T0)
      masm.movzx(8, T0, T0)
      masm.alu(test.unordered > 0 ? Alu::And : Alu::Or, false, dst, T0)
    end

    # Materializes condition *cond* (0 or 1) into *dst* via `setcc` and `movzx`.
    private def set_if(cond : Cond, dst : UInt32) : Nil
      masm.setcc(cond, dst)
      masm.movzx(8, dst, dst)
    end

    # Selects *a* when *test* holds or *b* otherwise into *dst* without branching.
    private def select_if(reg_class : IR::RegClass, test : Test, dst : UInt32, a : UInt32, b : UInt32) : Nil
      return select_int(test, dst, a, b) if reg_class.int?
      # There are no conditional moves for these. A branch would take a time that
      # depends on the condition, which a program may rely on not to happen.
      masm.mov_imm_keep_flags(T1, 0_u64)
      masm.mov_imm_keep_flags(RAX, UInt64::MAX)
      select_int(test, T0, RAX, T1)
      p66(0x6E, V0, T0, wide: true)          # movq
      p66(0x6C, V0, V0) if reg_class.vector? # punpcklqdq
      masm.movaps(dst, a)
      p66(0xDB, dst, V0) # pand
      p66(0xDF, V0, b)   # pandn
      p66(0xEB, dst, V0) # por
    end

    # dst = the test holds ? a : b. *dst* may be the register of either.
    private def select_int(test : Test, dst : UInt32, a : Asm::X86_64::Operand, b : Asm::X86_64::Operand) : Nil
      cond = Cond.new(test.cond.to_u8)
      if test.unordered > 0 || (test.unordered == 0 && dst == a)
        # Starts with a, and has b if one of the conditions says so.
        target = dst == b ? T1 : dst
        move_int(target, a)
        masm.cmov(cond.invert, true, target, b)
        masm.cmov(Cond::P, true, target, b) if test.unordered > 0
      else
        target = dst == a ? T1 : dst
        move_int(target, b)
        masm.cmov(cond, true, target, a)
        masm.cmov(Cond::P, true, target, a) if test.unordered < 0
      end
      move_int(dst, target)
    end

    # Moves without changing the flags.
    private def move_int(dst : UInt32, src : Asm::X86_64::Operand) : Nil
      case src
      in UInt32 then masm.mov(true, dst, src) unless dst == src
      in Mem    then masm.load(true, dst, src)
      end
    end

    # :section: Integers

    # Emits a non-comparison numeric instruction *code* into *dst*.
    private def numeric(code : UInt32, dst : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Nil
      return truncate(code - Numeric::SATURATING, dst, a, saturate: true) if code >= Numeric::SATURATING
      case code
      when 0x67..0x69 then count_bits(false, code - 0x67, dst, a)
      when 0x79..0x7B then count_bits(true, code - 0x79, dst, a)
      when 0x6A..0x78 then int_binary(false, code - 0x6A, dst, a, b, imm)
      when 0x7C..0x8A then int_binary(true, code - 0x7C, dst, a, b, imm)
      when 0x8B..0x98 then float(false, code - 0x8B, dst, a, b)
      when 0x99..0xA6 then float(true, code - 0x99, dst, a, b)
      else                 convert(AST::Opcode.new(code.to_u16), dst, a)
      end
    end

    # Emits `clz` (*op* == 0), `ctz` (*op* == 1), or `popcnt` (*op* == 2) on *a* into *dst*.
    private def count_bits(wide : Bool, op : UInt32, dst : UInt32, a : UInt32) : Nil
      width = wide ? 64_u64 : 32_u64
      case op
      when 0
        # The result is undefined for zero, which sets the flags to equal.
        masm.bsr(wide, T0, a)
        masm.mov_imm_keep_flags(T1, width * 2 - 1)
        masm.cmov(Cond::E, true, T0, T1)
        masm.alu_imm(Alu::Xor, false, T0, width.to_i32 - 1)
        masm.mov(true, dst, T0)
      when 1
        masm.bsf(wide, T0, a)
        masm.mov_imm_keep_flags(T1, width)
        masm.cmov(Cond::E, true, T0, T1)
        masm.mov(true, dst, T0)
      else
        masm.sse(Prefix::F3, 0xB8, dst, a, wide) # popcnt
      end
    end

    # *op* counts from `add` in the order of the opcodes.
    private def int_binary(wide : Bool, op : UInt32, dst : UInt32, a : UInt32, b : Asm::X86_64::Operand?, imm : UInt64) : Nil
      start = masm.offset
      emit_int_binary(wide, op, dst, a, b, imm)
      return unless masm.offset > start
      sets_flags = case op
                   when 0       then b ? dst == a || dst == b || b.is_a?(Mem) : dst == a
                   when 1       then b ? dst != b : dst == a
                   when 7, 8, 9 then true
                   else              false
                   end
      note_zero_flag(dst, wide) if sets_flags
    end

    # Emits the x86-64 instructions for binary integer operation *op*.
    private def emit_int_binary(wide : Bool, op : UInt32, dst : UInt32, a : UInt32, b : Asm::X86_64::Operand?, imm : UInt64) : Nil
      return if b.nil? && int_constant(wide, op, dst, a, imm)
      constant = b.nil?
      unless b
        masm.mov_imm(T0, imm)
        b = T0
      end
      case op
      when 0
        if dst == a || dst == b || b.is_a?(Mem)
          commute(dst, a, b) { |other| masm.alu(Alu::Add, wide, dst, other) }
        else
          masm.lea(wide, dst, Mem.new(a, 0, b))
        end
      when 1
        target = dst == b ? T1 : dst
        move(IR::RegClass::Int, target, a)
        masm.alu(Alu::Sub, wide, target, b)
        move(IR::RegClass::Int, dst, target)
      when 2    then commute(dst, a, b) { |other| masm.imul(wide, dst, other) }
      when 3..6 then divide(wide, op, dst, a, b.as(UInt32), constant ? imm : nil)
      when 7    then commute(dst, a, b) { |other| masm.alu(Alu::And, wide, dst, other) }
      when 8    then commute(dst, a, b) { |other| masm.alu(Alu::Or, wide, dst, other) }
      when 9    then commute(dst, a, b) { |other| masm.alu(Alu::Xor, wide, dst, other) }
      else
        move(IR::RegClass::Int, RCX, b.as(UInt32))
        move(IR::RegClass::Int, dst, a)
        masm.shift_cl(SHIFTS[op - 10], wide, dst)
      end
    end

    # Shift and rotate operations in Wasm opcode order (`shl`, `shr_s`, `shr_u`, `rotl`, `rotr`).
    private SHIFTS = [Shift::Shl, Shift::Sar, Shift::Shr, Shift::Rol, Shift::Ror]

    # Puts one operand in *dst* and yields the other.
    private def commute(dst : UInt32, a : UInt32, b : Asm::X86_64::Operand, &) : Nil
      if dst == b
        yield a
      else
        move(IR::RegClass::Int, dst, a)
        yield b
      end
    end

    # Emits an operation with a constant operand if there is a short form.
    private def int_constant(wide : Bool, op : UInt32, dst : UInt32, a : UInt32, imm : UInt64) : Bool
      # A 32-bit operation does not care about the upper half.
      value = wide ? imm.to_i64! : imm.to_i32!.to_i64
      short = Int32::MIN <= value <= Int32::MAX
      bits = imm.trailing_zeros_count.to_i32
      case op
      when 0, 1
        value = 0_i64 &- value if op == 1
        return false unless Int32::MIN <= value <= Int32::MAX
        if dst == a
          masm.alu_imm(Alu::Add, wide, dst, value.to_i32)
        else
          masm.lea(wide, dst, Mem.new(a, value.to_i32))
        end
      when 2
        if imm.popcount == 1
          move(IR::RegClass::Int, dst, a)
          masm.shift_imm(Shift::Shl, wide, dst, bits)
        else
          return false unless short
          masm.imul_imm(wide, dst, a, value.to_i32)
        end
      when 4, 6
        return false unless imm.popcount == 1
        if op == 4
          move(IR::RegClass::Int, dst, a)
          masm.shift_imm(Shift::Shr, wide, dst, bits)
        elsif bits == 0
          masm.mov_imm(dst, 0_u64)
        else
          return int_constant(wide, 7_u32, dst, a, imm - 1)
        end
      when 7, 8, 9
        return false unless short
        move(IR::RegClass::Int, dst, a)
        masm.alu_imm({Alu::And, Alu::Or, Alu::Xor}[op - 7], wide, dst, value.to_i32)
      when 10..14
        move(IR::RegClass::Int, dst, a)
        masm.shift_imm(SHIFTS[op - 10], wide, dst, (imm & (wide ? 63 : 31)).to_i32)
      else return false
      end
      true
    end

    # *op* is 3 to 6 for signed and unsigned division, then remainder. *known*
    # is the value of *b* if it is a constant.
    private def divide(wide : Bool, op : UInt32, dst : UInt32, a : UInt32, b : UInt32, known : UInt64?) : Nil
      unless known && known != 0
        masm.test(wide, b, b)
        jump_if(Cond::E, trap_label(TrapCode::IntegerDivideByZero))
      end
      move(IR::RegClass::Int, RAX, a)
      signed = op.odd?
      if signed
        done = masm.label
        unless known && known != (wide ? UInt64::MAX : UInt32::MAX.to_u64)
          # The processor fails to divide the lowest number by -1.
          other = masm.label
          masm.mov_imm(RDX, 0_u64)
          masm.alu_imm(Alu::Cmp, wide, b, -1)
          masm.jcc(Cond::NE, other)
          if op == 3
            masm.neg(wide, RAX)
            jump_if(Cond::O, trap_label(TrapCode::IntegerOverflow))
          end
          masm.jmp(done)
          masm.bind(other)
        end
        masm.cdq(wide)
        masm.idiv(wide, b)
        masm.bind(done)
      else
        masm.mov_imm(RDX, 0_u64)
        masm.div(wide, b)
      end
      move(IR::RegClass::Int, dst, op <= 4 ? RAX : RDX)
    end

    # :section: Floating point numbers

    # Returns the SSE prefix for scalar double-precision (`F2`) or single-precision (`F3`).
    private def scalar(double : Bool) : Prefix
      double ? Prefix::F2 : Prefix::F3
    end

    # Sets every bit of a register, or only the highest of each lane.
    private def ones(dst : UInt32) : Nil
      p66(0x76, dst, dst) # pcmpeqd
    end

    # Shifts lanes by a constant. *size* is log2 of the lane size.
    private def shift_lanes(op : Shift, size : Int32, dst : UInt32, count : Int32) : Nil
      # The register field selects the operation, the operand is `dst`.
      field = case op
              when .shl? then 6_u32
              when .shr? then 2_u32
              else            4_u32
              end
      masm.sse_imm(Prefix::P66, 0x70 + size, field, dst, count)
    end

    # Loads a mask with only the sign bit set in each `f32` or `f64` lane of *dst*.
    private def sign_mask(double : Bool, dst : UInt32) : Nil
      ones(dst)
      shift_lanes(Shift::Shl, double ? 3 : 2, dst, double ? 63 : 31)
    end

    # *op* counts from `abs` in the order of the opcodes.
    private def float(double : Bool, op : UInt32, dst : UInt32, a : UInt32, b : UInt32?) : Nil
      case op
      when 0
        sign_mask(double, V0)
        p66(0xDF, V0, a) # pandn
        masm.movaps(dst, V0)
      when 1
        sign_mask(double, V0)
        move(IR::RegClass::Float, dst, a)
        p66(0xEF, dst, V0) # pxor
      when 2..5
        # Rounding mode, and no exception for inexact results.
        masm.sse3a(double ? 0x0B : 0x0A, dst, a, {2, 1, 3, 0}[op - 2] | 8)
      when 6 then masm.sse(scalar(double), 0x51, dst, a)
      else
        b = b.not_nil!
        case op
        when 7, 9
          opcode = op == 7 ? 0x58 : 0x59
          if dst == b
            masm.sse(scalar(double), opcode, dst, a)
          else
            move(IR::RegClass::Float, dst, a)
            masm.sse(scalar(double), opcode, dst, b)
          end
        when 8, 10
          masm.movaps(V0, b)
          move(IR::RegClass::Float, dst, a)
          masm.sse(scalar(double), op == 8 ? 0x5C : 0x5E, dst, V0)
        when 11, 12 then minimum(double, op == 12, dst, a, b)
        else
          sign_mask(double, V0)
          masm.movaps(V1, V0)
          p66(0xDB, V1, b)  # pand
          p66(0xDF, V0, a)  # pandn
          p66(0xEB, V0, V1) # por
          masm.movaps(dst, V0)
        end
      end
    end

    # The processor's instruction neither orders zeros nor passes on all NaNs.
    private def minimum(double : Bool, max : Bool, dst : UInt32, a : UInt32, b : UInt32) : Nil
      different, unordered, done = masm.label, masm.label, masm.label
      masm.movaps(V0, a)
      compare_floats(double, a, b)
      masm.jcc(Cond::P, unordered)
      masm.jcc(Cond::NE, different)
      p66(max ? 0xDB : 0xEB, V0, b)
      masm.jmp(done)
      masm.bind(different)
      masm.sse(scalar(double), max ? 0x5F : 0x5D, V0, b)
      masm.jmp(done)
      masm.bind(unordered)
      masm.sse(scalar(double), 0x58, V0, b)
      masm.bind(done)
      masm.movaps(dst, V0)
    end

    # Emits scalar integer/float conversion, sign-extension, reinterpret, or trapping truncation.
    private def convert(opcode : AST::Opcode, dst : UInt32, a : UInt32) : Nil
      case opcode
      when .i32_wrap_i64?, .i64_extend_i32_u? then masm.mov(false, dst, a)
      when .i64_extend_i32_s?                 then masm.movsx(true, 32, dst, a)
      when .i32_extend8_s?                    then masm.movsx(false, 8, dst, a)
      when .i32_extend16_s?                   then masm.movsx(false, 16, dst, a)
      when .i64_extend8_s?                    then masm.movsx(true, 8, dst, a)
      when .i64_extend16_s?                   then masm.movsx(true, 16, dst, a)
      when .i64_extend32_s?                   then masm.movsx(true, 32, dst, a)
      when .f32_convert_i32_s?                then from_int(false, false, dst, a)
      when .f32_convert_i32_u?                then from_int(true, false, dst, a)
      when .f32_convert_i64_s?                then from_int(true, false, dst, a)
      when .f32_convert_i64_u?                then from_unsigned(false, dst, a)
      when .f64_convert_i32_s?                then from_int(false, true, dst, a)
      when .f64_convert_i32_u?                then from_int(true, true, dst, a)
      when .f64_convert_i64_s?                then from_int(true, true, dst, a)
      when .f64_convert_i64_u?                then from_unsigned(true, dst, a)
      when .f32_demote_f64?                   then masm.sse(Prefix::F2, 0x5A, dst, a)
      when .f64_promote_f32?                  then masm.sse(Prefix::F3, 0x5A, dst, a)
      when .i32_reinterpret_f32?              then p66(0x7E, a, dst)
      when .i64_reinterpret_f64?              then p66(0x7E, a, dst, wide: true)
      when .f32_reinterpret_i32?              then p66(0x6E, dst, a)
      when .f64_reinterpret_i64?              then p66(0x6E, dst, a, wide: true)
      when .i32_trunc_f32_s?                  then truncate(0_u32, dst, a, saturate: false)
      when .i32_trunc_f32_u?                  then truncate(1_u32, dst, a, saturate: false)
      when .i32_trunc_f64_s?                  then truncate(2_u32, dst, a, saturate: false)
      when .i32_trunc_f64_u?                  then truncate(3_u32, dst, a, saturate: false)
      when .i64_trunc_f32_s?                  then truncate(4_u32, dst, a, saturate: false)
      when .i64_trunc_f32_u?                  then truncate(5_u32, dst, a, saturate: false)
      when .i64_trunc_f64_s?                  then truncate(6_u32, dst, a, saturate: false)
      when .i64_trunc_f64_u?                  then truncate(7_u32, dst, a, saturate: false)
      else                                         raise "BUG: unexpected numeric instruction #{opcode}"
      end
    end

    # Converts signed integer *a* to floating point in *dst* (`cvtsi2ss`/`cvtsi2sd`).
    private def from_int(wide : Bool, double : Bool, dst : UInt32, a : UInt32) : Nil
      # The conversion only writes part of the register.
      p66(0xEF, dst, dst)
      masm.sse(scalar(double), 0x2A, dst, a, wide)
    end

    # Converts unsigned 64-bit integer *a* to floating point in *dst*.
    private def from_unsigned(double : Bool, dst : UInt32, a : UInt32) : Nil
      large, done = masm.label, masm.label
      masm.test(true, a, a)
      masm.jcc(Cond::S, large)
      from_int(true, double, dst, a)
      masm.jmp(done)
      masm.bind(large)
      # Converts half the number, keeping the lost bit for correct rounding.
      masm.mov(true, T0, a)
      masm.shift_imm(Shift::Shr, true, T0, 1)
      masm.mov(true, T1, a)
      masm.alu_imm(Alu::And, false, T1, 1)
      masm.alu(Alu::Or, true, T0, T1)
      from_int(true, double, dst, T0)
      masm.sse(scalar(double), 0x58, dst, dst)
      masm.bind(done)
    end

    # *op* is the value of an `AST::FcOpcode`: bit 0 unsigned, bit 1 from f64,
    # bit 2 to i64.
    private def truncate(op : UInt32, dst : UInt32, a : UInt32, saturate : Bool) : Nil
      unsigned, double, wide = op.bit(0) == 1, op.bit(1) == 1, op.bit(2) == 1
      invalid = saturate ? masm.label : trap_label(TrapCode::InvalidConversionToInteger)
      overflow = saturate ? masm.label : trap_label(TrapCode::IntegerOverflow)
      # The processor returns the lowest number if the result does not fit.
      # That may still be right, but it is rare enough to check later.
      to_int(wide || unsigned, double, dst, a)
      defer do |slow, resume|
        if !unsigned
          masm.alu_imm(Alu::Cmp, wide, dst, 1)
          masm.jcc(Cond::O, slow)
        elsif wide
          masm.test(true, dst, dst)
          masm.jcc(Cond::S, slow)
        else
          masm.mov(true, T0, dst)
          masm.shift_imm(Shift::Shr, true, T0, 32)
          masm.jcc(Cond::NE, slow)
        end
        @deferred << -> do
          masm.bind(slow)
          low, inclusive, high = TruncationLimits.for(op)
          underflow = saturate ? masm.label : overflow
          compare_floats(double, a, a)
          masm.jcc(Cond::P, invalid)
          load_limit(double, low)
          compare_floats(double, a, V0)
          masm.jcc(inclusive ? Cond::B : Cond::BE, underflow)
          load_limit(double, high)
          compare_floats(double, a, V0)
          masm.jcc(Cond::AE, overflow)
          if unsigned && wide
            to_int(true, double, dst, a)
            masm.test(true, dst, dst)
            masm.jcc(Cond::NS, resume)
            load_limit(double, 2.0 ** 63)
            masm.movaps(V1, a)
            masm.sse(scalar(double), 0x5C, V1, V0)
            to_int(true, double, dst, V1)
            masm.btc_imm(true, dst, 63)
          end
          masm.jmp(resume)
          if saturate
            {invalid => 0_u64, underflow => lowest(unsigned, wide), overflow => highest(unsigned, wide)}.each do |label, value|
              masm.bind(label)
              masm.mov_imm(dst, value)
              masm.jmp(resume)
            end
          end
          nil
        end
      end
    end

    # Returns the minimum saturating integer result for *unsigned* and *wide*.
    private def lowest(unsigned : Bool, wide : Bool) : UInt64
      return 0_u64 if unsigned
      wide ? 1_u64 << 63 : 1_u64 << 31
    end

    # Returns the maximum saturating integer result for *unsigned* and *wide*.
    private def highest(unsigned : Bool, wide : Bool) : UInt64
      (wide ? UInt64::MAX : UInt32::MAX.to_u64) >> (unsigned ? 0 : 1)
    end

    # Emits `cvttss2si` or `cvttsd2si` truncating *a* into integer register *dst*.
    private def to_int(wide : Bool, double : Bool, dst : UInt32, a : UInt32) : Nil
      masm.sse(scalar(double), 0x2C, dst, a, wide)
    end

    # Loads floating-point bound *value* into scratch register `V0`.
    private def load_limit(double : Bool, value : Float64) : Nil
      masm.mov_imm(T0, double ? value.unsafe_as(UInt64) : value.to_f32.unsafe_as(UInt32).to_u64)
      p66(0x6E, V0, T0, wide: true)
    end

    # :section: Memories, tables and objects

    # Checks that *size* bytes at *address* plus the offset are in bounds, and
    # returns where they are. That may involve T0 and T1.
    private def memory_address(inst : IR::Inst, address : UInt32, size : Int32) : Mem
      base = inst.aux == 0 ? MEMORY : T1
      ending = inst.imm &+ size
      if inst.imm <= UInt32::MAX && checked?(inst.a, inst.aux, ending)
        if inst.aux != 0
          load_instance(T1, @layout.memories + inst.aux * 8)
          masm.load(true, T1, Mem.new(T1))
        end
        return reserved_address(inst.a, base, address, inst.imm) if reserved?(inst.aux, ending)
        return present_address(base, address, inst.imm)
      end
      if faults?(inst, ending)
        record_access(inst, ending)
        target = reserved_address(inst.a, base, address, inst.imm)
        masm.movzx(8, T1, Mem.new(target.base, target.disp + size - 1, target.index)) if torn?(inst, size, 8)
        return target
      end

      out_of_bounds = trap_label(TrapCode::MemoryOutOfBounds)
      if inst.imm > UInt64::MAX - size
        masm.jmp(out_of_bounds)
        return Mem.new(MEMORY)
      end
      if ending <= Int32::MAX && !inst.flag
        masm.lea(true, T0, Mem.new(address, ending.to_i32))
      else
        masm.mov_imm(T0, ending)
        masm.alu(Alu::Add, true, T0, address)
        if inst.flag
          # The highest number is always out of bounds.
          masm.alu(Alu::Sbb, true, T1, T1)
          masm.alu(Alu::Or, true, T0, T1)
        end
      end
      load_instance(T1, @layout.memories + inst.aux * 8) if inst.aux != 0
      size_at = inst.aux == 0 ? context(offsetof(Abi::Context, @memory_size)) : Mem.new(T1, offsetof(Abi::Memory, @size))
      # In this order, one flag tells the result.
      masm.alu(Alu::Cmp, true, size_at, T0)
      inst.aux == 0 && shared?(0) ? check_grown(size_at, out_of_bounds) : jump_if(Cond::B, out_of_bounds)
      masm.load(true, T1, Mem.new(T1)) if inst.aux != 0
      if reserved?(inst.aux, ending)
        @checked[inst.a] = Checked.new(inst.aux, ending)
        reserved_address(inst.a, base, address, inst.imm)
      elsif !GUARDED
        remember_check(inst, ending) if inst.imm <= UInt32::MAX
        inst.imm <= Int32::MAX ? Mem.new(base, inst.imm.to_i32, address) : Mem.new(base, -size, T0)
      elsif inst.imm <= UInt32::MAX && always_present?(inst.aux, ending)
        # An address of zero is harmless.
        if shared_check?(inst, ending)
          guard(address, Cond::B, T0)
          remember_check(inst, ending)
          present_address(base, address, inst.imm)
        else
          masm.mov_imm_keep_flags(T0, 0_u64)
          masm.cmov(Cond::AE, true, T0, address)
          present_address(base, T0, inst.imm)
        end
      else
        # The offset alone may be out of bounds, so clear all of it.
        masm.lea(true, T0, Mem.new(base, -size, T0))
        guard(T0, Cond::B, T1)
        Mem.new(T0)
      end
    end

    # Where something in the reserved space of a memory is. The high half of a
    # 32-bit *index* is zero, but it is cleared here all the same: a processor may
    # guess that a slot still has the 64-bit value from before.
    # Not if the instruction that computed it has just done that.
    private def reserved_address(register : Int32, base : UInt32, index : UInt32, offset : UInt64) : Mem
      return Mem.new(base, offset.to_i32, index) if @narrow.includes?(register)
      masm.mov(false, T0, index)
      Mem.new(base, offset.to_i32, T0)
    end

    # Where something in bounds is. *base* may be T1 and *index* T0.
    private def present_address(base : UInt32, index : UInt32, offset : UInt64) : Mem
      return Mem.new(base, offset.to_i32, index) if offset <= Int32::MAX
      masm.lea(true, T0, Mem.new(base, 0, index))
      masm.mov_imm(T1, offset)
      Mem.new(T0, 0, T1)
    end

    # Goes to *out_of_bounds* if T0 is above the current size of the first memory,
    # after it was compared with the last known one at *known*.
    private def check_grown(known : Mem, out_of_bounds : Asm::Label) : Nil
      defer do |slow, resume|
        jump_if(Cond::B, slow)
        @deferred << -> do
          masm.bind(slow)
          load_instance(T1, @layout.memories)
          masm.load(true, T1, Mem.new(T1, offsetof(Abi::Memory, @size)))
          masm.store(true, known, T1)
          masm.alu(Alu::Cmp, true, T1, T0)
          jump_if(Cond::B, out_of_bounds)
          masm.jmp(resume)
          nil
        end
      end
    end

    # Storage, class and signedness of the loads, from `i32.load` on, followed
    # by the stores.
    private ACCESSES = begin
      int, float = IR::RegClass::Int, IR::RegClass::Float
      [
        {Storage::B32, int, false}, {Storage::B64, int, false}, {Storage::B32, float, false}, {Storage::B64, float, false},
        {Storage::I8, int, true}, {Storage::I8, int, false}, {Storage::I16, int, true}, {Storage::I16, int, false},
        {Storage::I8, int, true}, {Storage::I8, int, false}, {Storage::I16, int, true}, {Storage::I16, int, false},
        {Storage::B32, int, true}, {Storage::B32, int, false},
        {Storage::B32, int, false}, {Storage::B64, int, false}, {Storage::B32, float, false}, {Storage::B64, float, false},
        {Storage::I8, int, false}, {Storage::I16, int, false},
        {Storage::I8, int, false}, {Storage::I16, int, false}, {Storage::B32, int, false},
      ]
    end

    # Emits a linear memory load (scalar or vector) for *inst* into *dst*.
    private def load_memory(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      return load_vector(inst, address, dst) if inst.code >= Vector::ACCESS
      storage, reg_class, signed = ACCESSES[inst.code - AST::Opcode::I32Load.value]
      mem = memory_address(inst, address, storage.size)
      if signed
        wide = inst.code >= AST::Opcode::I64Load8S.value
        masm.movsx(wide, storage.size * 8, dst, mem)
      else
        load(storage, false, reg_class, dst, mem)
      end
    end

    # Emits a linear memory store (scalar or vector) of *value* for *inst*.
    private def store_memory(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      if inst.code >= Vector::ACCESS
        return store(Storage::B128, IR::RegClass::Vector, value, memory_address(inst, address, 16))
      end
      storage, reg_class, _ = ACCESSES[inst.code - AST::Opcode::I32Load.value]
      store(storage, reg_class, value, memory_address(inst, address, storage.size))
    end

    # Emits a SIMD vector load (full, zero-extended, splat, or widening) into *dst*.
    private def load_vector(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      opcode = AST::SimdOpcode.new(inst.code - Vector::ACCESS)
      float = IR::RegClass::Float
      case opcode
      when .v128_load?        then load(Storage::B128, false, IR::RegClass::Vector, dst, memory_address(inst, address, 16))
      when .v128_load32_zero? then load(Storage::B32, false, float, dst, memory_address(inst, address, 4))
      when .v128_load64_zero? then load(Storage::B64, false, float, dst, memory_address(inst, address, 8))
      when .v128_load8_splat?, .v128_load16_splat?
        storage = opcode.v128_load8_splat? ? Storage::I8 : Storage::I16
        load(storage, false, IR::RegClass::Int, T0, memory_address(inst, address, storage.size))
        splat(storage.shift, dst, T0)
      when .v128_load32_splat?
        load(Storage::B32, false, float, dst, memory_address(inst, address, 4))
        masm.sse_imm(Prefix::P66, 0x70, dst, dst, 0) # pshufd
      when .v128_load64_splat?
        load(Storage::B64, false, float, dst, memory_address(inst, address, 8))
        p66(0x6C, dst, dst) # punpcklqdq
      else
        # Widening loads, in pairs of signed and unsigned.
        kind = opcode.value - AST::SimdOpcode::V128Load8x8S.value
        masm.sse38(extension((kind >> 1).to_i32, kind.even?), dst, memory_address(inst, address, 8))
      end
    end

    # Loads a single lane from memory into *vector* and writes the result to *dst*.
    private def load_lane(inst : IR::Inst, address : UInt32, vector : UInt32, dst : UInt32) : Nil
      size = (inst.code - AST::SimdOpcode::V128Load8Lane.value).to_i32
      mem = memory_address(inst, address, 1 << size)
      masm.movaps(dst, vector)
      insert(size, dst, inst.imm2.to_i32, mem)
    end

    # Stores a single lane of *vector* to linear memory.
    private def store_lane(inst : IR::Inst, address : UInt32, vector : UInt32) : Nil
      size = (inst.code - AST::SimdOpcode::V128Store8Lane.value).to_i32
      mem = memory_address(inst, address, 1 << size)
      # pextrb, pextrw, pextrd and pextrq
      masm.sse3a({0x14, 0x15, 0x16, 0x16}[size], vector, mem, inst.imm2, wide: size == 3)
    end

    # Loads the current page count of *memory* into *dst*.
    private def memory_size(memory : Int32, dst : UInt32) : Nil
      if memory == 0 && !shared?(0)
        masm.load(true, dst, context(offsetof(Abi::Context, @memory_size)))
      else
        load_instance(dst, @layout.memories + memory * 8)
        masm.load(true, dst, Mem.new(dst, offsetof(Abi::Memory, @size)))
      end
      masm.shift_imm(Shift::Shr, true, dst, 16)
    end

    # Leaves the address of an element in T1 after checking the index.
    # Loads are in order anyway, and the base never changes if other threads can
    # grow the table.
    private def table_address(table : Int32, index : UInt32, trap : TrapCode) : Nil
      load_instance(T1, @layout.tables + table * 8)
      masm.alu(Alu::Cmp, true, index, Mem.new(T1, offsetof(Abi::Table, @size)))
      jump_if(Cond::AE, trap_label(trap))
      masm.load(true, T1, Mem.new(T1))
      masm.lea(true, T1, Mem.new(T1, 0, index, 3))
      guard(T1, Cond::AE, T0)
    end

    # Loads the size of shared *table* into *dst* (x86-64 loads have acquire ordering).
    private def load_shared_table_size(dst : UInt32, table : UInt32) : Nil
      masm.load(true, dst, Mem.new(table, offsetof(Abi::Table, @size)))
    end

    # Loads element *index* of table `inst.aux` into *dst*.
    private def table_get(inst : IR::Inst, index : UInt32, dst : UInt32) : Nil
      table_address(inst.aux, index, TrapCode::TableOutOfBounds)
      masm.load(true, dst, Mem.new(T1))
    end

    # Stores *value* at *index* in table `inst.aux`.
    private def table_set(inst : IR::Inst, index : UInt32, value : UInt32) : Nil
      table_address(inst.aux, index, TrapCode::TableOutOfBounds)
      masm.store(true, Mem.new(T1), value)
    end

    # Checks the index and returns where the element is.
    private def element_address(array : UInt32, index : UInt32, storage : Storage) : Mem
      masm.test(true, array, array)
      jump_if(Cond::E, trap_label(TrapCode::NullArrayReference))
      if storage.b128?
        masm.mov(true, T0, index)
        masm.shift_imm(Shift::Shl, true, T0, 4)
      end
      masm.alu(Alu::Cmp, false, index, Mem.new(array, offsetof(Abi::ArrayObject, @size)))
      jump_if(Cond::AE, trap_label(TrapCode::ArrayOutOfBounds))
      element = storage.b128? ? Mem.new(array, 0, T0) : Mem.new(array, 0, index, storage.shift)
      masm.lea(true, T0, element)
      guard(T0, Cond::AE, T1)
      Mem.new(T0, sizeof(Abi::ArrayObject))
    end

    # Loads element *index* of *array* into *dst*.
    private def array_get(inst : IR::Inst, array : UInt32, index : UInt32, dst : UInt32) : Nil
      storage = Storage.new(inst.code)
      load(storage, inst.flag, @registers[inst.dst].reg_class, dst, element_address(array, index, storage))
    end

    # Stores *value* into element *index* of *array*.
    private def array_set(inst : IR::Inst, array : UInt32, index : UInt32, value : UInt32) : Nil
      storage = Storage.new(inst.code)
      store(storage, @registers[inst.c].reg_class, value, element_address(array, index, storage))
    end

    # Tests whether *value* matches the reference type in *inst*, storing 0 or 1 in *dst*.
    private def type_test(inst : IR::Inst, value : UInt32, dst : UInt32) : Nil
      kind = IR::TestKind.new(inst.code)
      return masm.mov_imm(dst, 1_u64) if kind.all? && inst.flag
      no, done = masm.label, masm.label
      masm.test(true, value, value)
      if kind.all? || kind.none?
        # Only null matters. It passes with `flag`.
        inst.flag || kind.all? ? set_if(kind.all? ? Cond::NE : Cond::E, dst) : masm.mov_imm(dst, 0_u64)
        return
      end
      if inst.flag
        # Computed, so that it is right even if the branch was guessed wrong.
        masm.setcc(Cond::E, dst)
        masm.movzx(8, dst, dst)
      else
        masm.mov_imm_keep_flags(dst, 0_u64)
      end
      masm.jcc(Cond::E, done)
      masm.mov(false, T0, value)
      masm.alu_imm(Alu::And, false, T0, 3)
      case kind
      when .i31?
        masm.alu_imm(Alu::And, false, T0, 1)
        masm.mov(false, dst, T0)
      when .eq?
        # Everything but a host value.
        masm.alu_imm(Alu::Cmp, false, T0, 2)
        set_if(Cond::NE, dst)
      else
        masm.jcc(Cond::NE, no)
        masm.mov(true, T0, value)
        guard(T0, Cond::NE, T1)
        masm.load(true, T0, Mem.new(T0))
        compared = masm.label
        if kind.struct? || kind.array?
          expected = kind.struct? ? ObjectKind::Struct : ObjectKind::Array
          masm.alu_imm(Alu::Cmp, false, Mem.new(T0, offsetof(Abi::TypeInfo, @kind)), expected.value.to_i32)
        else
          compare_type(T0, inst.aux, inst.imm.to_i32, kind.final?, compared)
        end
        masm.bind(compared)
        set_if(Cond::E, dst)
        masm.jmp(done)
        masm.bind(no)
        masm.mov_imm(dst, 0_u64)
      end
      masm.bind(done)
    end
  end
end
