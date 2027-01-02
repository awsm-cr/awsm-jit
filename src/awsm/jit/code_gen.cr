require "awsm-asm"
require "./abi"
require "./allocation"
require "./faults"
require "./lowering"
require "./division"

module Awsm::JIT
  # Processor architectures with a code generator.
  enum Architecture : UInt8
    AArch64
    X86_64

    # The architecture this program runs on.
    def self.host : Architecture
      {% if flag?(:aarch64) %}
        AArch64
      {% elsif flag?(:x86_64) %}
        X86_64
      {% else %}
        {% raise "awsm-jit supports aarch64 and x86_64" %}
      {% end %}
    end
  end

  # Machine code of a function, independent of its address and instance.
  struct CompiledFunction
    # A place execution can be interrupted: the address after a call, and the
    # position of the Wasm instruction that made it.
    record Site, offset : UInt32, position : UInt32

    # Exceptions thrown at positions from `from` up to but excluding `to`
    # continue at `offset`.
    record Handler, from : UInt32, to : UInt32, offset : UInt32

    # Index of the function in the module's function index space, or `UInt32::MAX`
    # for standalone constant expressions.
    getter index : UInt32
    # Encoded native machine code bytes.
    getter code : Bytes
    # Call-site offsets and Wasm instruction positions, sorted by offset.
    getter sites : Array(Site)
    # Exception handler ranges and landing-pad offsets, innermost first.
    getter handlers : Array(Handler)
    # Accesses that the processor checks, by the offset where they begin. What
    # faults belongs to the last one before it.
    getter accesses : Array(Site)
    # Which of the registers that `Stub::Fault` saves has the quantum, counted from
    # one, or zero if none does.
    getter quantum : UInt32
    # Where optimized code can take over from baseline code in the middle of a loop:
    # the address, and the number of the loop's `IR::Op::Charge` among the
    # instructions. Sorted by that number.
    getter loops : Array(Site)

    # Creates a `CompiledFunction` holding assembled *code* and its metadata tables.
    def initialize(@index, @code, @sites, @handlers, @accesses = [] of Site, @quantum = 0_u32, @loops = [] of Site)
    end
  end

  # Translates `IR` to machine code.
  #
  # This class decides where values live and what surrounds calls; subclasses
  # only know how to encode operations on machine registers. By convention no
  # machine register survives a call, except those with a fixed role.
  #
  # ```
  # ir = Awsm::JIT::Lowering.lower(info, 0_u32, metered: false)
  # compiled = Awsm::JIT::CodeGen.generate(Awsm::JIT::Architecture.host, info, ir, optimize: true)
  # ```
  abstract class CodeGen
    # The first *size* bytes from an address exist in *memory*.
    private record Checked, memory : Int32, size : UInt64

    # What optimizing even the smallest function takes, in instructions.
    private FIXED_COST = 40

    # Outcome of a comparison, for the instructions that depend on it.
    record Test, cond : UInt32, unordered : Int32 = 0

    # Generates code for *function*. With *optimize*, values are kept in
    # registers; otherwise the code counts its calls and the iterations of its loops, and
    # asks to be optimized.
    def self.generate(architecture : Architecture, mod : ModuleInfo, function : IR::Function, optimize : Bool) : CompiledFunction
      case architecture
      in .a_arch64?
        begin
          AArch64.new(mod, function, optimize).generate
        rescue Asm::EncodingError
          AArch64.new(mod, function, optimize, far: true).generate
        end
      in .x86_64? then X86_64.new(mod, function, optimize).generate
      end
    rescue error : Asm::EncodingError
      raise CompilationError.new("Function is too large to compile: #{error.message}")
    end

    # Work that every function takes, however small it is.
    private WORK = 40

    # Size of a collection that is worth keeping.
    private MAX_REUSED = 64

    @layout : InstanceLayout
    @registers : Array(IR::Register)
    @allocation : Allocation
    @locations : Array(Int32)
    @frame_size : Int32
    @inst : IR::Inst
    @labels : Array(Asm::Label)

    # Initializes the code generator for *function* in *mod*, running register
    # allocation when *optimize* is true.
    def initialize(@mod : ModuleInfo, @function : IR::Function, @optimize : Bool)
      @layout = @mod.layout
      @work = Work.current?
      @work.try(&.spend(WORK))
      @registers = @function.registers
      @allocation = if @optimize
                      Allocation.allocate(@function, int_registers, float_registers, tied?) { |inst| {constraint(inst), taken_registers(inst)} }
                    else
                      Allocation.slots_only(@function)
                    end
      @locations = @allocation.assigned
      @frame_size = @function.frame_size
      @index = 0
      @inst = @function.insts[0]
      # Registers whose slot holds the same value.
      @clean = Set(Int32).new
      # What is known to be in bounds, by the register with the address.
      @checked = {} of Int32 => Checked
      @sites = [] of CompiledFunction::Site
      @accesses = [] of CompiledFunction::Site
      @loops = [] of CompiledFunction::Site
      @deferred = [] of ->
      @traps = {} of {UInt32, UInt32} => Asm::Label
      @constants = {} of {UInt64, UInt64} => Asm::Label
      @labels = Array(Asm::Label).new(@function.label_count) { masm.label }
    end

    # :section: What an architecture provides

    # Machine integer registers that values can be assigned to.
    private abstract def int_registers : Array(UInt32)
    # Machine floating-point/vector registers that values can be assigned to.
    private abstract def float_registers : Array(UInt32)

    # Machine registers that code for *inst* uses for itself although values may be
    # assigned to them, as a set of bits.
    private def taken_registers(inst : IR::Inst) : UInt32
      0_u32
    end

    # Whether most instructions overwrite their first operand.
    private def tied? : Bool
      false
    end

    # Integer scratch register *n* for operands that live in slots (at least three).
    private abstract def int_scratch(n : Int32) : UInt32
    # Floating-point/vector scratch register *n* for operands that live in slots (at least three).
    private abstract def float_scratch(n : Int32) : UInt32

    # Loads frame *slot* into machine *register* according to *reg_class*.
    private abstract def load_slot(reg_class : IR::RegClass, register : UInt32, slot : Int32) : Nil
    # Stores machine *register* into frame *slot* according to *reg_class*.
    private abstract def store_slot(reg_class : IR::RegClass, register : UInt32, slot : Int32) : Nil
    # Stores 64-bit immediate *value* directly into frame *slot*.
    private abstract def store_slot_constant(slot : Int32, value : UInt64) : Nil
    # Copies machine register *src* to *dst* within *reg_class*.
    private abstract def move(reg_class : IR::RegClass, dst : UInt32, src : UInt32) : Nil
    # Materializes 64-bit integer immediate *value* into *dst*.
    private abstract def load_constant(dst : UInt32, value : UInt64) : Nil
    # Materializes a floating-point or 128-bit vector constant (*low*, *high*) into *dst*.
    private abstract def load_float_constant(reg_class : IR::RegClass, dst : UInt32, low : UInt64, high : UInt64) : Nil

    # Emits the function prologue, stack-limit check, and baseline tier-up countdown.
    private abstract def emit_entry : Nil
    # Emits the function epilogue and return instruction.
    private abstract def emit_return : Nil
    # Reestablishes the fixed registers in an exception handler.
    private abstract def emit_landing : Nil
    # Emits an unconditional branch to *label*.
    private abstract def emit_jump(label : Asm::Label) : Nil
    # Emits a conditional branch to *label* when *test* succeeds.
    private abstract def emit_jump_if(test : Test, label : Asm::Label) : Nil
    # Emits a bounds-clamped indirect jump table indexed by *index* into *targets*.
    private abstract def emit_jump_table(index : UInt32, targets : Array(Asm::Label)) : Nil
    # Emits a trap stub for `TrapCode` *code* at Wasm instruction *position*.
    private abstract def emit_trap(code : UInt32, position : UInt32) : Nil
    # Emits the shared tail code that dispatches traps to `Stub::Raise`.
    private abstract def emit_traps_end : Nil

    # Compares *a* with *b*, or with *imm* if *b* is nil.
    private abstract def compare(code : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Test
    # Returns the logical negation of *test*.
    private abstract def invert(test : Test) : Test
    # Sets *dst* to 1 if *test* holds, or 0 otherwise.
    private abstract def set_if(test : Test, dst : UInt32) : Nil
    # Sets *dst* to *a* if *test* holds, or *b* otherwise, without branching.
    private abstract def select_if(reg_class : IR::RegClass, test : Test, dst : UInt32, a : UInt32, b : UInt32) : Nil
    # dst = the test holds ? a : 0
    private abstract def keep_if(test : Test, dst : UInt32, a : UInt32) : Nil
    # Emits a non-comparison numeric instruction *code* on *a* and optional *b*/*imm* into *dst*.
    private abstract def numeric(code : UInt32, dst : UInt32, a : UInt32, b : UInt32?, imm : UInt64) : Nil
    # Emits a SIMD vector operation for *inst* into *dst*.
    private abstract def vector(inst : IR::Inst, dst : UInt32) : Nil
    # Emits a SIMD `i8x16.shuffle` for *inst* into *dst*.
    private abstract def shuffle(inst : IR::Inst, dst : UInt32) : Nil

    # Loads a 64-bit word at *offset* from the current `Abi::Instance` into *dst*.
    private abstract def load_instance(dst : UInt32, offset : Int32) : Nil
    # Computes the address of `instance + offset` into *dst*.
    private abstract def address_instance(dst : UInt32, offset : Int32) : Nil
    # Loads a field of *storage* width at *base* + *offset* into *dst*.
    private abstract def load_field(storage : Storage, signed : Bool, reg_class : IR::RegClass, dst : UInt32, base : UInt32, offset : Int32) : Nil
    # Stores *src* into a field of *storage* width at *base* + *offset*.
    private abstract def store_field(storage : Storage, reg_class : IR::RegClass, src : UInt32, base : UInt32, offset : Int32) : Nil

    # Emits a bounds-checked linear memory load for *inst* into *dst*.
    private abstract def load_memory(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
    # Emits a bounds-checked linear memory store of *value* for *inst*.
    private abstract def store_memory(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
    # Emits a bounds-checked SIMD lane load replacing one lane of *vector* into *dst*.
    private abstract def load_lane(inst : IR::Inst, address : UInt32, vector : UInt32, dst : UInt32) : Nil
    # Emits a bounds-checked SIMD lane store from *vector*.
    private abstract def store_lane(inst : IR::Inst, address : UInt32, vector : UInt32) : Nil
    # Loads the current page count of *memory* into *dst*.
    private abstract def memory_size(memory : Int32, dst : UInt32) : Nil
    # Emits a bounds- and alignment-checked atomic load from linear memory into *dst*.
    private abstract def atomic_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
    # Emits a bounds- and alignment-checked atomic store of *value* to linear memory.
    private abstract def atomic_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
    # Emits a bounds- and alignment-checked atomic read-modify-write or compare-exchange on linear memory.
    private abstract def atomic_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
    # Emits a full sequential-consistency memory fence.
    private abstract def fence : Nil
    # Emits a processor spin-loop pause hint.
    private abstract def pause : Nil
    # Computes the native address of a global, table slot, struct field, or array element into *dst*.
    private abstract def cell_address(inst : IR::Inst, a : UInt32?, b : UInt32?, dst : UInt32) : Nil
    # Emits an atomic load from aligned native *address* into *dst*.
    private abstract def cell_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
    # Emits an atomic store of *value* to aligned native *address*.
    private abstract def cell_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
    # Emits an atomic read-modify-write or compare-exchange on aligned native *address*.
    private abstract def cell_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
    # Emits a barrier publishing prior writes (and optionally ordering prior *reads*).
    private abstract def publish(reads : Bool) : Nil
    # Computes the native address of thread-local *global* into *dst*, or zero if unallocated.
    private abstract def thread_local(global : Int32, dst : UInt32) : Nil
    # Loads the size of a table that other threads may grow, so that everything
    # is visible that they did before.
    private abstract def load_shared_table_size(dst : UInt32, table : UInt32) : Nil
    # Emits a bounds-checked read of *index* from the table in *inst* into *dst*.
    private abstract def table_get(inst : IR::Inst, index : UInt32, dst : UInt32) : Nil
    # Emits a bounds-checked write of *value* at *index* into the table in *inst*.
    private abstract def table_set(inst : IR::Inst, index : UInt32, value : UInt32) : Nil
    # Emits a null- and bounds-checked element read from *array* at *index* into *dst*.
    private abstract def array_get(inst : IR::Inst, array : UInt32, index : UInt32, dst : UInt32) : Nil
    # Emits a null- and bounds-checked element write of *value* to *array* at *index*.
    private abstract def array_set(inst : IR::Inst, array : UInt32, index : UInt32, value : UInt32) : Nil
    # Tests whether *value* matches the reference type encoded in *inst*, storing 0 or 1 in *dst*.
    private abstract def type_test(inst : IR::Inst, value : UInt32, dst : UInt32) : Nil
    # Loads the pending exception pointer from `Abi::Context#exception` into *dst*.
    private abstract def load_exception(dst : UInt32) : Nil

    # Emits a direct (or *tail*) call to function *index* with arguments at frame slot *base*.
    private abstract def call(index : Int32, base : Int32, tail : Bool) : Nil
    # Emits an indirect (or tail) call through the table in *inst* at *index*.
    private abstract def call_indirect(inst : IR::Inst, index : UInt32) : Nil
    # Emits a call (or tail call) through function reference *function*.
    private abstract def call_ref(inst : IR::Inst, function : UInt32) : Nil
    # Emits a call to runtime *helper* passing frame slot *base* and *imm*.
    private abstract def call_helper(helper : Helper, base : Int32, imm : UInt64) : Nil

    # Lane numbers in a vector, for each lane of a half.
    private LANES = 0x0F0F0F0F0F0F0F0F_u64

    # The register with all lanes that a shuffle takes, if there is just one.
    private def only_source?(inst : IR::Inst) : Int32?
      return inst.a if inst.a == inst.b
      # The bit that is set for lanes of the second.
      second = {inst.imm, inst.imm2}.map { |lanes| lanes & 0x1010101010101010_u64 }
      return inst.a if second.all?(0_u64)
      inst.b if second.all?(0x1010101010101010_u64)
    end

    # Puts the high half of the product of *a* and *value* into *dst*.
    private abstract def multiply_high(dst : UInt32, a : UInt32, value : UInt64, signed : Bool) : Nil

    # Pays for work, going to *slow* when the quantum is used up.
    private abstract def charge(cost : UInt64, slow : Asm::Label) : Nil
    # Counts a call or an iteration of baseline code that is about to run *size*
    # instructions, going to *slow* when there were enough to optimize the function.
    private abstract def count_down(size : Int32, slow : Asm::Label) : Nil
    # Emits a call to shared runtime *stub*.
    private abstract def call_stub(stub : Stub) : Nil
    # The register with the argument of a stub.
    private abstract def stub_argument : UInt32

    # Stores the cached quantum register back to `Abi::Context#quantum` on
    # architectures that keep it in a register only for some functions.
    private def store_quantum : Nil
    end

    # Returns the 1-based index of the register holding the quantum for `Stub::Fault`, or 0.
    private def saved_quantum : UInt32
      0_u32
    end

    # Reloads the cached quantum register from `Abi::Context#quantum`.
    private def load_quantum : Nil
    end

    # Returns the target-specific macro-assembler instance.
    private abstract def masm

    # :section: Driver

    # Generates the code of the function.
    def generate : CompiledFunction
      emit_entry
      load_initial_locals
      @function.insts.each_with_index do |inst, i|
        @work.try(&.spend(2))
        @index = i
        @inst = inst
        translate(inst)
      end
      while deferred = @deferred.shift?
        deferred.call
      end
      # Emitting a trap never needs another one.
      @traps.each do |(code, position), label|
        masm.bind(label)
        emit_trap(code, position)
      end
      emit_traps_end
      emit_constants
      code = masm.finish
      handlers = @function.handlers.map do |handler|
        CompiledFunction::Handler.new(handler.from, handler.to, masm.offset_of(@labels[handler.label]).to_u32)
      end
      CompiledFunction.new(@function.index, code, @sites, handlers, @accesses, saved_quantum, @loops)
    end

    # Label of data after the code that holds both numbers.
    private def constant_label(low : UInt64, high : UInt64) : Asm::Label
      @constants[{low, high}] ||= masm.label
    end

    # Emits the 16-byte aligned constant pool at the end of the function.
    private def emit_constants : Nil
      return if @constants.empty?
      masm.align(16)
      @constants.each do |numbers, label|
        masm.bind(label)
        numbers.each { |number| emit_number(number) }
      end
    end

    # Emits a 64-bit little-endian constant word into the constant pool.
    private abstract def emit_number(value : UInt64) : Nil

    # Loads live parameters into their assigned registers and zero-initializes live locals.
    private def load_initial_locals : Nil
      @function.local_count.times do |local|
        next unless @allocation.initial_locals.includes?(local)
        reg_class = @registers[local].reg_class
        location = @locations[local]
        if local < @function.param_count
          next if location < 0
          load_slot(reg_class, location.to_u32, slot_of(local))
          @clean << local
        elsif location < 0
          store_slot_constant(slot_of(local), 0_u64)
          store_slot_constant(slot_of(local) + 1, 0_u64) if reg_class.vector?
        elsif reg_class.fp?
          load_float_constant(reg_class, location.to_u32, 0_u64, 0_u64)
        else
          load_constant(location.to_u32, 0_u64)
        end
      end
    end

    # Yields the values in registers that are needed after the current
    # instruction and existed before it.
    private def each_live(& : Int32 ->) : Nil
      @allocation.across[@index]?.try(&.each { |register| yield register })
    end

    # Spills all dirty register-allocated values live across the current instruction.
    private def save_live : Nil
      each_live do |register|
        next unless @clean.add?(register)
        store_slot(@registers[register].reg_class, @locations[register].to_u32, slot_of(register))
      end
    end

    # Reloads all register-allocated values live across the current instruction.
    private def restore_live : Nil
      each_live do |register|
        load_slot(@registers[register].reg_class, @locations[register].to_u32, slot_of(register))
      end
    end

    # Surrounds a call, which no register survives.
    private def around_call(& : ->) : Nil
      save_live
      store_quantum
      yield
      restore_live
      load_quantum
    end

    # Records that the instruction just emitted was a call.
    private def record_site(position : UInt32 = @inst.position) : Nil
      @sites << CompiledFunction::Site.new(masm.offset.to_u32, position)
    end

    # Label of code that raises *code* for the current instruction.
    private def trap_label(code : TrapCode) : Asm::Label
      trap_label(code.value)
    end

    # Label of code that raises raw trap *code* for the current instruction.
    private def trap_label(code : UInt32) : Asm::Label
      @traps[{code, @inst.position}] ||= masm.label
    end

    # Emits code later, outside of the main path, and continues after this
    # point. Yields the label to branch to.
    private def defer(& : Asm::Label, Asm::Label ->) : Nil
      slow, resume = masm.label, masm.label
      yield slow, resume
      masm.bind(resume)
    end

    # Whether checks are followed by something that makes the address harmless in
    # case the processor guessed the result of the check wrong.
    private GUARDED = Asm::Speculation::GUARDED

    # Instructions to look at for another access that a check helps.
    private LOOKAHEAD = 32

    # Whether the check of *inst* should clear the register with the address, so
    # that following accesses need no check of their own. Otherwise a copy is
    # cleared, because later computations would have to wait for the check.
    private def shared_check?(inst : IR::Inst, ending : UInt64) : Bool
      return false if @locations[inst.a] < 0
      insts = @function.insts
      (@index + 1).upto(Math.min(@index + LOOKAHEAD, insts.size - 1)) do |i|
        other = insts[i]
        return false if other.op.label? || other.op.catch?
        return true if other.op.memory_access? && other.a == inst.a && other.aux == inst.aux && other.imm < ending
        return false if other.dst == inst.a
      end
      false
    end

    # Notes that *size* bytes from the address of *inst* are in bounds, and that
    # its register is cleared otherwise. The copy in its slot is not.
    private def remember_check(inst : IR::Inst, size : UInt64) : Nil
      @checked[inst.a] = Checked.new(inst.aux, size)
      @clean.delete(inst.a)
    end

    # Whether only the low half of an address in *memory* counts. The high half of
    # every 32-bit value in a register or slot is zero.
    private def narrow?(memory : Int32) : Bool
      !@mod.memories[memory].memory64?
    end

    # Whether accesses that end *ending* bytes after an address in *memory* stay in
    # its reserved address space, so that only the check itself is needed.
    private def reserved?(memory : Int32, ending : UInt64) : Bool
      narrow?(memory) && ending <= RESERVED_OFFSETS
    end

    # Whether the processor checks the bounds of *inst*, which ends *ending* bytes
    # after its address. See `Faults`.
    private def faults?(inst : IR::Inst, ending : UInt64) : Bool
      Faults::ENABLED && inst.aux == 0 && inst.imm <= UInt32::MAX && reserved?(0, ending) && !inst.op.atomic?
    end

    # Notes that the code from here on is an access of *inst* that may fault. If it
    # does not, *ending* bytes from the address are in bounds.
    private def record_access(inst : IR::Inst, ending : UInt64) : Nil
      @accesses << CompiledFunction::Site.new(masm.offset.to_u32, inst.position)
      @checked[inst.a] = Checked.new(inst.aux, ending)
    end

    # Whether *inst* writes to memory, more than *whole* bytes at once. If a part of
    # these is out of bounds, a processor may write the others before it faults.
    private def torn?(inst : IR::Inst, size : Int32, whole : Int32) : Bool
      size > whole && (inst.op.store? || inst.op.store_lane?)
    end

    # Whether a memory always has at least *size* bytes.
    private def always_present?(memory : Int32, size : UInt64) : Bool
      (size - 1) // WASM_PAGE < @mod.memories[memory].limits.min
    end

    # Size of one WebAssembly linear memory page in bytes (64 KiB).
    private WASM_PAGE = 65536_u64

    # Whether *size* bytes from the address in *register* are in bounds because
    # an earlier access was.
    private def checked?(register : Int32, memory : Int32, size : UInt64) : Bool
      known = @checked[register]?
      !known.nil? && known.memory == memory && known.size >= size
    end

    # :section: Locations

    # Returns the home value-frame slot of virtual *register*.
    private def slot_of(register : Int32) : Int32
      @registers[register].slot
    end

    # Machine register with the value of *register*, loaded into scratch
    # register *n* if it lives in a slot.
    private def use(register : Int32, n : Int32) : UInt32
      location = @locations[register]
      return location.to_u32 if location >= 0
      reg_class = @registers[register].reg_class
      scratch = reg_class.fp? ? float_scratch(n) : int_scratch(n)
      load_slot(reg_class, scratch, slot_of(register))
      scratch
    end

    # Yields the machine register to put the result in, and stores it.
    private def define(register : Int32, n : Int32 = 0, & : UInt32 ->) : Nil
      location = @locations[register]
      reg_class = @registers[register].reg_class
      if location >= 0
        yield location.to_u32
        @clean.delete(register)
      else
        scratch = reg_class.fp? ? float_scratch(n) : int_scratch(n)
        yield scratch
        store_slot(reg_class, scratch, slot_of(register))
      end
      @checked.delete(register)
    end

    # Forgets what was known about registers, because this can be reached in other
    # ways too.
    private def forget : Nil
      # Clearing takes time in proportion to the largest size there ever was.
      @clean.size > MAX_REUSED ? (@clean = Set(Int32).new) : @clean.clear
      @checked.size > MAX_REUSED ? (@checked = {} of Int32 => Checked) : @checked.clear
    end

    # :section: Translation

    # Translates a single IR instruction *inst* into target machine code.
    private def translate(inst : IR::Inst) : Nil
      case inst.op
      in .label?
        forget
        masm.bind(@labels[inst.aux])
      in .catch?
        forget
        masm.bind(@labels[inst.aux])
        emit_landing
        define(inst.dst) { |dst| load_exception(dst) }
      in .jump?
        following = @function.insts[@index + 1]?
        return if following && following.op.label? && following.aux == inst.aux
        emit_jump(@labels[inst.aux])
      in .branch_compare?
        test = compare(inst.code, inst.a, inst.b, inst.imm)
        emit_jump_if(inst.flag ? invert(test) : test, @labels[inst.aux])
      in .branch_table?
        emit_jump_table(use(inst.a, 0), @function.tables[inst.aux].map { |label| @labels[label] })
      in .return?
        emit_return
      in .trap?
        emit_jump(trap_label(inst.code))
      in .trap_unless?
        test = compare(EQZ, use(inst.a, 0), nil, 0_u64)
        emit_jump_if(test, trap_label(inst.code))
      in .guard?
        value = use(inst.a, 2)
        test = compare(inst.code, inst.c, inst.aux, inst.imm)
        test = invert(test) if inst.flag
        define(inst.dst, 2) { |dst| keep_if(test, dst, value) }
      in .move?
        translate_move(inst)
      in .const?
        translate_constant(inst)
      in .const_vector?
        define(inst.dst) { |dst| load_float_constant(IR::RegClass::Vector, dst, inst.imm, inst.imm2) }
      in .spill?
        translate_spill(inst)
      in .reload?
        translate_reload(inst)
      in .numeric?
        translate_numeric(inst)
      in .multiply_high?
        a = use(inst.a, 0)
        define(inst.dst) { |dst| multiply_high(dst, a, inst.imm, inst.flag) }
      in .select?
        reg_class = @registers[inst.dst].reg_class
        a, b = use(inst.a, 0), use(inst.b, 1)
        test = compare(inst.code, inst.c, inst.aux, inst.imm, 2)
        test = invert(test) if inst.flag
        define(inst.dst, 2) { |dst| select_if(reg_class, test, dst, a, b) }
      in .vector?
        define(inst.dst, 2) { |dst| vector(inst, dst) }
      in .shuffle?
        define(inst.dst, 2) { |dst| shuffle(inst, dst) }
      in .load?
        address = use(inst.a, 0)
        define(inst.dst, 1) { |dst| load_memory(inst, address, dst) }
      in .store?
        store_memory(inst, use(inst.a, 0), use(inst.b, 1))
      in .load_lane?
        address, vector = use(inst.a, 0), use(inst.b, 0)
        define(inst.dst, 1) { |dst| load_lane(inst, address, vector, dst) }
      in .store_lane?
        store_lane(inst, use(inst.a, 0), use(inst.b, 0))
      in .memory_size?
        define(inst.dst) { |dst| memory_size(inst.aux, dst) }
      in .atomic_load?
        address = use(inst.a, 0)
        define(inst.dst, 1) { |dst| atomic_load(inst, address, dst) }
      in .atomic_store?
        atomic_store(inst, use(inst.a, 0), use(inst.b, 1))
      in .atomic_modify?
        address, operand = use(inst.a, 0), use(inst.b, 1)
        replacement = use(inst.c, 2) if inst.c >= 0
        define(inst.dst, 3) { |dst| atomic_modify(inst, address, operand, replacement, dst) }
      in .fence?
        fence
      in .pause?
        pause
      in .address?
        a = use(inst.a, 0) if inst.a >= 0
        b = use(inst.b, 1) if inst.b >= 0
        define(inst.dst, 2) { |dst| cell_address(inst, a, b, dst) }
      in .cell_load?
        address = use(inst.a, 0)
        define(inst.dst, 1) { |dst| cell_load(inst, address, dst) }
      in .cell_store?
        cell_store(inst, use(inst.a, 0), use(inst.b, 1))
      in .cell_modify?
        address, operand = use(inst.a, 0), use(inst.b, 1)
        replacement = use(inst.c, 2) if inst.c >= 0
        define(inst.dst, 3) { |dst| cell_modify(inst, address, operand, replacement, dst) }
      in .publish?
        publish(inst.flag)
      in .thread_local?
        define(inst.dst, 2) { |dst| thread_local(inst.aux, dst) }
      in .global_get?
        define(inst.dst) { |dst| global(inst) { |cell, storage| load_field(storage, false, @registers[inst.dst].reg_class, dst, cell, 0) } }
      in .global_set?
        value = use(inst.a, 1)
        global(inst) { |cell, storage| store_field(storage, @registers[inst.a].reg_class, value, cell, 0) }
      in .table_get?
        index = use(inst.a, 0)
        define(inst.dst, 1) { |dst| table_get(inst, index, dst) }
      in .table_set?
        table_set(inst, use(inst.a, 0), use(inst.b, 1))
      in .table_size?
        define(inst.dst) do |dst|
          load_instance(dst, @layout.tables + inst.aux * 8)
          if @mod.tables[inst.aux].shared?
            load_shared_table_size(dst, dst)
          else
            load_field(Storage::B64, false, IR::RegClass::Int, dst, dst, offsetof(Abi::Table, @size))
          end
        end
      in .call?
        return call(inst.aux, 0, tail: true) if inst.flag
        around_call { call(inst.aux, inst.imm.to_i32, tail: false) }
      in .call_indirect?
        return call_indirect(inst, use(inst.a, 0)) if inst.flag
        around_call { call_indirect(inst, use(inst.a, 0)) }
      in .call_ref?
        return call_ref(inst, use(inst.a, 0)) if inst.flag
        around_call { call_ref(inst, use(inst.a, 0)) }
      in .helper?
        around_call { call_helper(Helper.new(inst.code.to_i32), inst.aux, inst.imm) }
      in .function_ref?
        define(inst.dst) do |dst|
          if inst.aux < @layout.import_count
            load_instance(dst, @layout.import(inst.aux))
          else
            address_instance(dst, @layout.function(inst.aux))
          end
        end
      in .field_get?
        object = use(inst.a, 0)
        check_null(inst, object)
        define(inst.dst, 1) do |dst|
          load_field(Storage.new(inst.code), inst.flag, @registers[inst.dst].reg_class, dst, object, inst.imm.to_i32)
        end
      in .field_set?
        object, value = use(inst.a, 0), use(inst.b, 1)
        check_null(inst, object)
        store_field(Storage.new(inst.code), @registers[inst.b].reg_class, value, object, inst.imm.to_i32)
      in .array_get?
        array, index = use(inst.a, 0), use(inst.b, 1)
        define(inst.dst, 2) { |dst| array_get(inst, array, index, dst) }
      in .array_set?
        array_set(inst, use(inst.a, 0), use(inst.b, 1), use(inst.c, 2))
      in .array_size?
        array = use(inst.a, 0)
        emit_jump_if(compare(EQZ64, array, nil, 0_u64), trap_label(TrapCode::NullArrayReference))
        define(inst.dst, 1) do |dst|
          load_field(Storage::B32, false, IR::RegClass::Int, dst, array, offsetof(Abi::ArrayObject, @size))
        end
      in .type_test?
        value = use(inst.a, 0)
        define(inst.dst, 1) { |dst| type_test(inst, value, dst) }
      in .tag_ref?
        define(inst.dst) { |dst| load_instance(dst, @layout.tags + inst.aux * 8) }
      in .charge?
        translate_charge(inst)
      end
    end

    # Numeric opcode for `i32.eqz`.
    private EQZ = AST::Opcode::I32Eqz.value.to_u32
    # Numeric opcode for `i64.eqz`.
    private EQZ64 = AST::Opcode::I64Eqz.value.to_u32

    # Compares virtual registers; *b* may be `IR::IMM` or `IR::NONE`.
    private def compare(code : UInt32, a : Int32, b : Int32, imm : UInt64, n : Int32 = 0) : Test
      left = use(a, n)
      compare(code, left, b >= 0 ? use(b, n == 0 ? 1 : 3) : nil, imm)
    end

    # Traps with `TrapCode` `inst.aux` if *object* is null (when `inst.aux != 0`).
    private def check_null(inst : IR::Inst, object : UInt32) : Nil
      return if inst.aux == 0
      emit_jump_if(compare(EQZ64, object, nil, 0_u64), trap_label(inst.aux.to_u32))
    end

    # Whether other threads may grow the memory, so that a copy of its size can be
    # out of date. It is only ever too small, because memories never shrink.
    private def shared?(memory : Int32) : Bool
      @mod.memories[memory].shared?
    end

    # Base two logarithm of the size of an atomic access.
    private def atomic_size(inst : IR::Inst) : Int32
      AST::AtomicOpcode.new(inst.code).access_size.not_nil!.trailing_zeros_count.to_i32
    end

    # Loads the address of global `inst.aux` into scratch 0 and yields it with its `Storage`.
    private def global(inst : IR::Inst, & : UInt32, Storage ->) : Nil
      cell = int_scratch(0)
      load_instance(cell, @layout.globals + inst.aux * 8)
      yield cell, @mod.globals[inst.aux].value_type.v128? ? Storage::B128 : Storage::B64
    end

    # Translates `IR::Op::Move` between registers and/or frame slots.
    private def translate_move(inst : IR::Inst) : Nil
      reg_class = @registers[inst.dst].reg_class
      if @locations[inst.dst] >= 0 || @locations[inst.a] < 0
        # From anywhere to a register, or between slots.
        return if @locations[inst.dst] < 0 && slot_of(inst.dst) == slot_of(inst.a)
        define(inst.dst) do |dst|
          if @locations[inst.a] >= 0
            source = @locations[inst.a].to_u32
            move(reg_class, dst, source) unless source == dst
          else
            load_slot(reg_class, dst, slot_of(inst.a))
          end
        end
      else
        store_slot(reg_class, @locations[inst.a].to_u32, slot_of(inst.dst))
        @checked.delete(inst.dst)
      end
    end

    # Translates `IR::Op::Const` into a register or directly into its frame slot.
    private def translate_constant(inst : IR::Inst) : Nil
      if @locations[inst.dst] < 0
        store_slot_constant(slot_of(inst.dst), inst.imm)
        @checked.delete(inst.dst)
      elsif @registers[inst.dst].reg_class.fp?
        define(inst.dst) { |dst| load_float_constant(IR::RegClass::Float, dst, inst.imm, 0_u64) }
      else
        define(inst.dst) { |dst| load_constant(dst, inst.imm) }
      end
    end

    # Translates `IR::Op::Spill`, eliding redundant writes to a clean home slot.
    private def translate_spill(inst : IR::Inst) : Nil
      return store_slot_constant(inst.aux, inst.imm) if inst.a == IR::IMM
      home = slot_of(inst.a) == inst.aux
      reg_class = @registers[inst.a].reg_class
      if @locations[inst.a] >= 0
        return if home && !@clean.add?(inst.a)
        store_slot(reg_class, @locations[inst.a].to_u32, inst.aux)
      elsif !home
        store_slot(reg_class, use(inst.a, 0), inst.aux)
      end
    end

    # Translates `IR::Op::Reload` from frame slot `inst.aux` into `inst.dst`.
    private def translate_reload(inst : IR::Inst) : Nil
      home = slot_of(inst.dst) == inst.aux
      return if home && @locations[inst.dst] < 0
      define(inst.dst) { |dst| load_slot(@registers[inst.dst].reg_class, dst, inst.aux) }
      @clean << inst.dst if home
    end

    # Translates `IR::Op::Numeric` as either a comparison or an arithmetic/conversion op.
    private def translate_numeric(inst : IR::Inst) : Nil
      if Numeric.comparison?(inst.code)
        test = compare(inst.code, inst.a, inst.b, inst.imm)
        define(inst.dst) { |dst| set_if(test, dst) }
      else
        a = use(inst.a, 0)
        b = inst.b >= 0 ? use(inst.b, 1) : nil
        define(inst.dst) { |dst| numeric(inst.code, dst, a, b, inst.imm) }
      end
    end

    # Translates `IR::Op::Charge`, emitting a deferred yield path and OSR loop entry/countdown.
    private def translate_charge(inst : IR::Inst) : Nil
      return if inst.imm == 0
      index = @index
      live = [] of Int32
      each_live { |register| live << register }
      defer do |slow, resume|
        charge(inst.imm, slow)
        dirty = live.reject { |register| @clean.includes?(register) }
        @deferred << -> do
          masm.bind(slow)
          dirty.each { |r| store_slot(@registers[r].reg_class, @locations[r].to_u32, slot_of(r)) }
          store_quantum
          call_stub(Stub::Yield)
          record_site(inst.position)
          # All values are in their slots here, where baseline code always has them.
          @loops << CompiledFunction::Site.new(masm.offset.to_u32, index.to_u32) if inst.flag && @optimize
          load_quantum
          live.each { |r| load_slot(@registers[r].reg_class, @locations[r].to_u32, slot_of(r)) }
          emit_jump(resume)
          nil
        end
      end
      count_iteration(index, inst.imm2.to_i32) if inst.flag && !@optimize
    end

    # Goes on with optimized code if there were enough iterations. The number of the
    # function and that of the instruction say where.
    private def count_iteration(index : Int32, size : Int32) : Nil
      function = @function.index
      defer do |slow, resume|
        count_down(size, slow)
        @deferred << -> do
          masm.bind(slow)
          masm.mov_imm(stub_argument, function.to_u64 | index.to_u64 << 32)
          call_stub(Stub::EnterLoop)
          emit_jump(resume)
          nil
        end
      end
    end

    # What running *size* instructions counts, compared to what it takes to optimize the
    # function. That is proportional to its size, except for very small ones.
    private def share(size : Int32) : Int32
      Math.max(1_i64, ModuleCode::RUN.to_i64 * size // (@function.insts.size + FIXED_COST)).to_i32
    end

    # What `Allocation` must respect around an instruction.
    private def constraint(inst : IR::Inst) : Allocation::Constraint
      case inst.op
      when .call?, .call_indirect?, .call_ref?
        inst.flag ? Allocation::Constraint::None : Allocation::Constraint::Clobbers
      when .helper?
        Allocation::Constraint::Clobbers
      else
        inst.op.early_result? ? Allocation::Constraint::EarlyResult : Allocation::Constraint::None
      end
    end
  end
end
