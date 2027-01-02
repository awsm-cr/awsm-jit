require "./module_info"
require "./ir"
require "./opcodes"

module Awsm::JIT
  # Translates one validated function to `IR`.
  #
  # The operand stack is resolved here: each entry has a fixed slot in the
  # frame, and entries that are constants or unmodified locals are not even
  # computed until something needs them in a register. Code that cannot be
  # reached is dropped.
  #
  # ```
  # ir = Awsm::JIT::Lowering.lower(info, 0_u32, metered: false)
  # ```
  class Lowering
    # Value on the operand stack.
    private struct Operand
      # Representation of an operand stack entry.
      enum Kind : UInt8
        # Held in a register of its own.
        Temporary
        # Equal to the current value of a local.
        Local
        Constant
      end

      # Representation kind of this stack entry.
      getter kind : Kind
      # Register class of the value.
      getter reg_class : IR::RegClass
      # Position in the frame, whatever the kind.
      getter slot : Int32
      # Backing virtual register for `Temporary` or `Local`, or `IR::NONE`.
      getter register : Int32
      # Low 64 bits of a `Constant` value.
      getter low : UInt64
      # High 64 bits of a `Constant` vector value.
      getter high : UInt64

      # Creates an operand stack entry with *kind*, *reg_class*, and frame *slot*.
      def initialize(@kind, @reg_class, @slot, @register = IR::NONE, @low = 0_u64, @high = 0_u64)
      end

      delegate temporary?, local?, constant?, to: @kind
    end

    # An enclosing block, loop, or the function itself.
    private class Block
      # Label that branches go to, nil for the function, which they leave.
      getter label : Int32?
      # Values that branches carry.
      getter types : Indexable(Types::ValueType)
      # Registers that receive them.
      getter targets : Array(Int32)
      # Operand stack size below the block's parameters.
      getter height : Int32
      # Frame slot of the first parameter.
      getter base : Int32
      # Whether any branch targets this block.
      property? branched = false

      # Creates a control-flow block frame.
      def initialize(@label, @types, @targets, @height, @base)
      end
    end

    # Maps commutable integer binary/comparison opcodes to their operand-swapped counterpart.
    private COMMUTED = {
      AST::Opcode::I32Add => AST::Opcode::I32Add, AST::Opcode::I64Add => AST::Opcode::I64Add,
      AST::Opcode::I32Mul => AST::Opcode::I32Mul, AST::Opcode::I64Mul => AST::Opcode::I64Mul,
      AST::Opcode::I32And => AST::Opcode::I32And, AST::Opcode::I64And => AST::Opcode::I64And,
      AST::Opcode::I32Or => AST::Opcode::I32Or, AST::Opcode::I64Or => AST::Opcode::I64Or,
      AST::Opcode::I32Xor => AST::Opcode::I32Xor, AST::Opcode::I64Xor => AST::Opcode::I64Xor,
      AST::Opcode::I32Eq => AST::Opcode::I32Eq, AST::Opcode::I64Eq => AST::Opcode::I64Eq,
      AST::Opcode::I32Ne => AST::Opcode::I32Ne, AST::Opcode::I64Ne => AST::Opcode::I64Ne,
      AST::Opcode::I32LtS => AST::Opcode::I32GtS, AST::Opcode::I32GtS => AST::Opcode::I32LtS,
      AST::Opcode::I32LtU => AST::Opcode::I32GtU, AST::Opcode::I32GtU => AST::Opcode::I32LtU,
      AST::Opcode::I32LeS => AST::Opcode::I32GeS, AST::Opcode::I32GeS => AST::Opcode::I32LeS,
      AST::Opcode::I32LeU => AST::Opcode::I32GeU, AST::Opcode::I32GeU => AST::Opcode::I32LeU,
      AST::Opcode::I64LtS => AST::Opcode::I64GtS, AST::Opcode::I64GtS => AST::Opcode::I64LtS,
      AST::Opcode::I64LtU => AST::Opcode::I64GtU, AST::Opcode::I64GtU => AST::Opcode::I64LtU,
      AST::Opcode::I64LeS => AST::Opcode::I64GeS, AST::Opcode::I64GeS => AST::Opcode::I64LeS,
      AST::Opcode::I64LeU => AST::Opcode::I64GeU, AST::Opcode::I64GeU => AST::Opcode::I64LeU,
    }

    # Lowers the function at *index*. With *metered*, every instruction costs
    # one unit of `IR::Op::Charge`; otherwise calls and loop iterations do.
    def self.lower(mod : ModuleInfo, index : UInt32, metered : Bool) : IR::Function
      function = mod.body(index)
      new(mod, index, metered).lower(function.body, function.locals, mod.func_type(function.type_idx))
    end

    # Lowers a constant expression to a function without parameters.
    def self.lower_expression(mod : ModuleInfo, body : AST::Expression, type : Types::ValueType) : IR::Function
      new(mod, UInt32::MAX, false).lower(body, [] of Types::ValueType, Types::FuncType.new([] of Types::ValueType, [type]))
    end

    # Slots between the frames of a caller and a callee, at least. Every call
    # uses native stack, so it must also use some of the bounded value stack.
    MIN_FRAME = 4

    # Instructions and registers a function may have, which bounds the memory
    # that compiling it takes.
    private MAX_SIZE = 2_000_000

    # Generated instructions that one unit of metered work pays for, at most.
    private MAX_WORK = 16

    # Generated instructions that one unit pays for without metering. An iteration
    # pays for all branches of a loop but takes few of them, and yields should not slow
    # it down.
    private CODE_PER_UNIT = 64

    # Instructions of the largest function that costs nothing to call.
    private FREE_LEAF = 16

    # Stack entries that may mirror a local while others are assigned.
    private MAX_MIRRORS = 64

    @types : Types::ResolvedTypes

    # Work that every function takes, however small it is.
    private WORK = 20

    # Initializes lowering state for function *index* in *mod*.
    protected def initialize(@mod : ModuleInfo, index : UInt32, @metered : Bool)
      @types = @mod.types
      @work = Work.current?
      spend(WORK)
      @function = IR::Function.new(index)
      @stack = [] of Operand
      # Entries of the stack below this one mirror no local.
      @detached = 0
      @blocks = [] of Block
      # First free slot of the frame.
      @top = 0
      @reachable = true
      # Number of instructions seen, and the position of the current one.
      @count = 0_u32
      @position = 0_u32
      # The `Charge` that pays for the code being lowered.
      @charge = 0
      @cost = 0_u64
    end

    # Lowers *body* with declared *locals* and signature *type* into an `IR::Function`.
    protected def lower(body : AST::Expression, locals : Array(Types::ValueType), type : Types::FuncType) : IR::Function
      type.params.each { |param| declare_local(param) }
      @function.param_count = @function.registers.size
      locals.each { |local| declare_local(local) }
      @function.local_count = @function.registers.size
      @top = Math.max(@top, MIN_FRAME)
      @function.frame_size = Math.max(@top, Layout.size(type.results))
      @blocks << Block.new(nil, type.results, [] of Int32, 0, @top)
      start_charge(1_u64)
      lower_body(body)
      emit_return if @reachable
      if @metered
        finish_charge
      else
        first = @function.insts.index!(&.op.charge?)
        pay_for_size(first, leaf: !@function.has_loop? && @function.insts.none?(&.op.calls?))
      end
      @function
    end

    # Without metering, the `Charge` at *index* pays for all code from there on, so
    # that much of it cannot keep other fibers waiting. The code of a small *leaf*
    # is free: its callers pay for the call.
    private def pay_for_size(index : Int32, leaf : Bool = false) : Nil
      size = @function.insts.size - index
      cost = leaf && size <= FREE_LEAF ? 0 : Math.max(1, size // CODE_PER_UNIT)
      @function.insts[index] = @function.insts[index].copy_with(imm: cost.to_u64)
    end

    # Allocates a parameter or local register and reserves its frame slots for *type*.
    private def declare_local(type : Types::ValueType) : Nil
      @function.registers << IR::Register.new(IR::RegClass.of(type), @top)
      reserve(Layout.slots(type))
    end

    # :section: Emitting

    # Appends an `IR::Inst` with *op* and *fields* at the current Wasm position.
    private def emit(op : IR::Op, **fields) : Nil
      too_large if @function.insts.size >= MAX_SIZE
      spend(1)
      @function.insts << IR::Inst.new(op, **fields, position: @position)
    end

    # Charges *amount* units to the active `Work` budget, if any.
    private def spend(amount : Int32) : Nil
      @work.try(&.spend(amount))
    end

    # Advances `@top` by *slots* and grows `@function.frame_size` if needed.
    private def reserve(slots : Int32) : Nil
      @top += slots
      @function.frame_size = @top if @top > @function.frame_size
    end

    # Raises `CompilationError` when a function exceeds `MAX_SIZE`.
    private def too_large : NoReturn
      raise CompilationError.new("Function is too large to compile")
    end

    # Allocates a new virtual register of *reg_class* homed at frame *slot*.
    private def new_register(reg_class : IR::RegClass, slot : Int32) : Int32
      too_large if @function.registers.size >= MAX_SIZE
      spend(1)
      @function.registers << IR::Register.new(reg_class, slot)
      @function.registers.size - 1
    end

    # Allocates and returns a fresh label index.
    private def new_label : Int32
      @function.label_count.tap { @function.label_count += 1 }
    end

    # Emits `IR::Op::Label` binding *label* at the current position.
    private def place_label(label : Int32) : Nil
      emit(IR::Op::Label, aux: label)
    end

    # Starts code that is paid for separately from what precedes it.
    private def start_charge(cost : UInt64 = 0_u64, loop : Bool = false) : Nil
      finish_charge if @metered && @cost > 0
      @charge = @function.insts.size
      @cost = cost
      emit(IR::Op::Charge, imm: cost, flag: loop)
    end

    # An instruction can stand for much work, such as a call with a thousand
    # arguments, so the code that was generated sets a lower bound.
    private def finish_charge : Nil
      cost = @cost
      cost = Math.max(cost, ((@function.insts.size - @charge) // MAX_WORK).to_u64)
      @function.insts[@charge] = @function.insts[@charge].copy_with(imm: cost)
    end

    # Starts a segment that only matters when every instruction is paid for.
    private def split_charge : Nil
      start_charge if @metered
    end

    # :section: Operand stack

    # Allocates a fresh register of *reg_class*, pushes it onto `@stack`, and returns it.
    private def push(reg_class : IR::RegClass) : Int32
      register = new_register(reg_class, @top)
      push_register(register)
      register
    end

    # Allocates and pushes a fresh register for WebAssembly value *type*.
    private def push(type : Types::ValueType) : Int32
      push(IR::RegClass.of(type))
    end

    # Allocates and pushes a fresh `IR::RegClass::Int` register.
    private def push_int : Int32
      push(IR::RegClass::Int)
    end

    # Pushes a register whose slot is the next free one.
    private def push_register(register : Int32) : Nil
      reg_class = @function.registers[register].reg_class
      @stack << Operand.new(Operand::Kind::Temporary, reg_class, @top, register)
      reserve(reg_class.vector? ? 2 : 1)
    end

    # Pushes a deferred constant operand (*low*, *high*) of *reg_class*.
    private def push_constant(reg_class : IR::RegClass, low : UInt64, high : UInt64 = 0_u64) : Nil
      @stack << Operand.new(Operand::Kind::Constant, reg_class, @top, low: low, high: high)
      reserve(reg_class.vector? ? 2 : 1)
    end

    # Pushes a deferred reference to local variable *index*.
    private def push_local(index : Int32) : Nil
      reg_class = @function.registers[index].reg_class
      @stack << Operand.new(Operand::Kind::Local, reg_class, @top, index)
      reserve(reg_class.vector? ? 2 : 1)
    end

    # Pops the top operand from `@stack` and rewinds `@top` to its frame slot.
    private def pop : Operand
      operand = @stack.pop
      @detached = @stack.size if @detached > @stack.size
      @top = operand.slot
      operand
    end

    # Register holding *operand*, computing it if it is a constant.
    private def use(operand : Operand) : Int32
      return operand.register unless operand.constant?
      register = new_register(operand.reg_class, operand.slot)
      copy(register, operand)
      register
    end

    # Pops the top operand and returns a virtual register holding its value.
    private def pop_register : Int32
      use(pop)
    end

    # Emits a move or constant load copying *operand* into *register*.
    private def copy(register : Int32, operand : Operand) : Nil
      if !operand.constant?
        emit(IR::Op::Move, dst: register, a: operand.register) unless operand.register == register
      elsif operand.reg_class.vector?
        emit(IR::Op::ConstVector, dst: register, imm: operand.low, imm2: operand.high)
      else
        emit(IR::Op::Const, dst: register, imm: operand.low)
      end
    end

    # Writes *operand*, which is not used again, to *register*. If the last
    # instruction computed it, that instruction is redirected instead, unless it
    # could then overwrite an operand it still needs.
    private def move_into(register : Int32, operand : Operand) : Nil
      last = @function.insts.last
      if operand.temporary? && operand.register != register && last.dst == operand.register && !last.op.catch? &&
         !(last.op.early_result? && last.reads?(register))
        @function.insts[-1] = last.copy_with(dst: register)
      else
        copy(register, operand)
      end
    end

    # Gives stack entries from *from* on that mirror a local their own copy.
    private def detach_locals(from : Int32, local : Int32? = nil) : Nil
      Math.max(from, @detached).upto(@stack.size - 1) do |i|
        operand = @stack[i]
        next unless operand.local? && (local.nil? || operand.register == local)
        register = new_register(operand.reg_class, operand.slot)
        copy(register, operand)
        @stack[i] = Operand.new(Operand::Kind::Temporary, operand.reg_class, operand.slot, register)
      end
      @detached = @stack.size if local.nil? && from <= @detached
    end

    # Pops *count* operands, leaving them in their slots, and returns the slot
    # of the first.
    private def spill_operands(count : Int32) : Int32
      count.times { |i| spill(@stack[@stack.size - count + i]) }
      count.times { pop }
      @top
    end

    # Emits `IR::Op::Spill` writing *operand* into frame *slot*.
    private def spill(operand : Operand, slot : Int32 = operand.slot) : Nil
      if !operand.constant?
        emit(IR::Op::Spill, a: operand.register, aux: slot)
      elsif operand.reg_class.vector?
        emit(IR::Op::Spill, a: use(operand), aux: slot)
      else
        emit(IR::Op::Spill, a: IR::IMM, imm: operand.low, aux: slot)
      end
    end

    # Moves the top operands to the start of the frame, over the locals.
    private def spill_to_frame_start(types : Indexable(Types::ValueType)) : Nil
      first = @stack.size - types.size
      detach_locals(first) if types.size > 1
      size = Layout.size(types)
      @function.frame_size = size if size > @function.frame_size
      slot = 0
      types.each_index do |i|
        spill(@stack[first + i], slot)
        slot += Layout.slots(types[i])
      end
    end

    # Reloads call or helper return values of *types* from the current frame slots onto `@stack`.
    private def push_results(types : Enumerable(Types::ValueType)) : Nil
      types.each do |type|
        slot = @top
        emit(IR::Op::Reload, dst: push(type), aux: slot)
      end
    end

    # Calls a runtime helper with the top *count* operands.
    private def helper(kind : Helper, count : Int32, results : Enumerable(Types::ValueType) = [] of Types::ValueType, imm : UInt64 = 0_u64) : Nil
      base = spill_operands(count)
      # Room for operands and results that the helper keeps in slots.
      reserve(4)
      @top = base
      emit(IR::Op::Helper, code: kind.value.to_u32, aux: base, imm: imm)
      push_results(results)
    end

    # Packs two 32-bit immediates *low* and *high* into a single 64-bit immediate.
    private def pack(low : UInt32, high : UInt32) : UInt64
      low.to_u64 | high.to_u64 << 32
    end

    # :section: Control flow

    # Lowers every instruction in *body*, skipping unreachable tails while tracking positions.
    private def lower_body(body : AST::Expression) : Nil
      body.each_with_index do |inst, i|
        unless @reachable
          i.upto(body.size - 1) { |j| skip(body[j]) }
          return
        end
        spend(1)
        @position = @count
        @count += 1
        @cost += 1 if @metered
        lower(inst)
      end
    end

    # Counts instructions that are not lowered.
    private def skip(inst : AST::Instruction) : Nil
      spend(1)
      @count += 1
      case inst
      when AST::BlockInstruction, AST::TryTableInstruction
        inst.body.each { |child| skip(child) }
      when AST::IfInstruction
        inst.then_body.each { |child| skip(child) }
        inst.else_body.each { |child| skip(child) }
      end
    end

    # Resolves *type* into its parameter and result value-type lists.
    private def signature(type : AST::BlockType) : {Indexable(Types::ValueType), Indexable(Types::ValueType)}
      none = [] of Types::ValueType
      case type.kind
      in .empty?      then {none, none}
      in .value_type? then {none, [type.value_type.not_nil!]}
      in .type_index?
        func = @mod.func_type(type.type_index.not_nil!)
        {func.params, func.results}
      end
    end

    # Enters a block that branches leave at its end.
    private def open_block(params, results) : Block
      height = @stack.size - params.size
      base = params.empty? ? @top : @stack[height].slot
      slot = base
      targets = results.map do |type|
        register = new_register(IR::RegClass.of(type), slot)
        slot += Layout.slots(type)
        register
      end
      @function.frame_size = slot if slot > @function.frame_size
      Block.new(new_label, results, targets.to_a, height, base).tap { |block| @blocks << block }
    end

    # Leaves a block whose fallthrough results are on the stack.
    private def close_block : Nil
      block = @blocks.pop
      return unless block.branched?
      if @reachable
        block.targets.reverse_each { |target| move_result(target, block) }
      end
      merge(block)
    end

    # Moves a single fallthrough result of *block* into *target*, redirecting when possible.
    private def move_result(target : Int32, block : Block) : Nil
      block.targets.size == 1 ? move_into(target, pop) : copy(target, pop)
    end

    # Continues after *block* with its results in their registers.
    private def merge(block : Block) : Nil
      place_label(block.label.not_nil!)
      reset_stack(block)
      block.targets.each { |target| push_register(target) }
      @reachable = true
      split_charge
    end

    # Drops everything the block left on the stack, including its parameters.
    private def reset_stack(block : Block) : Nil
      truncate_stack(block.height)
      @top = block.base
    end

    # Truncates `@stack` to *size* entries and clamps `@detached`.
    private def truncate_stack(size : Int32) : Nil
      @stack.truncate(0, size)
      @detached = size if @detached > size
    end

    # Returns the enclosing `Block` at relative branch depth *label*.
    private def block_at(label : UInt32) : Block
      @blocks[@blocks.size - 1 - label]
    end

    # Whether a branch only has to jump.
    private def plain_branch?(block : Block) : Bool
      return false unless block.label
      spend(block.targets.size // 4)
      first = @stack.size - block.targets.size
      block.targets.each_with_index.all? do |target, i|
        operand = @stack[first + i]
        operand.temporary? && operand.register == target
      end
    end

    # Leaves for *block* with the values on top of the stack, which stay there.
    private def branch(block : Block) : Nil
      return emit_return unless label = block.label
      first = @stack.size - block.targets.size
      block.targets.each_with_index { |target, i| copy(target, @stack[first + i]) }
      jump(block, label)
    end

    # Like `branch`, when nothing uses the values afterwards.
    private def leave(block : Block) : Nil
      if (label = block.label) && block.targets.size == 1
        move_into(block.targets[0], @stack.last)
        jump(block, label)
      else
        branch(block)
      end
      stop
    end

    # Marks *block* as branched-to and emits `IR::Op::Jump` to *label*.
    private def jump(block : Block, label : Int32) : Nil
      block.branched = true
      emit(IR::Op::Jump, aux: label)
    end

    # Spills function return values to slot 0 and emits `IR::Op::Return`.
    private def emit_return : Nil
      types = @blocks.first.types
      spend(types.size // 4)
      values = @stack.last(types.size)
      detached = @detached
      spill_to_frame_start(types)
      emit(IR::Op::Return)
      # Spilling may have changed them, but only on the way out.
      values.each_with_index { |value, i| @stack[@stack.size - values.size + i] = value }
      @detached = detached
    end

    # Marks subsequent instructions in the current block as unreachable.
    private def stop : Nil
      @reachable = false
    end

    # A comparison that decides a branch: taken when it holds, unless inverted.
    private record Condition, code : UInt32, a : Int32, b : Int32, imm : UInt64, inverted : Bool do
      # Returns a copy of this condition with `inverted` toggled.
      def invert : Condition
        copy_with(inverted: !inverted)
      end
    end

    # Pops an i32 condition. If the last instruction is the comparison that
    # computed it, the comparison is folded into the condition.
    private def pop_condition : Condition
      operand = pop
      register = use(operand)
      inverted = true
      while comparison = take_comparison(register)
        inverted = !inverted
        return Condition.new(comparison.code, comparison.a, comparison.b, comparison.imm, inverted) unless comparison.code == EQZ
        register = comparison.a
      end
      Condition.new(EQZ, register, IR::NONE, 0_u64, inverted)
    end

    # Numeric opcode for `i32.eqz`.
    private EQZ = AST::Opcode::I32Eqz.value.to_u32

    # Removes and returns the last instruction if it is a comparison that only
    # computes *register*.
    private def take_comparison(register : Int32) : IR::Inst?
      last = @function.insts.last
      return unless last.op.numeric? && last.dst == register && register >= @function.local_count
      @function.insts.pop if Numeric.comparison?(last.code)
    end

    # Emits `IR::Op::BranchCompare` jumping to *label* when *condition* holds.
    private def branch_when(condition : Condition, label : Int32) : Nil
      emit(IR::Op::BranchCompare, code: condition.code, a: condition.a, b: condition.b, imm: condition.imm,
        flag: condition.inverted, aux: label)
    end

    # Clears the reference in *register* if *condition* does not hold. Belongs
    # where it is known to hold, after a branch that gives the reference another
    # type: without this, a processor that guessed the branch wrong would use it
    # as something that it is not.
    private def guard(register : Int32, condition : Condition, into : Int32 = register) : Nil
      return unless Asm::Speculation::GUARDED
      emit(IR::Op::Guard, dst: into, a: register, c: condition.a, aux: condition.b, code: condition.code,
        imm: condition.imm, flag: condition.inverted)
    end

    # Does the same to the reference on top of the stack. A local keeps its value,
    # and the stack gets a copy: if the local was cleared, a loop that casts it again
    # would have to wait for the last time.
    private def guard_top(condition : Condition) : Nil
      return unless Asm::Speculation::GUARDED
      operand = @stack.last
      return guard(operand.register, condition) unless operand.local?
      register = new_register(operand.reg_class, operand.slot)
      guard(operand.register, condition, register)
      @stack[-1] = Operand.new(Operand::Kind::Temporary, operand.reg_class, operand.slot, register)
    end

    # Leaves for *block* when *condition* holds. With *guarded*, that gives the
    # reference on top of the stack another type.
    private def conditional_branch(condition : Condition, block : Block, guarded : Bool = false) : Nil
      if !guarded && (label = block.label) && plain_branch?(block)
        block.branched = true
        branch_when(condition, label)
      else
        skip = new_label
        branch_when(condition.invert, skip)
        operand = @stack.last?
        guard_top(condition) if guarded
        branch(block)
        @stack[-1] = operand if guarded && operand
        place_label(skip)
      end
      split_charge
    end

    # Returns a `Condition` that holds when reference *register* is null.
    private def null_condition(register : Int32) : Condition
      Condition.new(AST::Opcode::I64Eqz.value.to_u32, register, IR::NONE, 0_u64, false)
    end

    # Lowers a `block` or `loop` instruction.
    private def lower(inst : AST::BlockInstruction) : Nil
      params, results = signature(inst.block_type)
      return lower_loop(inst, params) if inst.opcode.loop?
      detach_locals(0)
      open_block(params, results)
      lower_body(inst.body)
      close_block
    end

    # Lowers a `loop` instruction with its entry label and loop `IR::Op::Charge`.
    private def lower_loop(inst : AST::BlockInstruction, params) : Nil
      detach_locals(0)
      height = @stack.size - params.size
      spend(params.size // 4)
      targets = params.map_with_index do |_, i|
        operand = @stack[height + i]
        register = use(operand)
        @stack[height + i] = Operand.new(Operand::Kind::Temporary, operand.reg_class, operand.slot, register)
        register
      end
      base = params.empty? ? @top : @stack[height].slot
      block = Block.new(new_label, params, targets.to_a, height, base)
      block.branched = true
      @blocks << block
      @function.has_loop = true
      place_label(block.label.not_nil!)
      start_charge(1_u64, loop: true)
      charge = @charge
      lower_body(inst.body)
      pay_for_size(charge) unless @metered
      @function.insts[charge] = @function.insts[charge].copy_with(imm2: (@function.insts.size - charge).to_u64)
      @blocks.pop
    end

    # Lowers an `if`/`else` instruction.
    private def lower(inst : AST::IfInstruction) : Nil
      params, results = signature(inst.block_type)
      condition = pop_condition
      spend(params.size // 4)
      detach_locals(0)
      block = open_block(params, results)
      block.branched = true
      has_else = !inst.else_body.empty? || !results.empty?
      else_label = has_else ? new_label : block.label.not_nil!
      branch_when(condition.invert, else_label)
      saved = @stack.last(params.size)
      split_charge
      lower_body(inst.then_body)
      return close_block unless has_else

      leave(block) if @reachable
      place_label(else_label)
      reset_stack(block)
      saved.each do |operand|
        @stack << operand
        reserve(operand.reg_class.vector? ? 2 : 1)
      end
      @reachable = true
      split_charge
      lower_body(inst.else_body)
      close_block
    end

    # Lowers `br`, `br_if`, `br_on_null`, and `br_on_non_null`.
    private def lower(inst : AST::BrInstruction) : Nil
      block = block_at(inst.label_idx)
      case inst.opcode
      when .br?
        leave(block)
      when .br_if?
        conditional_branch(pop_condition, block)
      when .br_on_null?
        operand = pop
        register = use(operand)
        conditional_branch(null_condition(register), block)
        restore(operand, register)
      when .br_on_non_null?
        operand = @stack.last
        register = use(operand)
        @stack[-1] = Operand.new(Operand::Kind::Temporary, operand.reg_class, operand.slot, register) if operand.constant?
        conditional_branch(null_condition(register).invert, block)
        pop
      else
        unsupported(inst)
      end
    end

    # Puts back an operand that was just popped and is still in *register*.
    private def restore(operand : Operand, register : Int32) : Nil
      kind = operand.constant? ? Operand::Kind::Temporary : operand.kind
      @stack << Operand.new(kind, operand.reg_class, operand.slot, register)
      reserve(operand.reg_class.vector? ? 2 : 1)
    end

    # Lowers `br_table` into `IR::Op::BranchTable` and any needed value-copying trampolines.
    private def lower(inst : AST::BrTableInstruction) : Nil
      index = pop_register
      spend(inst.labels.size)
      landings = {} of UInt32 => Int32
      trampolines = [] of {Int32, Block}
      (inst.labels + [inst.default_label]).uniq.each do |depth|
        block = block_at(depth)
        if (label = block.label) && plain_branch?(block)
          block.branched = true
          landings[depth] = label
        else
          landings[depth] = new_label
          trampolines << {landings[depth], block}
        end
      end
      @function.tables << inst.labels.map { |depth| landings[depth] }.push(landings[inst.default_label])
      emit(IR::Op::BranchTable, a: index, aux: @function.tables.size - 1)
      trampolines.each do |label, block|
        place_label(label)
        branch(block)
      end
      stop
    end

    # Lowers a `try_table` instruction and registers its exception handler range.
    private def lower(inst : AST::TryTableInstruction) : Nil
      params, results = signature(inst.block_type)
      position = @position
      detach_locals(0)
      block = open_block(params, results)
      landing = new_label
      from = @count
      lower_body(inst.body)
      @function.handlers << IR::Handler.new(from, @count, landing)
      leave(block) if @reachable
      block.branched = true
      @blocks.pop
      # Rethrowing must not reach the handler that is doing it.
      @position = position
      reset_stack(block)
      lower_catches(inst.catches, landing)
      merge(block) unless block.label.nil?
    end

    # Emits the exception-dispatch chain at *landing* for *catches*, rethrowing unmatched exceptions.
    private def lower_catches(catches : Array(AST::CatchClause), landing : Int32) : Nil
      exception = push_int
      emit(IR::Op::Catch, dst: exception, aux: landing)
      split_charge
      catches.each do |clause|
        following = nil
        if tag = clause.tag_idx
          following = new_label
          actual = new_register(IR::RegClass::Int, @top)
          expected = new_register(IR::RegClass::Int, @top + 1)
          reserve(2)
          @top -= 2
          emit(IR::Op::FieldGet, dst: actual, a: exception, imm: 8_u64, code: Storage::B64.value)
          emit(IR::Op::TagRef, dst: expected, aux: tag.to_i32)
          matches = Condition.new(AST::Opcode::I64Eq.value.to_u32, actual, expected, 0_u64, false)
          branch_when(matches.invert, following)
          guard(exception, matches)
        end
        depth = @stack.size
        top = @top
        if tag
          offset = sizeof(Abi::ExceptionObject)
          @mod.tag_params(tag).each do |type|
            storage = type.v128? ? Storage::B128 : Storage::B64
            emit(IR::Op::FieldGet, dst: push(type), a: exception, imm: offset.to_u64, code: storage.value)
            offset += storage.size
          end
        end
        if clause.kind.ref?
          emit(IR::Op::Move, dst: push_int, a: exception)
        end
        branch(block_at(clause.label_idx))
        truncate_stack(depth)
        @top = top
        return unless following
        place_label(following)
      end
      helper(Helper::ThrowRef, 1)
      emit(IR::Op::Trap, code: TrapCode::Unreachable.value)
    end

    # :section: Calls

    # Lowers a direct `call` instruction.
    private def lower(inst : AST::CallInstruction) : Nil
      type = @mod.function_type(inst.func_idx)
      base = spill_operands(type.params.size)
      emit(IR::Op::Call, aux: inst.func_idx.to_i32, imm: base.to_u64)
      push_results(type.results)
    end

    # Lowers a `call_indirect` instruction.
    private def lower(inst : AST::CallIndirectInstruction) : Nil
      type = @mod.func_type(inst.type_idx)
      index = pop_register
      base = spill_operands(type.params.size)
      emit(IR::Op::CallIndirect, a: index, code: inst.type_idx, aux: inst.table_idx.to_i32, imm: base.to_u64)
      push_results(type.results)
    end

    # Lowers a `call_ref` instruction.
    private def lower(inst : AST::CallRefInstruction) : Nil
      type = @mod.func_type(inst.type_idx)
      function = pop_register
      base = spill_operands(type.params.size)
      emit(IR::Op::CallRef, a: function, code: inst.type_idx, imm: base.to_u64)
      push_results(type.results)
    end

    # Lowers a direct tail call (`return_call`).
    private def lower(inst : AST::ReturnCallInstruction) : Nil
      spill_to_frame_start(@mod.function_type(inst.func_idx).params)
      emit(IR::Op::Call, aux: inst.func_idx.to_i32, flag: true)
      stop
    end

    # Lowers an indirect tail call (`return_call_indirect`).
    private def lower(inst : AST::ReturnCallIndirectInstruction) : Nil
      params = @mod.func_type(inst.type_idx).params
      index = pop_callee(params)
      spill_to_frame_start(params)
      emit(IR::Op::CallIndirect, a: index, code: inst.type_idx, aux: inst.table_idx.to_i32, flag: true)
      stop
    end

    # Lowers a function-reference tail call (`return_call_ref`).
    private def lower(inst : AST::ReturnCallRefInstruction) : Nil
      params = @mod.func_type(inst.type_idx).params
      function = pop_callee(params)
      spill_to_frame_start(params)
      emit(IR::Op::CallRef, a: function, code: inst.type_idx, flag: true)
      stop
    end

    # Pops the operand that selects a tail called function. It is copied out of
    # the way of the arguments, which overwrite the locals and more.
    private def pop_callee(params) : Int32
      operand = pop
      slot = Math.max(@function.frame_size, Math.max(@top + 1, Layout.size(params)))
      @function.frame_size = slot + 1
      register = new_register(IR::RegClass::Int, slot)
      copy(register, operand)
      register
    end

    # :section: Variables and constants

    # Lowers `local.get`, `local.set`, `local.tee`, `global.get`, and `global.set`.
    private def lower(inst : AST::VarInstruction) : Nil
      index = inst.index.to_i32
      case inst.opcode
      when .local_get?
        push_local(index)
      when .local_set?
        set_local(index, pop)
      when .local_tee?
        set_local(index, pop)
        push_local(index)
      when .global_get?
        return get_thread_local(index) if thread_local?(index)
        return helper(Helper::VectorGet, 0, {Types::ValueType::V128}, index.to_u64) if locked_global?(index)
        emit(IR::Op::GlobalGet, dst: push(@mod.globals[index].value_type), aux: index)
      when .global_set?
        return set_thread_local(index) if thread_local?(index)
        return helper(Helper::VectorSet, 1, imm: index.to_u64) if locked_global?(index)
        emit(IR::Op::GlobalSet, a: pop_register, aux: index)
      else
        unsupported(inst)
      end
    end

    # Returns whether global *index* is thread-local.
    private def thread_local?(index : Int32) : Bool
      @mod.globals[index].thread_local?
    end

    # Lowers `global.get` on thread-local global *index*.
    private def get_thread_local(index : Int32) : Nil
      cell = thread_local(index)
      type = @mod.globals[index].value_type
      emit(IR::Op::FieldGet, a: cell, dst: push(type), code: slot_storage(type).value)
    end

    # Lowers `global.set` on thread-local global *index*.
    private def set_thread_local(index : Int32) : Nil
      cell = thread_local(index)
      emit(IR::Op::FieldSet, a: cell, b: pop_register, code: slot_storage(@mod.globals[index].value_type).value)
    end

    # Returns `Storage::B128` for `v128` values and `Storage::B64` for all other value types.
    private def slot_storage(type : Types::ValueType) : Storage
      type.v128? ? Storage::B128 : Storage::B64
    end

    # The address of a global that every thread has its own of. The first use by a
    # thread may have to make room for it. Has to come before anything is popped.
    private def thread_local(index : Int32) : Int32
      cell = new_register(IR::RegClass::Int, @top)
      reserve(1)
      present = new_label
      emit(IR::Op::ThreadLocal, dst: cell, aux: index)
      branch_when(Condition.new(AST::Opcode::I64Eqz.value.to_u32, cell, IR::NONE, 0_u64, true), present)
      helper(Helper::ThreadLocalNew, 0, imm: index.to_u64)
      emit(IR::Op::ThreadLocal, dst: cell, aux: index)
      place_label(present)
      @top -= 1
      cell
    end

    # Whether a global can change while another thread reads one half of it.
    private def locked_global?(index : Int32) : Bool
      type = @mod.globals[index]
      type.shared? && type.mutable && type.value_type.v128?
    end

    # Assigns *operand* to local *index*, detaching any stack mirrors of that local first.
    private def set_local(index : Int32, operand : Operand) : Nil
      return if operand.local? && operand.register == index
      # Entries below the innermost block were detached when it was entered.
      from = Math.max(@blocks.last.height, @detached)
      # Looking at many entries for every instruction would take too long.
      detach_locals(from) if @stack.size - from > MAX_MIRRORS
      if from.upto(@stack.size - 1).any? { |i| @stack[i].local? && @stack[i].register == index }
        detach_locals(from, index)
        copy(index, operand)
      else
        move_into(index, operand)
      end
    end

    # Lowers `i32.const` by pushing a zero-extended constant operand.
    private def lower(inst : AST::I32ConstInstruction) : Nil
      push_constant(IR::RegClass::Int, inst.value.to_u32!.to_u64)
    end

    # Lowers `i64.const` by pushing a 64-bit constant operand.
    private def lower(inst : AST::I64ConstInstruction) : Nil
      push_constant(IR::RegClass::Int, inst.value.to_u64!)
    end

    # Lowers `f32.const` by pushing its IEEE 754 bit pattern.
    private def lower(inst : AST::F32ConstInstruction) : Nil
      push_constant(IR::RegClass::Float, inst.value.unsafe_as(UInt32).to_u64)
    end

    # Lowers `f64.const` by pushing its IEEE 754 bit pattern.
    private def lower(inst : AST::F64ConstInstruction) : Nil
      push_constant(IR::RegClass::Float, inst.value.unsafe_as(UInt64))
    end

    # Lowers `ref.null` by pushing a zero reference constant.
    private def lower(inst : AST::RefNullInstruction) : Nil
      push_constant(IR::RegClass::Int, 0_u64)
    end

    # Lowers `ref.func` into `IR::Op::FunctionRef`.
    private def lower(inst : AST::RefFuncInstruction) : Nil
      emit(IR::Op::FunctionRef, dst: push_int, aux: inst.func_idx.to_i32)
    end

    # Lowers typed `select`.
    private def lower(inst : AST::SelectTypedInstruction) : Nil
      lower_select
    end

    # Lowers `select` into `IR::Op::Select`, folding a preceding comparison if present.
    private def lower_select : Nil
      condition = pop_condition
      b = pop
      a = pop
      left, right = use(a), use(b)
      # The second operand of the comparison takes the place of a label.
      emit(IR::Op::Select, a: left, b: right, c: condition.a, aux: condition.b, code: condition.code,
        imm: condition.imm, flag: condition.inverted, dst: push(a.reg_class))
    end

    # Lowers simple instructions (control, reference predicates, and numeric operations).
    private def lower(inst : AST::SimpleInstruction) : Nil
      case opcode = inst.opcode
      when .nop?         then nil
      when .unreachable? then trap(TrapCode::Unreachable)
      when .drop?        then pop
      when .select?      then lower_select
      when .return?
        emit_return
        stop
      when .throw_ref?
        helper(Helper::ThrowRef, 1)
        trap(TrapCode::Unreachable)
      when .ref_is_null?
        emit_numeric(AST::Opcode::I64Eqz, pop_register, IR::NONE)
      when .ref_eq?
        b = pop_register
        emit_numeric(AST::Opcode::I64Eq, pop_register, b)
      when .ref_as_non_null?
        operand = pop
        register = use(operand)
        emit(IR::Op::TrapUnless, a: register, code: TrapCode::NullReference.value)
        restore(operand, register)
      else
        Numeric.binary?(opcode) ? lower_binary(opcode) : emit_numeric(opcode, pop_register, IR::NONE)
      end
    end

    # Emits `IR::Op::Trap` with *code* and marks following code unreachable.
    private def trap(code : TrapCode) : Nil
      emit(IR::Op::Trap, code: code.value)
      stop
    end

    # Emits `IR::Op::Numeric` for *opcode* pushing its result onto `@stack`.
    private def emit_numeric(opcode : AST::Opcode, a : Int32, b : Int32, imm : UInt64 = 0_u64) : Nil
      dst = push(Numeric.result_class(opcode))
      emit(IR::Op::Numeric, dst: dst, a: a, b: b, imm: imm, code: opcode.value.to_u32)
    end

    # Lowers a binary numeric *opcode*, commuting constants to the right and strength-reducing constant divisions.
    private def lower_binary(opcode : AST::Opcode) : Nil
      b = pop
      a = pop
      if a.constant? && !b.constant? && (commuted = COMMUTED[opcode]?)
        a, b, opcode = b, a, commuted
      end
      left = use(a)
      if b.constant? && b.reg_class.int?
        emit_numeric(opcode, left, IR::IMM, b.low) unless lower_division(opcode, left, b.low)
      else
        emit_numeric(opcode, left, use(b))
      end
    end

    # :section: Memories and tables

    # Lowers scalar linear-memory loads and stores.
    private def lower(inst : AST::MemoryInstruction) : Nil
      memory = inst.memarg.mem_idx.to_i32
      wide = @mod.memories[memory].memory64?
      code = inst.opcode.value.to_u32
      if Numeric.store?(inst.opcode)
        value = pop_register
        emit(IR::Op::Store, a: pop_register, b: value, imm: inst.memarg.offset, aux: memory, code: code, flag: wide)
      else
        address = pop_register
        emit(IR::Op::Load, a: address, dst: push(Numeric.result_class(inst.opcode)), imm: inst.memarg.offset, aux: memory, code: code, flag: wide)
      end
    end

    # Lowers `atomic.fence` into `IR::Op::Fence`.
    private def lower(inst : AST::AtomicFenceInstruction) : Nil
      emit(IR::Op::Fence)
    end

    # Lowers `atomic.pause` into `IR::Op::Pause`.
    private def lower(inst : AST::AtomicPauseInstruction) : Nil
      emit(IR::Op::Pause)
    end

    # Every access is sequentially consistent, which is more than acquire and
    # release ask for.
    private def lower(inst : AST::AtomicObjectInstruction) : Nil
      opcode = inst.object_opcode
      operation = opcode.operation
      storage = atomic_storage(inst)
      if opcode.place.global? && thread_local?(inst.index.to_i32)
        address = thread_local(inst.index.to_i32)
        replacement = operation.cmpxchg? ? pop_register : IR::NONE
        operand = operation.load? ? IR::NONE : pop_register
        return access_cell(opcode, storage, address, operand, replacement)
      end
      # Above all operands, because these are needed after the address.
      above = @top
      replacement = operation.cmpxchg? ? pop_register : IR::NONE
      operand = operation.load? ? IR::NONE : pop_register
      index = opcode.place.array? ? pop_register : IR::NONE
      object = opcode.place.global? ? IR::NONE : pop_register
      operands_start = @top
      @top = above
      address = new_register(IR::RegClass::Int, above)
      reserve(1)
      @top = operands_start
      emit(IR::Op::Address, dst: address, a: object, b: index, code: opcode.place.value.to_u32, aux: storage.value.to_i32,
        imm: opcode.place.struct? ? @mod.struct_layout(inst.index).offsets[inst.field_idx].to_u64 : inst.index.to_u64)
      access_cell(opcode, storage, address, operand, replacement)
    end

    # Emits `IR::Op::CellLoad`, `CellStore`, or `CellModify` on resolved native *address*.
    private def access_cell(opcode : AST::AtomicObjectOpcode, storage : Storage, address : Int32, operand : Int32, replacement : Int32) : Nil
      case opcode.operation
      when .load?
        emit(IR::Op::CellLoad, a: address, dst: push_int, code: storage.value, flag: opcode.signed? == true)
      when .store?
        emit(IR::Op::CellStore, a: address, b: operand, code: storage.value)
      else
        emit(IR::Op::CellModify, a: address, b: operand, c: replacement, dst: push_int, code: opcode.value, aux: storage.value.to_i32)
      end
    end

    # Lowers a `publish` barrier instruction into `IR::Op::Publish`.
    private def lower(inst : AST::PublishInstruction) : Nil
      emit(IR::Op::Publish, flag: true)
    end

    # Lowers wait-queue creation, notification, and wait instructions.
    private def lower(inst : AST::WaitQueueInstruction) : Nil
      case opcode = inst.wait_opcode
      in .waitqueue_new?
        helper(Helper::QueueNew, 0, reference)
        emit(IR::Op::Publish)
      in .waitqueue_notify? then helper(Helper::QueueNotify, 2, {Types::ValueType::I32})
      in .global_wait?      then wait(inst, 3)
      in .table_wait?, .memory_wait32?, .memory_wait64?, .struct_wait?
        wait(inst, 4)
      in .array_wait? then wait(inst, 5)
      end
    end

    # Emits a `Helper::QueueWait` call taking *operands* stack arguments.
    private def wait(inst : AST::WaitQueueInstruction, operands : Int32) : Nil
      helper(Helper::QueueWait, operands, {Types::ValueType::I32}, Helper.pack_wait(inst))
    end

    # How the values are stored that an atomic instruction accesses. Those of
    # globals are as large as their type, rather than as the slot that they have.
    private def atomic_storage(inst : AST::AtomicObjectInstruction) : Storage
      case inst.object_opcode.place
      in .global? then Storage.of(@mod.globals[inst.index].value_type)
      in .table?  then Storage::B64
      in .struct? then Storage.of(@types.section.struct_type(inst.index).fields[inst.field_idx].storage_type)
      in .array?  then @mod.element_storage(inst.index)
      end
    end

    # Lowers atomic linear-memory load, store, RMW, wait, and notify instructions.
    private def lower(inst : AST::AtomicMemInstruction) : Nil
      memory = inst.memarg.mem_idx.to_i32
      offset = inst.memarg.offset
      wide = @mod.memories[memory].memory64?
      opcode = inst.atomic_opcode
      code = opcode.value
      operation = opcode.operation
      case operation
      when .wait?, .notify?
        push_constant(IR::RegClass::Int, offset)
        kind, operands = operation.wait? ? {Helper::MemoryWait, 4} : {Helper::MemoryNotify, 3}
        helper(kind, operands, [Types::ValueType::I32], pack(memory.to_u32, code))
      when .load?
        address = pop_register
        emit(IR::Op::AtomicLoad, a: address, dst: push_int, imm: offset, aux: memory, code: code, flag: wide)
      when .store?
        value = pop_register
        emit(IR::Op::AtomicStore, a: pop_register, b: value, imm: offset, aux: memory, code: code, flag: wide)
      else
        replacement = operation.cmpxchg? ? pop_register : IR::NONE
        operand = pop_register
        address = pop_register
        emit(IR::Op::AtomicModify, a: address, b: operand, c: replacement, dst: push_int, imm: offset, aux: memory, code: code, flag: wide)
      end
    end

    # Lowers `memory.size` and `memory.grow`.
    private def lower(inst : AST::MemorySizeGrowInstruction) : Nil
      if inst.opcode.memory_size?
        emit(IR::Op::MemorySize, dst: push_int, aux: inst.mem_idx.to_i32)
      else
        helper(Helper::MemoryGrow, 1, [Types::ValueType::I64], inst.mem_idx.to_u64)
      end
    end

    # Lowers `memory.init` to `Helper::MemoryInit`.
    private def lower(inst : AST::MemoryInitInstruction) : Nil
      helper(Helper::MemoryInit, 3, imm: pack(inst.mem_idx, inst.data_idx))
    end

    # Lowers `data.drop` to `Helper::DataDrop`.
    private def lower(inst : AST::DataDropInstruction) : Nil
      helper(Helper::DataDrop, 0, imm: inst.data_idx.to_u64)
    end

    # Lowers `memory.copy` to `Helper::MemoryCopy`.
    private def lower(inst : AST::MemoryCopyInstruction) : Nil
      helper(Helper::MemoryCopy, 3, imm: pack(inst.dest_mem, inst.src_mem))
    end

    # Lowers `memory.fill` to `Helper::MemoryFill`.
    private def lower(inst : AST::MemoryFillInstruction) : Nil
      helper(Helper::MemoryFill, 3, imm: inst.mem_idx.to_u64)
    end

    # Lowers `table.get` and `table.set`.
    private def lower(inst : AST::TableInstruction) : Nil
      table = inst.table_idx.to_i32
      if inst.opcode.table_set?
        value = pop_register
        emit(IR::Op::TableSet, a: pop_register, b: value, aux: table)
      else
        index = pop_register
        emit(IR::Op::TableGet, a: index, dst: push_int, aux: table)
      end
    end

    # Lowers `table.init` to `Helper::TableInit`.
    private def lower(inst : AST::TableInitInstruction) : Nil
      helper(Helper::TableInit, 3, imm: pack(inst.table_idx, inst.elem_idx))
    end

    # Lowers `elem.drop` to `Helper::ElemDrop`.
    private def lower(inst : AST::ElemDropInstruction) : Nil
      helper(Helper::ElemDrop, 0, imm: inst.elem_idx.to_u64)
    end

    # Lowers `table.copy` to `Helper::TableCopy`.
    private def lower(inst : AST::TableCopyInstruction) : Nil
      helper(Helper::TableCopy, 3, imm: pack(inst.dest_table, inst.src_table))
    end

    # Lowers `table.grow` to `Helper::TableGrow`.
    private def lower(inst : AST::TableGrowInstruction) : Nil
      helper(Helper::TableGrow, 2, [Types::ValueType::I64], inst.table_idx.to_u64)
    end

    # Lowers `table.size` into `IR::Op::TableSize`.
    private def lower(inst : AST::TableSizeInstruction) : Nil
      emit(IR::Op::TableSize, dst: push_int, aux: inst.table_idx.to_i32)
    end

    # Lowers `table.fill` to `Helper::TableFill`.
    private def lower(inst : AST::TableFillInstruction) : Nil
      helper(Helper::TableFill, 3, imm: inst.table_idx.to_u64)
    end

    # Lowers `0xFC`-prefixed saturating float-to-int truncation instructions.
    private def lower(inst : AST::FcInstruction) : Nil
      # Saturating conversions are the only ones without immediates.
      a = pop_register
      emit(IR::Op::Numeric, a: a, code: Numeric.saturating_code(inst.fc_opcode), dst: push_int)
    end

    # :section: References

    # Lowers GC instructions without type immediates (`array.len`, `i31`, and `any`/`extern` conversions).
    private def lower(inst : AST::GcSimpleInstruction) : Nil
      case inst.gc_opcode
      when .array_len?
        emit(IR::Op::ArraySize, a: pop_register, dst: push_int)
      when .any_convert_extern?, .extern_convert_any?
        # Both hierarchies share one representation.
      when .ref_i31?, .ref_i31_shared?
        value = pop_register
        shifted = new_register(IR::RegClass::Int, @top)
        emit(IR::Op::Numeric, dst: shifted, a: value, b: IR::IMM, imm: 1_u64, code: AST::Opcode::I32Shl.value.to_u32)
        emit(IR::Op::Numeric, dst: push_int, a: shifted, b: IR::IMM, imm: 1_u64, code: AST::Opcode::I32Or.value.to_u32)
      when .i31_get_s?, .i31_get_u?
        value = pop_register
        emit(IR::Op::TrapUnless, a: value, code: TrapCode::NullI31Reference.value)
        shift = inst.gc_opcode.i31_get_s? ? AST::Opcode::I32ShrS : AST::Opcode::I32ShrU
        emit_numeric(shift, value, IR::IMM, 1_u64)
      else
        unsupported(inst)
      end
    end

    # Lowers type-indexed GC instructions (`struct.new*`, `array.new*`, `array.get*`, `array.set`, `array.fill`).
    private def lower(inst : AST::GcTypeInstruction) : Nil
      type = inst.type_idx
      case inst.gc_opcode
      when .struct_new?         then struct_new(type)
      when .struct_new_default? then helper(Helper::StructNew, 0, reference, type.to_u64)
      when .array_new?          then helper(Helper::ArrayNew, 2, reference, type.to_u64)
      when .array_new_default?  then helper(Helper::ArrayNewDefault, 1, reference, type.to_u64)
      when .array_fill?         then helper(Helper::ArrayFill, 4, imm: type.to_u64)
      when .array_set?
        value, index = pop_register, pop_register
        emit(IR::Op::ArraySet, a: pop_register, b: index, c: value, code: @mod.element_storage(type).value)
      when .array_get?, .array_get_s?, .array_get_u?
        index = pop_register
        array = pop_register
        element = @types.section.array_type(type).element
        emit(IR::Op::ArrayGet, a: array, b: index, dst: push(element.unpacked), code: @mod.element_storage(type).value,
          flag: inst.gc_opcode.array_get_s?)
      else
        unsupported(inst)
      end
      publish(type) if inst.gc_opcode.struct_new_default? || inst.gc_opcode.array_new? || inst.gc_opcode.array_new_default?
    end

    # Makes the contents of an object of *type* that was just created visible to
    # every thread that will see a reference to it.
    private def publish(type : UInt32) : Nil
      emit(IR::Op::Publish) if @types.section[type].shared?
    end

    # Returns the single-element result type tuple for helpers returning a GC reference.
    private def reference
      {Types::ValueType::AnyRef}
    end

    # Lowers `struct.new` by allocating via `Helper::StructNew` and populating fields inline.
    private def struct_new(type : UInt32) : Nil
      fields = @types.section.struct_type(type).fields
      layout = @mod.struct_layout(type)
      initialize_object(fields.size) do |i|
        {layout.offsets[i], Storage.of(fields[i].storage_type)}
      end
      helper(Helper::StructNew, 0, reference, type.to_u64)
      finish_object
      publish(type)
    end

    @fields = [] of {Operand, Int32, Storage}

    # Remembers the top *count* operands as the contents of a new object. They
    # stay reserved while it is allocated.
    private def initialize_object(count : Int32, & : Int32 -> {Int32, Storage}) : Nil
      @fields = Array.new(count) do |i|
        offset, storage = yield i
        {@stack[@stack.size - count + i], offset, storage}
      end
    end

    # Stores the remembered operands in the object on top of the stack, and
    # moves it to where the first of them was.
    private def finish_object : Nil
      object = pop.register
      fields = @fields
      fields.each do |operand, offset, storage|
        emit(IR::Op::FieldSet, a: object, b: use(operand), imm: offset.to_u64, code: storage.value)
      end
      fields.size.times { pop }
      emit(IR::Op::Move, dst: push_int, a: object)
    end

    # Lowers `struct.get`, `struct.get_s`, `struct.get_u`, and `struct.set`.
    private def lower(inst : AST::GcStructFieldInstruction) : Nil
      field = @types.section.struct_type(inst.type_idx).fields[inst.field_idx]
      offset = @mod.struct_layout(inst.type_idx).offsets[inst.field_idx].to_u64
      storage = Storage.of(field.storage_type).value
      null = TrapCode::NullStructReference.value.to_i32
      if inst.gc_opcode.struct_set?
        value = pop_register
        emit(IR::Op::FieldSet, a: pop_register, b: value, imm: offset, code: storage, aux: null)
      else
        object = pop_register
        emit(IR::Op::FieldGet, a: object, dst: push(field.unpacked), imm: offset, code: storage, aux: null,
          flag: inst.gc_opcode.struct_get_s?)
      end
    end

    # Lowers `array.new_fixed` by allocating a default array and storing elements inline.
    private def lower(inst : AST::GcArrayNewFixedInstruction) : Nil
      storage = @mod.element_storage(inst.type_idx)
      initialize_object(inst.count.to_i32) do |i|
        {sizeof(Abi::ArrayObject) + i * storage.size, storage}
      end
      push_constant(IR::RegClass::Int, inst.count.to_u64)
      helper(Helper::ArrayNewDefault, 1, reference, inst.type_idx.to_u64)
      finish_object
      publish(inst.type_idx)
    end

    # Lowers segment-based array instructions (`array.new_data`, `array.new_elem`, `array.init_*`).
    private def lower(inst : AST::GcArraySegInstruction) : Nil
      imm = pack(inst.type_idx, inst.seg_idx)
      case inst.gc_opcode
      when .array_new_data?  then helper(Helper::ArrayNewData, 2, reference, imm)
      when .array_new_elem?  then helper(Helper::ArrayNewElem, 2, reference, imm)
      when .array_init_data? then helper(Helper::ArrayInitData, 4, imm: imm)
      when .array_init_elem? then helper(Helper::ArrayInitElem, 4, imm: imm)
      else                        unsupported(inst)
      end
      publish(inst.type_idx) if inst.gc_opcode.array_new_data? || inst.gc_opcode.array_new_elem?
    end

    # Lowers `array.copy` to `Helper::ArrayCopy`.
    private def lower(inst : AST::GcArrayCopyInstruction) : Nil
      helper(Helper::ArrayCopy, 5, imm: @mod.element_storage(inst.dst_type_idx).value.to_u64)
    end

    # Lowers `ref.test*` and `ref.cast*` instructions.
    private def lower(inst : AST::GcRefCastInstruction) : Nil
      if inst.gc_opcode.ref_test? || inst.gc_opcode.ref_test_null?
        value = pop_register
        type_test(value, inst.ref_type, push_int)
      else
        operand = pop
        value = use(operand)
        matches = new_register(IR::RegClass::Int, operand.slot + 1)
        reserve(2)
        @top = operand.slot
        type_test(value, inst.ref_type, matches)
        emit(IR::Op::TrapUnless, a: matches, code: TrapCode::CastFailure.value)
        restore(operand, value)
        guard_top(Condition.new(EQZ, matches, IR::NONE, 0_u64, true))
      end
    end

    # Lowers `br_on_cast` and `br_on_cast_fail` with speculation guards.
    private def lower(inst : AST::GcBrOnCastInstruction) : Nil
      operand = @stack.last
      value = use(operand)
      @stack[-1] = Operand.new(Operand::Kind::Temporary, operand.reg_class, operand.slot, value) if operand.constant?
      matches = new_register(IR::RegClass::Int, @top)
      reserve(1)
      @top -= 1
      type_test(value, inst.target_type, matches)
      passes = Condition.new(EQZ, matches, IR::NONE, 0_u64, true)
      if inst.gc_opcode.br_on_cast?
        conditional_branch(passes, block_at(inst.label_idx), guarded: true)
      else
        conditional_branch(passes.invert, block_at(inst.label_idx))
        guard_top(passes)
      end
    end

    # Emits `IR::Op::TypeTest` checking whether *value* matches *type* into *dst*.
    private def type_test(value : Int32, type : Types::RefType, dst : Int32) : Nil
      kind, index, depth = test_kind(type.heap_type)
      emit(IR::Op::TypeTest, dst: dst, a: value, code: kind.value, aux: index, imm: depth, flag: type.nullable?)
    end

    # Classifies heap *type* into `{TestKind, type_index, subtype_depth}` for `IR::Op::TypeTest`.
    private def test_kind(type : Types::HeapType) : {IR::TestKind, Int32, UInt64}
      if index = type.type_index
        final = @types.section[index].final?
        return {final ? IR::TestKind::Final : IR::TestKind::Concrete, index.to_i32, @types[index].depth.to_u64}
      end
      kind = case type.abstract_type.not_nil!
             in .any?, .func?, .extern?, .exn?, .wait_queue?              then IR::TestKind::All
             in .none?, .no_func?, .no_extern?, .no_exn?, .no_wait_queue? then IR::TestKind::None
             in .i31?                                                     then IR::TestKind::I31
             in .eq?                                                      then IR::TestKind::Eq
             in .struct?                                                  then IR::TestKind::Struct
             in .array?                                                   then IR::TestKind::Array
             end
      {kind, 0, 0_u64}
    end

    # Lowers `throw` to `Helper::Throw` followed by an unreachable trap.
    private def lower(inst : AST::ThrowInstruction) : Nil
      helper(Helper::Throw, @mod.tag_params(inst.tag_idx).size, imm: inst.tag_idx.to_u64)
      trap(TrapCode::Unreachable)
    end

    # :section: Vectors

    # Lowers `v128.const` by pushing a 128-bit constant operand.
    private def lower(inst : AST::SimdConstInstruction) : Nil
      halves = inst.bytes.unsafe_as(StaticArray(UInt64, 2))
      push_constant(IR::RegClass::Vector, halves[0], halves[1])
    end

    # Lowers `i8x16.shuffle` into `IR::Op::Shuffle`.
    private def lower(inst : AST::SimdShuffleInstruction) : Nil
      b, a = pop_register, pop_register
      lanes = inst.lanes.unsafe_as(StaticArray(UInt64, 2))
      emit(IR::Op::Shuffle, a: a, b: b, imm: lanes[0], imm2: lanes[1], dst: push(IR::RegClass::Vector))
    end

    # Lowers a SIMD instruction without a lane immediate.
    private def lower(inst : AST::SimdInstruction) : Nil
      lower_vector(inst.simd_opcode, 0)
    end

    # Lowers a SIMD instruction with an immediate lane index.
    private def lower(inst : AST::SimdLaneInstruction) : Nil
      lower_vector(inst.simd_opcode, inst.lane.to_i32)
    end

    # Pops operands according to `Vector.shape(opcode)` and emits `IR::Op::Vector`.
    private def lower_vector(opcode : AST::SimdOpcode, lane : Int32) : Nil
      shape = Vector.shape(opcode)
      c = shape.operands > 2 ? pop_register : IR::NONE
      b = shape.operands > 1 ? pop_register : IR::NONE
      a = pop_register
      emit(IR::Op::Vector, a: a, b: b, c: c, code: opcode.value, aux: lane, dst: push(shape.result))
    end

    # Lowers SIMD vector linear-memory loads and stores.
    private def lower(inst : AST::SimdMemInstruction) : Nil
      memory = inst.memarg.mem_idx.to_i32
      wide = @mod.memories[memory].memory64?
      code = Vector::ACCESS + inst.simd_opcode.value
      if inst.simd_opcode.v128_store?
        value = pop_register
        emit(IR::Op::Store, a: pop_register, b: value, imm: inst.memarg.offset, aux: memory, code: code, flag: wide)
      else
        address = pop_register
        emit(IR::Op::Load, a: address, dst: push(IR::RegClass::Vector), imm: inst.memarg.offset, aux: memory, code: code, flag: wide)
      end
    end

    # Lowers `v128.load*_lane` and `v128.store*_lane`.
    private def lower(inst : AST::SimdMemLaneInstruction) : Nil
      memory = inst.memarg.mem_idx.to_i32
      wide = @mod.memories[memory].memory64?
      code = inst.simd_opcode.value
      lane = inst.lane.to_u64
      vector = pop_register
      address = pop_register
      if Vector.store?(inst.simd_opcode)
        emit(IR::Op::StoreLane, a: address, b: vector, imm: inst.memarg.offset, imm2: lane, aux: memory, code: code, flag: wide)
      else
        emit(IR::Op::LoadLane, a: address, b: vector, imm: inst.memarg.offset, imm2: lane, aux: memory, code: code, flag: wide,
          dst: push(IR::RegClass::Vector))
      end
    end

    # Fallback overload rejecting any unrecognized AST instruction.
    private def lower(inst : AST::Instruction) : Nil
      unsupported(inst)
    end

    # Raises `Error::ValidationError` for an unexpected instruction *inst*.
    private def unsupported(inst : AST::Instruction) : NoReturn
      raise Error::ValidationError.new("Unexpected instruction #{inst.name}")
    end
  end
end
