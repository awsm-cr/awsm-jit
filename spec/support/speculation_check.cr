require "./machine_code"

# Follows values through the machine code of a function without loops, and finds
# memory accesses and jumps that a processor could make with an address that a
# check rejects, because it guessed the outcome of the check.
class SpeculationCheck
  # Registers with a fixed role, those with the frame and the memory, the one
  # with the function to call, and that with the context.
  private AARCH64 = {[Awsm::JIT::CodeGen::AArch64::CONTEXT, Awsm::JIT::CodeGen::AArch64::INSTANCE, Awsm::JIT::CodeGen::AArch64::FRAME, Awsm::JIT::CodeGen::AArch64::MEMORY, Awsm::JIT::CodeGen::AArch64::MEMORY_SIZE, 29_u32, 31_u32], Awsm::JIT::CodeGen::AArch64::FRAME, Awsm::JIT::CodeGen::AArch64::MEMORY, 16_u32, Awsm::JIT::CodeGen::AArch64::CONTEXT}
  private X86_64  = {[Awsm::JIT::CodeGen::X86_64::CONTEXT, Awsm::JIT::CodeGen::X86_64::INSTANCE, Awsm::JIT::CodeGen::X86_64::FRAME, Awsm::JIT::CodeGen::X86_64::MEMORY, 4_u32, 5_u32], Awsm::JIT::CodeGen::X86_64::FRAME, Awsm::JIT::CodeGen::X86_64::MEMORY, 10_u32, Awsm::JIT::CodeGen::X86_64::CONTEXT}

  # What is known about a register, from the most to the least trusted.
  enum Origin
    # A constant, or found from the instance or context.
    Fixed
    # Harmless whatever branches were guessed.
    Guarded
    # Read from where a guarded address points.
    Vouched
    # Any other operand, or something read from one that is a reference.
    Value
    # Computed from such.
    Computed

    def safe? : Bool
      self <= Guarded
    end
  end

  # What is wrong, by the number of the instruction.
  getter problems = [] of String
  # Jumps after which nothing stops a processor that runs on, by their number.
  getter unstopped = [] of Int32
  # Accesses at addresses that needed a guard and have one.
  getter guarded = 0
  # Indirect jumps and calls in the same position.
  getter jumps = 0
  # Conditional branches.
  getter branches = 0
  # What is known about the function that a tail call gives to a stub.
  getter passed : Origin?

  @fixed : Array(Int32)
  @frame : Int32
  @memory : Int32
  @function : Int32
  @context : Int32
  @registers = Array(Origin).new(32, Origin::Value)
  @slots = {} of Int64 => Origin
  @position = 0
  # States at branches, by their target.
  @arriving = {} of Int32 => Array({Array(Origin), Hash(Int64, Origin)})
  # Whether the next instruction follows the last.
  @reachable = true
  @table : Bool
  # Condition of the last branch, if the flags are still the same.
  @branch : Int32?
  @compared = false
  @unprotected_end = false

  # Checks *code*. If *references* is false, reading through one also needs a
  # guard. *table* tells that data follows the first indirect jump.
  def initialize(code : Bytes, architecture : Awsm::JIT::Architecture, @references = true, @table = false)
    fixed, frame, memory, function, context = architecture.a_arch64? ? AARCH64 : X86_64
    @fixed = fixed.map(&.to_i32)
    @frame, @memory, @function, @context = frame.to_i32, memory.to_i32, function.to_i32, context.to_i32
    forget
    decoder = architecture.a_arch64? ? AArch64Decoder.new(code) : X86Decoder.new(code)
    decoder.each do |inst, offset|
      arrive(offset)
      if @unprotected_end && !inst.kind.barrier?
        @unstopped << @position - 1
        break if @table
      end
      @unprotected_end = false
      follow(inst)
      @position += 1
      # Only the barrier still matters.
      break if @table && inst.kind.barrier?
    end
  end

  # Combines what is known here with what is where branches to here are.
  private def arrive(offset : Int32) : Nil
    return unless states = @arriving.delete(offset)
    states << {@registers.dup, @slots} if @reachable
    @registers = Array.new(32) { |register| states.max_of { |registers, _| registers[register] } }
    # Slots that are not in both have some value.
    @slots = states.map(&.[1]).reduce do |a, b|
      a.compact_map { |slot, origin| b[slot]?.try { |other| {slot, Math.max(origin, other)} } }.to_h
    end
    @reachable = true
    @branch = nil
    @compared = false
  end

  # Remembers what is known for the code at *offset*. Loops are not followed.
  private def leave(offset : Int32) : Nil
    (@arriving[offset] ||= [] of {Array(Origin), Hash(Int64, Origin)}) << {@registers.dup, @slots.dup}
  end

  private def problem(text : String) : Nil
    @problems << "#{@position}: #{text}"
  end

  # After a call, or where code only starts through a jump.
  private def forget : Nil
    @registers.fill(Origin::Value)
    @fixed.each { |register| @registers[register] = Origin::Fixed }
    @branch = nil
    @compared = false
  end

  private def origin(register : Int32) : Origin
    @registers[register]
  end

  private def set(register : Int32, origin : Origin) : Nil
    @registers[register] = origin unless register < 0 || @fixed.includes?(register)
  end

  private def follow(inst : MachineInstruction) : Nil
    case inst.kind
    in .constant? then set(inst.dst, Origin::Fixed)
    in .move?     then set(inst.dst, origin(inst.sources[0]))
    in .select?   then set(inst.dst, select_origin(inst))
    in .compute?  then set(inst.dst, compute(inst)); set(inst.second_dst, Origin::Value)
    in .access?
      loaded = access(inst)
      set(inst.dst, inst.sources.empty? ? loaded : Origin::Computed)
      set(inst.second_dst, loaded)
    in .branch?
      # Compares with zero are not used for checks.
      @branch = inst.condition >= 0 ? inst.condition : nil
      @compared = false
      leave(inst.target)
      @branches += 1
    in .jump_indirect?, .call_indirect?
      target = inst.through_memory? ? access(inst) : origin(inst.base)
      @jumps += 1 if target.guarded? || target.vouched?
      problem("jumps to an address from an unguarded one") unless target.safe? || target.vouched?
      @unprotected_end = inst.kind.jump_indirect?
      @reachable = inst.kind.call_indirect?
      @passed ||= origin(@function) if target.fixed? && !@reachable
      forget
    in .return?
      @unprotected_end = true
      @reachable = false
      forget
    in .jump?
      leave(inst.target)
      @reachable = false
      forget
    in .call? then forget
    in .barrier?, .other?
    end
    if inst.sets_flags?
      @branch = nil
      @compared = true
    end
  end

  private def compute(inst : MachineInstruction) : Origin
    worst = inst.sources.max_of? { |source| origin(source) } || Origin::Value
    # An entry of a table is relative to it.
    return Origin::Vouched if @table && worst.vouched?
    worst.safe? ? worst : Origin::Computed
  end

  # Whether the condition is what decided the last branch, or decides itself.
  private def select_origin(inst : MachineInstruction) : Origin
    a, b = inst.sources.map { |source| origin(source) }
    return Math.max(a, b) if a.safe? && b.safe?
    # One is what replaces the other when a check fails.
    return Origin::Computed unless a.fixed? || b.fixed?
    kept = b.fixed? ? inst.condition : inst.condition ^ 1
    effective = (branch = @branch) ? kept == branch ^ 1 : @compared
    effective ? Origin::Guarded : Origin::Computed
  end

  # Checks an address, and tells what is there.
  private def access(inst : MachineInstruction) : Origin
    if inst.base < 0
      return Origin::Fixed if inst.index < 0
      problem("reads at an unguarded index") unless origin(inst.index).safe?
      return Origin::Value
    end
    if inst.base == @frame && inst.index < 0
      @slots[inst.offset] = origin(inst.stored) if inst.stored >= 0
      return @slots.fetch(inst.offset, Origin::Value)
    end
    # The one thing there that a check has to follow.
    return Origin::Value if inst.base == @context && inst.offset == offsetof(Awsm::JIT::Abi::Context, @exception)
    base = origin(inst.base)
    index = inst.index < 0 ? Origin::Fixed : origin(inst.index)
    if !index.safe?
      problem("uses an unguarded index")
    elsif base.computed? || (base.value? && !@references)
      problem("uses an unguarded address")
    elsif base.guarded? || index.guarded?
      @guarded += 1
      return Origin::Vouched
    elsif base.fixed? && inst.base != @memory
      return Origin::Fixed
    end
    Origin::Value
  end
end
