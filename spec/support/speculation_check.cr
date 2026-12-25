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

  # What is known about the number in a register: that it is in a range, counted
  # from the base of a memory with 32-bit addresses if *memory*, or that it is the
  # address of what the instance knows about such a memory.
  record Place, low : Int64, high : Int64, memory = false, description = false do
    # Any 32-bit value.
    def self.narrow : Place
      new(0, UInt32::MAX.to_i64)
    end

    def self.base : Place
      new(0, 0, memory: true)
    end

    # nil if nothing is known about the sum, or if it is not in a memory.
    def +(other : Place) : Place?
      return if description || other.description || (memory && other.memory)
      low, high = @low &+ other.low, @high &+ other.high
      Place.new(low, high, memory || other.memory) if {low, high}.all? { |bound| bound.abs < LIMIT }
    end

    # Far from any overflow.
    LIMIT = 1_i64 << 40

    # Whether *size* bytes from wherever this is belong to the memory, accessible
    # or not.
    def reserved?(size : Int32) : Bool
      memory && low >= 0 && high + size <= Awsm::JIT::RESERVED_MEMORY
    end
  end

  # What is wrong, by the number of the instruction.
  getter problems = [] of String
  # Jumps after which nothing stops a processor that runs on, by their number.
  getter unstopped = [] of Int32
  # Accesses at addresses that needed a guard and have one.
  getter guarded = 0
  # Accesses that a memory with 32-bit addresses has reserved address space for.
  getter reserved = 0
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
  # Known until the next branch that leads here.
  @places = Array(Place?).new(32, nil)
  # Where the instance has the addresses of its 32-bit memories.
  @memories = [] of Int64
  @instance : Int32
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
  # Whether the first memory has 32-bit addresses.
  @first_reserved : Bool

  # Checks *code*. If *references* is false, reading through one also needs a
  # guard. *table* tells that data follows the first indirect jump. The memories of
  # *mod* with 32-bit addresses need no guards where they reserve address space.
  def initialize(code : Bytes, architecture : Awsm::JIT::Architecture, @references = true, @table = false, mod : Awsm::JIT::ModuleInfo? = nil)
    fixed, frame, memory, function, context = architecture.a_arch64? ? AARCH64 : X86_64
    @instance = fixed[1].to_i32
    mod.try &.memories.each_with_index { |type, i| @memories << mod.layout.memories.to_i64 + 8 * i unless type.memory64? }
    @first_reserved = !mod.nil? && @memories.first? == mod.layout.memories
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
    forget_places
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
    forget_places
    @branch = nil
    @compared = false
  end

  private def forget_places : Nil
    @places.fill(nil)
    @places[@memory] = Place.base if @first_reserved
  end

  # The place of what *inst* writes to its first register.
  private def place(inst : MachineInstruction) : Place?
    addend = inst.addend
    case inst.kind
    when .move?
      inst.narrow? ? Place.narrow : @places[inst.sources[0]]
    when .constant?
      return unless addend
      if inst.keeps != 0
        return unless (old = @places[inst.dst]) && old.low == old.high && !old.memory && !old.description
        addend |= (old.low.to_u64! & inst.keeps).to_i64!
      end
      Place.new(addend, addend)
    when .compute?
      return unless addend
      place_of_sum(inst.sources, inst.narrow?, addend)
    when .access?
      return unless inst.index < 0 && inst.sources.empty?
      if inst.base == @instance
        Place.new(0, 0, description: true) if inst.offset.in?(@memories)
      elsif inst.offset == offsetof(Awsm::JIT::Abi::Memory, @base) && inst.base >= 0 && @places[inst.base].try(&.description)
        Place.base
      end
    end
  end

  # If *narrow*, only the low half of the last register counts.
  private def place_of_sum(registers : Array(Int32), narrow : Bool, addend : Int64) : Place?
    return if addend.abs >= Place::LIMIT
    registers.each_with_index.reduce(Place.new(addend, addend).as(Place?)) do |sum, (register, i)|
      term = narrow && i == registers.size - 1 ? Place.narrow : @places[register]
      sum && term ? sum + term : nil
    end
  end

  # Whether an access can only reach what its memory has reserved.
  private def reserved?(inst : MachineInstruction) : Bool
    return false if inst.scale != 1 || inst.base < 0
    place_of_sum([inst.base, inst.index].reject(-1), inst.narrow?, inst.offset).try(&.reserved?(inst.size)) || false
  end

  private def origin(register : Int32) : Origin
    @registers[register]
  end

  private def set(register : Int32, origin : Origin) : Nil
    @registers[register] = origin unless register < 0 || @fixed.includes?(register)
  end

  private def follow(inst : MachineInstruction) : Nil
    place = place(inst)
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
    {inst.dst, inst.second_dst}.each { |register| @places[register] = nil unless register < 0 || @fixed.includes?(register) }
    @places[inst.dst] = place unless inst.dst < 0 || @fixed.includes?(inst.dst)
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
    if reserved?(inst)
      @reserved += 1
      return Origin::Value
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
