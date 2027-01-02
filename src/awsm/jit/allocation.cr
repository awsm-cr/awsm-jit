require "./ir"

module Awsm::JIT
  # :nodoc:
  # A fixed-size set of small integers.
  struct BitSet
    @words : Slice(UInt64)

    # Creates an empty bit set capable of holding integers in `0...size`.
    def initialize(size : Int32)
      @words = Slice(UInt64).new((size + 63) // 64, 0_u64)
    end

    # Returns whether *n* is a member of this set.
    def includes?(n : Int32) : Bool
      @words[n >> 6].bit(n & 63) == 1
    end

    # Adds *n* to this set.
    def add(n : Int32) : Nil
      @words[n >> 6] |= 1_u64 << (n & 63)
    end

    # Removes *n* from this set.
    def delete(n : Int32) : Nil
      @words[n >> 6] &= ~(1_u64 << (n & 63))
    end

    # Adds all numbers from *first* to *last*.
    def add(first : Int32, last : Int32) : Nil
      each_mask(first, last) { |i, mask| @words[i] |= mask }
    end

    # Whether it has a number from *first* to *last*.
    def any?(first : Int32, last : Int32) : Bool
      each_mask(first, last) { |i, mask| return true if @words[i] & mask != 0 }
      false
    end

    # Yields each word index and bit mask covering the inclusive range `first..last`.
    private def each_mask(first : Int32, last : Int32, & : Int32, UInt64 ->) : Nil
      (first >> 6).upto(last >> 6) do |i|
        mask = UInt64::MAX
        mask &= UInt64::MAX << (first & 63) if i == first >> 6
        mask &= UInt64::MAX >> (63 - (last & 63)) if i == last >> 6
        yield i, mask
      end
    end

    # Yields each integer present in this set in ascending order.
    def each(& : Int32 ->) : Nil
      @words.each_with_index do |word, i|
        while word != 0
          yield i * 64 + word.trailing_zeros_count.to_i32
          word &= word &- 1
        end
      end
    end

    # How many words there are to look at.
    def words : Int32
      @words.size
    end

    # Becomes a copy of *other*, which has the same size.
    def replace(other : BitSet) : self
      @words.copy_from(other.@words)
      self
    end

    # Adds the members of *other*.
    def merge(other : BitSet) : Nil
      @words.each_with_index { |word, i| @words[i] = word | other.@words[i] }
    end

    # Adds the members of *other* that are not in *except*, and returns whether
    # there were any new ones.
    def merge(other : BitSet, except : BitSet) : Bool
      changed = false
      @words.each_with_index do |word, i|
        merged = word | (other.@words[i] & ~except.@words[i])
        next if merged == word
        @words[i] = merged
        changed = true
      end
      changed
    end
  end

  # :nodoc:
  # Assigns machine registers to the values of a function.
  #
  # A value keeps one location for its whole life: a register, or its slot. Those
  # that are used most for the time they take up a register choose first, and
  # several can share one if they are never needed at the same time. A value that
  # lives across a call is written to its slot before and read back after, so it
  # only gets a register if its uses outweigh that.
  class Allocation
    # A time during which a value is needed, both ends included. Instruction *i*
    # reads at `2 * i + 2` and writes at `2 * i + 3`; before that, parameters
    # and locals get their first value at 1.
    private record Segment, first : Int32, last : Int32, following : Int32

    # How much a value is used, for how long it is needed, and what it costs to
    # save and restore it.
    private struct Demand
      # The earliest of its segments, or -1.
      property segment = -1
      # Total length across all live segments of this value.
      property length = 0_i64
      # Net benefit of keeping this value in a register (uses minus spill cost).
      property weight = 0_i64

      # What a register saves in relation to how long it is taken.
      def density : Float64
        @weight / @length
      end
    end

    # What the code generator has to say about an instruction.
    enum Constraint
      None
      # The result may be written before all operands are read.
      EarlyResult
      # Registers do not survive.
      Clobbers
    end

    # Bits for the values that are live between blocks. Functions that need more
    # keep all values in slots.
    private MAX_BITS = 256_i64 * 1024 * 1024

    # Base step budget for dataflow liveness analysis before falling back to slots.
    private MAX_STEPS = 1_000_000_i64
    # Additional step budget granted per IR instruction.
    private STEPS_PER_INSTRUCTION = 500_i64
    # Steps that take about as long as a unit of `Work`.
    private STEPS_PER_WORK = 128_i64

    # Raised when finding a register for every value would take too long.
    private class TooComplex < Exception
    end

    # Register of each value, or -1.
    getter assigned : Array(Int32)
    # For each instruction that registers do not survive, or may not survive in
    # the case of `IR::Op::Charge`, the values with a register that are still
    # needed after it.
    getter across = {} of Int32 => Array(Int32)
    # Locals whose initial value matters.
    getter initial_locals : BitSet

    # Keeps every value in its slot.
    def self.slots_only(function : IR::Function) : Allocation
      new(function)
    end

    # Yields each instruction for its constraint, and the machine registers for
    # integers that it uses for itself, as a set of bits. With *tied*, results
    # prefer the register of the first operand.
    def self.allocate(function : IR::Function, int_registers : Array(UInt32), float_registers : Array(UInt32), tied : Bool,
                      & : IR::Inst -> {Constraint, UInt32}) : Allocation
      allocation = new(function)
      constraints = Array(Constraint).new(function.insts.size)
      taken = [] of {Int32, UInt32}
      function.insts.each_with_index do |inst, i|
        constraint, registers = yield inst
        constraints << constraint
        taken << {i, registers} if registers != 0
      end
      allocation.allocate(int_registers, float_registers, constraints, taken, tied)
      allocation
    rescue TooComplex
      slots_only(function)
    end

    # A basic block in the control-flow graph of an `IR::Function`.
    private class Block
      # Index of the first instruction in this block.
      getter first : Int32
      # Index of the last instruction in this block.
      property last = 0
      # Blocks that may run next, including `handlers`.
      getter successors = [] of Int32
      # Exception handlers that any instruction of the block may go to.
      getter handlers = [] of Int32

      # Creates a basic block beginning at instruction index *first*.
      def initialize(@first)
      end
    end

    @demands : Array(Demand)
    @segments = [] of Segment
    # Reused for what is live at the end of a block with several successors.
    @after = BitSet.new(0)
    # Steps left.
    @steps : Int64
    # Steps that `Work` does not know about yet.
    @uncounted = 0_i64

    # Initializes an allocation for *function* with all values initially in slots.
    protected def initialize(@function : IR::Function)
      @assigned = Array.new(@function.registers.size, -1)
      @demands = Array.new(@function.registers.size) { Demand.new }
      @initial_locals = BitSet.new(@function.local_count)
      @function.local_count.times { |local| @initial_locals.add(local) }
      # Position of each value among those live between blocks.
      @global = [] of Int32
      @pinned = BitSet.new(@function.registers.size)
      @work = Work.current?
      @steps = MAX_STEPS + STEPS_PER_INSTRUCTION * @function.insts.size
    end

    # Consumes *count* analysis steps, raising `TooComplex` if the budget runs out.
    private def spend_steps(count : Int) : Nil
      raise TooComplex.new if (@steps -= count) < 0
      return unless work = @work
      @uncounted += count
      return if @uncounted < STEPS_PER_WORK
      work.spend(@uncounted // STEPS_PER_WORK)
      @uncounted %= STEPS_PER_WORK
    end

    # Runs liveness analysis, live-range construction, and greedy register assignment.
    protected def allocate(int_registers, float_registers, constraints : Array(Constraint), taken : Array({Int32, UInt32}), tied : Bool) : Nil
      # The passes below take a constant number of looks at every instruction.
      @work.try(&.spend(2_i64 * @function.insts.size))
      blocks = find_blocks
      return unless live_in = find_live_values(blocks)
      weights = instruction_weights
      # Cost of the calls before each instruction.
      calls = Array(Int64).new(weights.size + 1, 0_i64)
      weights.each_with_index do |weight, i|
        calls[i + 1] = calls[i] + (constraints[i].clobbers? ? 2_i64 * weight : 0_i64)
      end
      find_segments(blocks, live_in, weights, constraints, calls)
      hints = move_hints
      add_operand_hints(hints) if tied
      assign(int_registers, float_registers, hints, taken)
      find_values_across(blocks, live_in, constraints)
    end

    # Populates `#across` with the register-allocated values live across each clobbering
    # or `IR::Op::Charge` instruction.
    private def find_values_across(blocks, live_in, constraints) : Nil
      insts = @function.insts
      live = [] of Int32
      add = ->(register : Int32) { live << register if @assigned[register] >= 0 && !live.includes?(register) }
      blocks.each do |block|
        live.clear
        each_live_after(block, live_in) { |n| add.call(@global[n]) }
        block.last.downto(block.first) do |i|
          inst = insts[i]
          live.delete(inst.dst) if inst.dst >= 0
          @across[i] = live.dup if constraints[i].clobbers? || inst.op.charge?
          inst.each_use { |register| add.call(register) }
        end
      end
    end

    # Returns whether *inst* terminates a basic block.
    private def ends_block?(inst : IR::Inst) : Bool
      case inst.op
      when .jump?, .branch_compare?, .branch_table?, .return?, .trap?
        true
      else
        false
      end
    end

    # Partitions the function's instructions into basic blocks and wires successor
    # and exception-handler edges.
    private def find_blocks : Array(Block)
      insts = @function.insts
      blocks = [] of Block
      label_blocks = Array.new(@function.label_count, -1)
      fresh = true
      insts.each_with_index do |inst, i|
        starts = inst.op.label? || inst.op.catch?
        if fresh || starts
          blocks.last.last = i - 1 unless blocks.empty?
          blocks << Block.new(i)
          fresh = false
        end
        label_blocks[inst.aux] = blocks.size - 1 if starts
        fresh = ends_block?(inst)
      end
      blocks.last.last = insts.size - 1

      handlers = handlers_by_position
      blocks.each_with_index do |block, b|
        inst = insts[block.last]
        case inst.op
        when .jump?         then block.successors << label_blocks[inst.aux]
        when .branch_table? then @function.tables[inst.aux].uniq.each { |label| block.successors << label_blocks[label] }
        when .return?, .trap?
        when .branch_compare?
          block.successors << label_blocks[inst.aux] << b + 1
        else
          block.successors << b + 1 if b + 1 < blocks.size
        end
        next unless handlers
        previous = -1
        (block.first..block.last).each do |i|
          label = handlers[insts[i].position]
          next if label == previous || label < 0
          previous = label
          block.successors << label_blocks[label]
          block.handlers << label_blocks[label]
        end
      end
      blocks
    end

    # Label of the innermost handler for each instruction position.
    private def handlers_by_position : Array(Int32)?
      return if @function.handlers.empty?
      size = @function.insts.max_of(&.position) + 1
      labels = Array.new(size, -1)
      # The next position without a label. Skipping what inner handlers cover
      # keeps deep nesting from taking quadratic time.
      following = Array.new(size + 1, &.itself)
      @function.handlers.each do |handler|
        to = Math.min(handler.to, size.to_u32).to_i32
        i = unlabeled(following, Math.min(handler.from, size.to_u32).to_i32)
        while i < to
          labels[i] = handler.label
          following[i] = i + 1
          i = unlabeled(following, i + 1)
        end
      end
      labels
    end

    # Follows the links from *i* to the end, and shortens them.
    private def unlabeled(following : Array(Int32), i : Int32) : Int32
      until following[i] == i
        following[i] = following[following[i]]
        i = following[i]
      end
      i
    end

    # Finds the values live at the start of each block, or nil if there are too
    # many to track.
    private def find_live_values(blocks : Array(Block)) : Array(BitSet)?
      insts = @function.insts
      seen_in = Array.new(@function.registers.size, -1)
      number = Array.new(@function.registers.size, -1)
      blocks.each_with_index do |block, b|
        (block.first..block.last).each do |i|
          insts[i].each_use do |register|
            next if seen_in[register] == b || number[register] >= 0
            number[register] = @global.size
            @global << register
          end
          seen_in[insts[i].dst] = b if insts[i].dst >= 0
        end
      end
      width = @global.size
      return if width.to_i64 * blocks.size > MAX_BITS

      @after = BitSet.new(width)
      spend_steps(blocks.size.to_i64 * @after.words)
      defined = Array.new(blocks.size) { BitSet.new(width) }
      live_in = Array.new(blocks.size) { BitSet.new(width) }
      blocks.each_with_index do |block, b|
        (block.first..block.last).each do |i|
          insts[i].each_use do |register|
            n = number[register]
            live_in[b].add(n) if n >= 0 && !defined[b].includes?(n)
          end
          dst = insts[i].dst
          defined[b].add(number[dst]) if dst >= 0 && number[dst] >= 0
        end
      end
      propagate(blocks, live_in, defined)

      @function.local_count.times { |i| @initial_locals.delete(i) unless number[i] >= 0 && live_in[0].includes?(number[i]) }
      blocks.each_with_index do |block, b|
        next unless insts[block.first].op.catch?
        live_in[b].each { |n| @pinned.add(@global[n]) }
      end
      live_in
    end

    # Runs backward worklist dataflow propagation to compute `live_in` sets for *blocks*.
    private def propagate(blocks, live_in, defined) : Nil
      predecessors = Array.new(blocks.size) { [] of Int32 }
      throwers = Array.new(blocks.size) { [] of Int32 }
      nothing = BitSet.new(@global.size)
      blocks.each_with_index do |block, b|
        block.successors.each { |s| predecessors[s] << b }
        block.handlers.each { |handler| throwers[handler] << b }
      end
      pending = (0...blocks.size).to_a
      queued = Array.new(blocks.size, true)
      while b = pending.pop?
        queued[b] = false
        spend_steps((predecessors[b].size.to_i64 + throwers[b].size) * live_in[b].words)
        predecessors[b].each { |p| enqueue(p, pending, queued) if live_in[p].merge(live_in[b], except: defined[p]) }
        # An exception may be thrown before the block defines anything, so what
        # the handler reads has to be there from the start.
        throwers[b].each { |p| enqueue(p, pending, queued) if live_in[p].merge(live_in[b], except: nothing) }
      end
    end

    # Adds *block* to the *pending* worklist if it is not already queued.
    private def enqueue(block : Int32, pending : Array(Int32), queued : Array(Bool)) : Nil
      return if queued[block]
      queued[block] = true
      pending << block
    end

    # Weight of each instruction: eight times more for every enclosing loop.
    private def instruction_weights : Array(Int64)
      insts = @function.insts
      labels = Array.new(@function.label_count, Int32::MAX)
      change = Array.new(insts.size + 1, 0)
      ends = {} of Int32 => Int32
      insts.each_with_index do |inst, i|
        case inst.op
        when .label? then labels[inst.aux] = i
        when .jump?, .branch_compare?
          ends[inst.aux] = i if labels[inst.aux] < i
        when .branch_table?
          @function.tables[inst.aux].each { |label| ends[label] = i if labels[label] < i }
        end
      end
      ends.each do |label, last|
        change[labels[label]] += 1
        change[last + 1] -= 1
      end
      depth = 0
      Array.new(insts.size) do |i|
        depth += change[i]
        1_i64 << (3 * Math.min(depth, 10))
      end
    end

    # Finds out when each value is needed, from the last instruction to the first.
    private def find_segments(blocks, live_in, weights, constraints, calls) : Nil
      insts = @function.insts
      # Until when each value is needed, or -1.
      ends = Array.new(@function.registers.size, -1)
      (blocks.size - 1).downto(0) do |b|
        block = blocks[b]
        each_live_after(block, live_in) { |n| ends[@global[n]] = 2 * block.last + 3 }
        block.last.downto(block.first) do |i|
          inst = insts[i]
          dst = inst.dst
          if dst >= 0
            at = 2 * i + 3
            add_segment(dst, at, ends[dst] < 0 ? at : ends[dst], calls)
            ends[dst] = -1
            add_weight(dst, weights[i])
          end
          read = constraints[i].early_result? ? 2 * i + 3 : 2 * i + 2
          inst.each_use do |register|
            ends[register] = read if ends[register] < 0
            add_weight(register, weights[i])
          end
        end
        spend_steps(live_in[b].words)
        live_in[b].each do |n|
          register = @global[n]
          add_segment(register, 2 * block.first + 2, ends[register], calls) if ends[register] >= 0
          ends[register] = -1
        end
      end
      @function.local_count.times { |i| add_segment(i, 1, 1, calls) if @initial_locals.includes?(i) }
    end

    # Adds *weight* to the demand score of virtual *register*.
    private def add_weight(register : Int32, weight : Int64) : Nil
      demand = @demands.unsafe_fetch(register)
      demand.weight += weight
      @demands.unsafe_put(register, demand)
    end

    # Prepends or merges the live range `first..last` for *register*, deducting
    # the spill cost of any clobbering *calls* it spans.
    private def add_segment(register : Int32, first : Int32, last : Int32, calls) : Nil
      demand = @demands.unsafe_fetch(register)
      demand.length += last - first + 1
      # Of the calls that it lives across, those until `last` minus those before `first`.
      from, to = (first - 1) // 2, (last - 1) // 2
      demand.weight -= calls[to] - calls[from] if to > from
      following = demand.segment
      if following >= 0 && @segments[following].first == last + 1
        @segments[following] = @segments[following].copy_with(first: first)
      else
        demand.segment = @segments.size
        @segments << Segment.new(first, last, following)
      end
      @demands.unsafe_put(register, demand)
    end

    # Yields the positions in `@global` of what is live when *block* ends, each once.
    private def each_live_after(block : Block, live_in : Array(BitSet), & : Int32 ->) : Nil
      return if block.successors.empty?
      after = live_in[block.successors[0]]
      spend_steps((block.successors.size.to_i64 + 1) * after.words)
      if block.successors.size > 1
        after = @after.replace(after)
        block.successors.each(start: 1, count: block.successors.size - 1) { |s| after.merge(live_in[s]) }
      end
      count = 0
      after.each do |n|
        count += 1
        yield n
      end
      spend_steps(count)
    end

    # Pairs of values that would like the same register, to elide moves.
    private def move_hints : Array(Int32)
      hints = Array.new(@function.registers.size, -1)
      @function.insts.each do |inst|
        next unless inst.op.move?
        hints[inst.dst] = inst.a if hints[inst.dst] < 0
        hints[inst.a] = inst.dst if hints[inst.a] < 0
      end
      hints
    end

    # On processors whose instructions overwrite an operand, a result that shares
    # its register needs no move.
    private def add_operand_hints(hints : Array(Int32)) : Nil
      @function.insts.each do |inst|
        next unless inst.op.numeric? || inst.op.select?
        operand = inst.op.select? ? inst.b : inst.a
        hints[inst.dst] = operand if hints[inst.dst] < 0 && operand >= 0
      end
    end

    # Greedily assigns machine registers from *int_registers* and *float_registers*
    # in descending order of demand density, respecting *hints* and *taken* registers.
    private def assign(int_registers, float_registers, hints, taken) : Nil
      size = 2 * @function.insts.size + 4
      busy = {int_registers, float_registers}.map { |registers| registers.map { BitSet.new(size) } }
      spend_steps((int_registers.size.to_i64 + float_registers.size) * (size // 64))
      taken.each do |i, registers|
        int_registers.each_with_index do |machine, n|
          next if registers.bit(machine) == 0
          busy[0][n].add(2 * i + 2)
          busy[0][n].add(2 * i + 3)
        end
      end

      candidates = (0...@function.registers.size).select do |register|
        @demands[register].weight > 0 && @demands[register].segment >= 0 && !@pinned.includes?(register)
      end
      candidates.sort_by! { |register| {-@demands[register].density, register} }
      candidates.each do |register|
        pool = @function.registers[register].reg_class.fp? ? 1 : 0
        machines = pool == 1 ? float_registers : int_registers
        hint = hints[register]
        wanted = hint >= 0 && @assigned[hint] >= 0 ? machines.index(@assigned[hint].to_u32) : nil
        wanted = nil if wanted && !free?(busy[pool][wanted], register)
        wanted ||= busy[pool].index { |times| free?(times, register) }
        next unless wanted
        @assigned[register] = machines[wanted].to_i32
        each_segment(register) { |segment| busy[pool][wanted].add(segment.first, segment.last) }
      end
    end

    # Returns whether a machine register with occupancy *times* is free across all
    # live segments of virtual *register*.
    private def free?(times : BitSet, register : Int32) : Bool
      each_segment(register) do |segment|
        spend_steps(1 + (segment.last - segment.first) // 64)
        return false if times.any?(segment.first, segment.last)
      end
      true
    end

    # Yields each live `Segment` recorded for virtual *register*.
    private def each_segment(register : Int32, & : Segment ->) : Nil
      at = @demands[register].segment
      while at >= 0
        segment = @segments[at]
        yield segment
        at = segment.following
      end
    end
  end
end
