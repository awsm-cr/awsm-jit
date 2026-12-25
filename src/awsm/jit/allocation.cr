require "./ir"

module Awsm::JIT
  # :nodoc:
  # A fixed-size set of small integers.
  struct BitSet
    @words : Slice(UInt64)

    def initialize(size : Int32)
      @words = Slice(UInt64).new((size + 63) // 64, 0_u64)
    end

    def includes?(n : Int32) : Bool
      @words[n >> 6].bit(n & 63) == 1
    end

    def add(n : Int32) : Nil
      @words[n >> 6] |= 1_u64 << (n & 63)
    end

    def delete(n : Int32) : Nil
      @words[n >> 6] &= ~(1_u64 << (n & 63))
    end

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
  # Assigns machine registers to the values of a function by linear scan.
  #
  # A value keeps one location for its whole life: a register, or its slot. A
  # value that lives across a call is written to its slot before and read back
  # after, so it only gets a register if its uses outweigh that.
  class Allocation
    # Where a value is live. Instruction *i* reads at `2 * i` and writes at
    # `2 * i + 1`.
    struct Interval
      property first = Int32::MAX
      property last = -1
      property weight = 0_i64

      def include(at : Int32) : Nil
        @first = at if at < @first
        @last = at if at > @last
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

    # Steps for finding out what is live where, and more for each instruction. That
    # takes quadratic time in the worst case, and then all values stay in slots.
    private MAX_STEPS             = 1_000_000_i64
    private STEPS_PER_INSTRUCTION =       500_i64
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
      taken = Taken.new(function.insts.size)
      function.insts.each_with_index do |inst, i|
        constraint, registers = yield inst
        constraints << constraint
        taken.add(i, registers)
      end
      allocation.allocate(int_registers, float_registers, constraints, taken, tied)
      allocation
    rescue TooComplex
      slots_only(function)
    end

    # Machine registers that some instructions use for themselves, and when.
    private class Taken
      # For each such register, how many instructions before each one use it.
      @counts = {} of UInt32 => Array(Int32)

      def initialize(@size : Int32)
      end

      # Notes that instruction *i*, which comes after those before, uses *registers*.
      def add(i : Int32, registers : UInt32) : Nil
        while registers != 0
          register = registers.trailing_zeros_count.to_u32
          registers &= registers &- 1
          uses = @counts[register] ||= [0]
          while uses.size <= i
            uses << uses.last
          end
          uses << uses.last + 1
        end
      end

      # Whether an instruction that reads or writes during *interval* uses *register*.
      def include?(register : UInt32, interval : Interval) : Bool
        return false unless uses = @counts[register]?
        from = Math.max(interval.first, 0) // 2
        to = interval.last // 2 + 1
        (uses[to]? || uses.last) > (uses[from]? || uses.last)
      end
    end

    private class Block
      getter first : Int32
      property last = 0
      # Blocks that may run next, including `handlers`.
      getter successors = [] of Int32
      # Exception handlers that any instruction of the block may go to.
      getter handlers = [] of Int32

      def initialize(@first)
      end
    end

    @intervals : Array(Interval)
    # Reused for what is live at the end of a block with several successors.
    @after = BitSet.new(0)
    # Steps left.
    @steps : Int64
    # Steps that `Work` does not know about yet.
    @uncounted = 0_i64

    protected def initialize(@function : IR::Function)
      @assigned = Array.new(@function.registers.size, -1)
      @intervals = Array.new(@function.registers.size) { Interval.new }
      @initial_locals = BitSet.new(@function.local_count)
      @function.local_count.times { |local| @initial_locals.add(local) }
      # Position of each value among those live between blocks.
      @global = [] of Int32
      @pinned = BitSet.new(@function.registers.size)
      @work = Work.current?
      @steps = MAX_STEPS + STEPS_PER_INSTRUCTION * @function.insts.size
    end

    private def spend_steps(count : Int) : Nil
      raise TooComplex.new if (@steps -= count) < 0
      return unless work = @work
      @uncounted += count
      return if @uncounted < STEPS_PER_WORK
      work.spend(@uncounted // STEPS_PER_WORK)
      @uncounted %= STEPS_PER_WORK
    end

    protected def allocate(int_registers, float_registers, constraints : Array(Constraint), taken : Taken, tied : Bool) : Nil
      # The passes below take a constant number of looks at every instruction.
      @work.try(&.spend(2_i64 * @function.insts.size))
      blocks = find_blocks
      return unless live_in = find_live_values(blocks)
      weights = instruction_weights
      # Cost of the calls before each instruction.
      calls = Array(Int64).new(weights.size + 1, 0_i64)
      weights.each_with_index do |weight, i|
        calls[i + 1] = calls[i] + (constraints[i].clobbers? ? 2 * weight : 0_i64)
      end
      build_intervals(blocks, live_in, weights, constraints)
      hints = move_hints
      add_operand_hints(hints) if tied
      scan(int_registers, float_registers, calls, hints, taken)
      find_values_across(blocks, live_in, constraints)
    end

    # Intervals may include times when a value is not needed and its slot is
    # used for something else, so they cannot tell what to save.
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

    private def ends_block?(inst : IR::Inst) : Bool
      case inst.op
      when .jump?, .branch_compare?, .branch_table?, .return?, .trap?
        true
      else
        false
      end
    end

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

    private def build_intervals(blocks, live_in, weights, constraints) : Nil
      insts = @function.insts
      @function.local_count.times { |i| lengthen(i, -1) if @initial_locals.includes?(i) }
      blocks.each_with_index do |block, b|
        spend_steps(live_in[b].words)
        live_in[b].each { |n| lengthen(@global[n], 2 * block.first) }
        each_live_after(block, live_in) { |n| lengthen(@global[n], 2 * block.last + 1) }
        (block.first..block.last).each do |i|
          inst = insts[i]
          read = constraints[i].early_result? ? 2 * i + 1 : 2 * i
          inst.each_use { |register| lengthen(register, read, weights[i]) }
          lengthen(inst.dst, 2 * i + 1, weights[i]) if inst.dst >= 0
        end
      end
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

    private def lengthen(register : Int32, at : Int32, weight : Int64 = 0_i64) : Nil
      interval = @intervals.unsafe_fetch(register)
      interval.include(at)
      interval.weight += weight
      @intervals.unsafe_put(register, interval)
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

    private def scan(int_registers, float_registers, calls, hints, taken : Taken) : Nil
      free = {int_registers.reverse, float_registers.reverse}
      active = {[] of Int32, [] of Int32}
      candidates = (0...@function.registers.size).select do |register|
        interval = @intervals[register]
        next false if interval.last < 0 || @pinned.includes?(register)
        from = Math.max(interval.first, 0) // 2
        interval.weight > calls[interval.last // 2] - calls[Math.min(from + 1, interval.last // 2)]
      end
      candidates.sort_by! { |register| @intervals[register].first }
      candidates.each do |register|
        interval = @intervals[register]
        pool = @function.registers[register].reg_class.fp? ? 1 : 0
        active[pool].reject! do |other|
          next false if @intervals[other].last >= interval.first
          free[pool] << @assigned[other].to_u32
          true
        end
        usable = ->(machine : UInt32) { pool == 1 || !taken.include?(machine, interval) }
        unless assign(register, free[pool], hints[register], usable)
          weakest = nil
          active[pool].each do |other|
            next if weakest && @intervals[other].weight >= @intervals[weakest].weight
            weakest = other if usable.call(@assigned[other].to_u32)
          end
          next if weakest.nil? || @intervals[weakest].weight >= interval.weight
          @assigned[register] = @assigned[weakest]
          @assigned[weakest] = -1
          active[pool].delete(weakest)
        end
        active[pool] << register
      end
    end

    # Gives *register* one of the *free* machine registers that are *usable*, if
    # there is one.
    private def assign(register, free, hint, usable) : Bool
      wanted = hint >= 0 && @assigned[hint] >= 0 ? free.index(@assigned[hint].to_u32) : nil
      wanted = nil if wanted && !usable.call(free[wanted])
      return false unless wanted ||= free.rindex { |machine| usable.call(machine) }
      @assigned[register] = free.delete_at(wanted).to_i32
      true
    end
  end
end
