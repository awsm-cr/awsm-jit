require "sync/rw_lock"
require "./stubs"
require "./optimizer"

module Awsm::JIT
  # Raised when a function exceeds what the compiler can encode.
  class CompilationError < Error::Base
  end

  # Version of the generated code and of everything it relies on: the layout of
  # what it accesses, its calling conventions, stubs and helpers. Must increase
  # with every change to them, because code is kept in caches.
  ABI_VERSION = 11

  # When functions are optimized.
  enum Tier
    # When they have run for long enough to be worth it. Another thread optimizes them
    # meanwhile, those first that run most. Loops that are running continue with the
    # optimized code.
    Automatic
    # The same, but the program waits for it. What is compiled and when only depends on
    # what the program does.
    Synchronous
    # Never.
    Baseline
    # Before they first run.
    Optimized
  end

  # Machine code of a module, compiled function by function when needed and
  # shared by all instances of the module.
  #
  # ```
  # info = Awsm::JIT::ModuleInfo.new(ast_module, resolved_types)
  # code = Awsm::JIT::ModuleCode.new(info, tier: Awsm::JIT::Tier::Automatic)
  # entry = code.compile(info.import_count)
  # ```
  class ModuleCode
    # Code in memory and what is known about it.
    private record Placed, start : UInt64, function : CompiledFunction do
      # Exclusive end address of the placed function's machine code.
      def stop : UInt64
        start + function.code.size
      end
    end

    # Memory for some of the code. It begins with the address of this object.
    private class Region
      # Owning `ModuleCode` that placed functions in this region.
      getter code : ModuleCode

      # Allocates a new executable region owned by *code* and writes its object header.
      def initialize(@code)
        @lock = Sync::RWLock.new
        # Sorted by address.
        @placed = [] of Placed
        @memory = Asm::ExecutableRegion.new
        header = object_id
        @memory.write_header(pointerof(header).as(UInt8*).to_slice(8))
      end

      # Returns nil if there is not enough room left.
      def write(bytes : Bytes) : UInt8*?
        @memory.write(bytes)
      end

      # :ditto:
      def place(function : CompiledFunction) : UInt8*?
        address = write(function.code) || return
        placed = Placed.new(address.address, function)
        @lock.write do
          # Memory is used from start to end, so this is close to the end.
          at = @placed.size
          while at > 0 && @placed[at - 1].start > placed.start
            at -= 1
          end
          @placed.insert(at, placed)
        end
        address
      end

      # The last function that begins before *address*.
      def before?(address : UInt64) : Placed?
        @lock.read do
          following = @placed.bsearch_index { |other| other.start >= address } || @placed.size
          following == 0 ? nil : @placed[following - 1]
        end
      end
    end

    # How often a function runs from start to end before it is optimized. Iterations of
    # a loop count as much of that as the loop is of the function.
    OPTIMIZE_AFTER = 300

    # What running once from start to end takes from the countdown of a function. It must
    # fit into an instruction.
    RUN = 4095

    # Heat of functions that cannot be optimized.
    private GIVEN_UP = 1_u32 << 31

    # :nodoc:
    # The same as `OPTIMIZE_AFTER` for instances that are made from now on. Tests lower
    # it, so that programs change tiers all the time.
    class_property optimize_after : Int32 = OPTIMIZE_AFTER

    # :nodoc:
    # Where the countdown of a function begins.
    def self.countdown : Int32
      optimize_after * RUN
    end

    # Compilation metadata for the module.
    getter info : ModuleInfo
    # Whether every instruction is charged for.
    getter? metered : Bool
    # Optimization tier controlling when functions are compiled and optimized.
    getter tier : Tier

    @optimized : Array(Atomic(UInt64))
    @baseline : Array(Atomic(UInt64))
    # How often functions were worth optimizing while they were not.
    @heat : Slice(Atomic(UInt32))

    # Creates a code container for *info*, installing fault handlers and lazy
    # entry stubs for all defined functions.
    #
    # When *metered* is true, generated code charges for every WebAssembly
    # instruction. *tier* controls when functions are optimized.
    def initialize(@info : ModuleInfo, @metered : Bool = false, @tier : Tier = Tier::Automatic)
      @lock = Sync::RWLock.new
      @regions = [] of Region
      count = @info.functions.size
      @optimized = Array.new(count) { Atomic(UInt64).new(0_u64) }
      @baseline = Array.new(count) { Atomic(UInt64).new(0_u64) }
      @heat = Slice.new(count) { Atomic(UInt32).new(0_u32) }
      @lazy = 0_u64
      @lazy_offsets = [] of Int32
      Faults.install(Stubs.address(Stub::Fault))
      place_lazy_entries
    end

    # Emits and places the lazy-compilation entry trampolines for all defined functions.
    private def place_lazy_entries : Nil
      first = @info.import_count
      return if first == @info.functions.size
      code = Stubs.lazy_entries(Architecture.host, first...@info.functions.size)
      @lazy = allocate(&.write(code.bytes)).address
      @lazy_offsets = code.offsets
    end

    # Best code available for a function without compiling anything.
    def entry(index : Int32) : Void*
      compiled?(index) || Pointer(Void).new(@lazy + @lazy_offsets[index - @info.import_count])
    end

    # The same, or nil if the function was not compiled yet.
    def compiled?(index : Int32) : Void*?
      {@optimized, @baseline}.each do |table|
        address = table[index].get(:acquire)
        return Pointer(Void).new(address) unless address == 0
      end
    end

    # Compiles a function that is about to run for the first time.
    def compile(index : Int32) : Void*
      compiled?(index).try { |ready| return ready }
      function = Lowering.lower(@info, index.to_u32, metered?)
      place(function, index, optimize: @tier.optimized?)
    end

    # Compiles a function that runs often.
    def optimize(index : Int32) : Void*
      return compile(index) if @tier.baseline?
      ready = @optimized[index].get(:acquire)
      return Pointer(Void).new(ready) unless ready == 0
      place(Lowering.lower(@info, index.to_u32, metered?), index, optimize: true)
    end

    # Compiles all functions, and optimizes them unless the tier is `Baseline`. Those that
    # are too large for that are left for when they are called.
    def compile_all : Nil
      (@info.import_count...@info.functions.size).each do |index|
        optimize(index)
      rescue CompilationError
        give_up(index)
      end
    end

    # :nodoc:
    # Has a function optimized on another thread, which then changes *function*, a
    # reference to it. The more often this is called, the sooner. Returns false if the
    # caller has to use `#optimize` or `#enter_loop`, because the function was optimized
    # already or there is no such thread.
    def optimize_later(index : Int32, function : Abi::Function*) : Bool
      return false unless Optimizer::AVAILABLE && @tier.automatic?
      return false unless @optimized[index].get(:acquire) == 0
      heat = (@heat.to_unsafe + index).value.add(1_u32) + 1
      Optimizer.add(self, index, function, heat.trailing_zeros_count.to_i32) if heat < GIVEN_UP && heat.popcount == 1
      true
    end

    # Makes `#optimize_later` ignore a function.
    protected def give_up(index : Int32) : Nil
      (@heat.to_unsafe + index).value.set(GIVEN_UP)
    end

    # Address in the optimized code of a function where its baseline code continues,
    # which is in the loop that begins with instruction *charge* of the `IR`. Compiles
    # it if necessary. Returns nil if the baseline code has to go on itself.
    def enter_loop(index : Int32, charge : UInt32) : Void*?
      return if @tier.baseline?
      code = optimize(index).address
      header = Pointer(UInt64).new(code & ~(Asm::ExecutableRegion::SIZE - 1)).value
      placed = Pointer(Void).new(header).as(Region).before?(code + 1) || return
      entry = placed.function.loops.bsearch { |candidate| candidate.position >= charge }
      Pointer(Void).new(code + entry.offset) if entry && entry.position == charge
    end

    # Compiles a constant expression to a function without parameters.
    def compile_expression(body : AST::Expression, type : Types::ValueType) : Void*
      function = Lowering.lower_expression(@info, body, type)
      place(CodeGen.generate(Architecture.host, @info, function, optimize: true))
    end

    # Generates machine code for *function*, places it in executable memory, and
    # publishes its entry address in the optimized or baseline table.
    private def place(function : IR::Function, index : Int32, optimize : Bool) : Void*
      code = place(CodeGen.generate(Architecture.host, @info, function, optimize))
      publish(optimize ? @optimized : @baseline, index, code)
      code
    end

    # `table[index].set` would change a copy.
    private def publish(table : Array(Atomic(UInt64)), index : Int, code : Void*) : Nil
      raise IndexError.new unless 0 <= index < table.size
      (table.to_unsafe + index).value.set(code.address, :release)
    end

    # Uses *functions*, which were compiled before for the same module, metering
    # and architecture, instead of compiling them.
    def install(functions : Array(CompiledFunction)) : Nil
      functions.each do |function|
        publish(@optimized, function.index, place(function))
      end
    end

    # Copies *function* to executable memory.
    def place(function : CompiledFunction) : Void*
      allocate(&.place(function)).as(Void*)
    end

    # Yields the current region, and a new one if the block returns nil.
    private def allocate(& : Region -> UInt8*?) : UInt8*
      if (region = @lock.read { @regions.last? }) && (address = yield region)
        return address
      end
      region = new_region
      address = (yield region) || raise CompilationError.new("Function is too large to compile")
      @lock.write { @regions << region }
      address
    end

    # Allocates a fresh `Region`, translating memory exhaustion into `CompilationError`.
    private def new_region : Region
      Region.new(self)
    rescue error : Asm::MemoryError
      raise CompilationError.new("No memory for code: #{error.message}")
    end

    # A return address in compiled code.
    struct Location
      # Compiled function metadata containing the return address.
      getter function : CompiledFunction
      # Position of the instruction that made the call.
      getter position : UInt32
      # The module of the function.
      getter module : AST::Module
      @start : UInt64

      # Creates a `Location` for *function* placed at *start* with call-site *position*.
      protected def initialize(@function, @position, @start, @module)
      end

      # Address of the innermost handler for exceptions thrown at *position*.
      def handler(position : UInt32 = @position) : Void*?
        handler = @function.handlers.find { |candidate| candidate.from <= position < candidate.to }
        Pointer(Void).new(@start + handler.offset) if handler
      end
    end

    # Finds the access that faulted at *address*, which must be in the code of a
    # module. Returns its position, and where `Stub::Fault` saved the quantum.
    def self.find_access(address : UInt64) : {UInt32, UInt32}
      header = Pointer(UInt64).new(address & ~(Asm::ExecutableRegion::SIZE - 1)).value
      placed = Pointer(Void).new(header).as(Region).before?(address) || raise "BUG: fault outside of a function"
      offset = address - placed.start
      accesses = placed.function.accesses
      following = accesses.bsearch_index { |access| access.offset > offset } || accesses.size
      raise "BUG: fault outside of an access" if following == 0
      {accesses[following - 1].position, placed.function.quantum}
    end

    # Finds the function that contains *address*, which must be in generated
    # code. Returns nil for addresses in `Stubs`.
    def self.find(address : UInt64) : Location?
      header = Pointer(UInt64).new(address & ~(Asm::ExecutableRegion::SIZE - 1)).value
      return if header == 0
      region = Pointer(Void).new(header).as(Region)
      placed = region.before?(address)
      return unless placed && address <= placed.stop
      offset = address - placed.start
      sites = placed.function.sites
      site = sites.bsearch { |candidate| candidate.offset >= offset }
      Location.new(placed.function, site && site.offset == offset ? site.position : 0_u32, placed.start, region.code.info.module)
    end
  end

  # :nodoc:
  # The stubs of this process.
  module Stubs
    @@region = Asm::ExecutableRegion.new
    @@code : Code = generate(Architecture.host)
    @@base : UInt8* = @@region.write(@@code.bytes).not_nil!

    # Address of a stub.
    def self.address(stub : Stub) : Void*
      (@@base + @@code.offsets[stub.value]).as(Void*)
    end
  end
end
