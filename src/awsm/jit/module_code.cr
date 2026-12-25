require "sync/rw_lock"
require "./stubs"

module Awsm::JIT
  # Raised when a function exceeds what the compiler can encode.
  class CompilationError < Error::Base
  end

  # Version of the generated code and of everything it relies on: the layout of
  # what it accesses, its calling conventions, stubs and helpers. Must increase
  # with every change to them, because code is kept in caches.
  ABI_VERSION = 5

  # When functions are optimized.
  enum Tier
    # When they contain loops or have been called often.
    Automatic
    # Never.
    Baseline
    # Before they first run.
    Optimized
  end

  # Machine code of a module, compiled function by function when needed and
  # shared by all instances of the module.
  class ModuleCode
    # Code in memory and what is known about it.
    private record Placed, start : UInt64, function : CompiledFunction do
      def stop : UInt64
        start + function.code.size
      end
    end

    # Calls after which a function without loops is optimized.
    OPTIMIZE_AFTER = 1000

    getter info : ModuleInfo
    # Whether every instruction is charged for.
    getter? metered : Bool
    getter tier : Tier

    @optimized : Array(Atomic(UInt64))
    @baseline : Array(Atomic(UInt64))

    def initialize(@info : ModuleInfo, @metered : Bool = false, @tier : Tier = Tier::Automatic)
      @lock = Sync::RWLock.new
      @regions = [] of Asm::ExecutableRegion
      @placed = [] of Placed
      count = @info.functions.size
      @optimized = Array.new(count) { Atomic(UInt64).new(0_u64) }
      @baseline = Array.new(count) { Atomic(UInt64).new(0_u64) }
      @lazy = 0_u64
      @lazy_offsets = [] of Int32
      place_lazy_entries
    end

    private def place_lazy_entries : Nil
      first = @info.import_count
      return if first == @info.functions.size
      code = Stubs.lazy_entries(Architecture.host, first...@info.functions.size)
      @lazy = write(code.bytes).address
      @lazy_offsets = code.offsets
    end

    # Best code available for a function without compiling anything.
    def entry(index : Int32) : Void*
      {@optimized, @baseline}.each do |table|
        address = table[index].get(:acquire)
        return Pointer(Void).new(address) unless address == 0
      end
      Pointer(Void).new(@lazy + @lazy_offsets[index - @info.import_count])
    end

    # Compiles a function that is about to run for the first time. Functions
    # with loops are optimized right away, because they may never return.
    def compile(index : Int32) : Void*
      ready = @optimized[index].get(:acquire)
      ready = @baseline[index].get(:acquire) if ready == 0
      return Pointer(Void).new(ready) unless ready == 0
      function = Lowering.lower(@info, index.to_u32, metered?)
      place(function, index, optimize: @tier.optimized? || (@tier.automatic? && function.has_loop?))
    end

    # Compiles a function that runs often.
    def optimize(index : Int32) : Void*
      return compile(index) if @tier.baseline?
      ready = @optimized[index].get(:acquire)
      return Pointer(Void).new(ready) unless ready == 0
      place(Lowering.lower(@info, index.to_u32, metered?), index, optimize: true)
    end

    # Compiles a constant expression to a function without parameters.
    def compile_expression(body : AST::Expression, type : Types::ValueType) : Void*
      function = Lowering.lower_expression(@info, body, type)
      place(CodeGen.generate(Architecture.host, @info, function, optimize: true))
    end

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
      address = write(function.code)
      placed = Placed.new(address.address, function)
      @lock.write do
        at = @placed.bsearch_index { |other| other.start > placed.start } || @placed.size
        @placed.insert(at, placed)
      end
      address.as(Void*)
    end

    private def write(code : Bytes) : UInt8*
      if address = @lock.read { @regions.last? }.try(&.write(code))
        return address
      end
      region = new_region
      header = object_id
      region.write_header(pointerof(header).as(UInt8*).to_slice(8))
      address = region.write(code) || raise CompilationError.new("Function is too large to compile")
      @lock.write { @regions << region }
      address
    end

    private def new_region : Asm::ExecutableRegion
      Asm::ExecutableRegion.new
    rescue error : Asm::MemoryError
      raise CompilationError.new("No memory for code: #{error.message}")
    end

    # A return address in compiled code.
    struct Location
      getter function : CompiledFunction
      # Position of the instruction that made the call.
      getter position : UInt32
      # The module of the function.
      getter module : AST::Module
      @start : UInt64

      protected def initialize(@function, @position, @start, @module)
      end

      # Address of the innermost handler for exceptions thrown at *position*.
      def handler(position : UInt32 = @position) : Void*?
        handler = @function.handlers.find { |candidate| candidate.from <= position < candidate.to }
        Pointer(Void).new(@start + handler.offset) if handler
      end
    end

    # Finds the function that contains *address*, which must be in generated
    # code. Returns nil for addresses in `Stubs`.
    def self.find(address : UInt64) : Location?
      header = Pointer(UInt64).new(address & ~(Asm::ExecutableRegion::SIZE - 1)).value
      Pointer(Void).new(header).as(ModuleCode).find(address) unless header == 0
    end

    protected def find(address : UInt64) : Location?
      placed = @lock.read do
        following = @placed.bsearch_index { |other| other.start >= address } || @placed.size
        following == 0 ? nil : @placed[following - 1]
      end
      return unless placed && address <= placed.stop
      offset = address - placed.start
      sites = placed.function.sites
      site = sites.bsearch { |candidate| candidate.offset >= offset }
      Location.new(placed.function, site && site.offset == offset ? site.position : 0_u32, placed.start, @info.module)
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
