module Awsm::JIT
  # Memory layouts shared by generated code and the runtime.
  #
  # Everything here is raw memory rather than Crystal objects, because native
  # code reads and writes it at fixed offsets. The runtime owns the memory and
  # must allocate it where the garbage collector scans it.
  lib Abi
    # Runtime type of a heap object. Followed in memory by pointers to the
    # types from the root of its hierarchy down to itself, `depth + 1` in all,
    # and by null pointers if these are fewer than `MIN_ANCESTORS`.
    struct TypeInfo
      kind : UInt32
      depth : UInt32
      id : UInt64
    end

    # Every heap object starts with a pointer to its type.
    struct ObjectHeader
      type : TypeInfo*
    end

    # A function reference.
    struct Function
      type : TypeInfo*
      code : Void*
      instance : Instance*
      # The Crystal object behind a host function.
      host : Void*
      index : UInt32
      # What calls and iterations of loops may still count until the function is
      # optimized, see `ModuleCode::RUN`.
      countdown : Int32
    end

    # A garbage collected array. Elements follow the header.
    struct ArrayObject
      type : TypeInfo*
      size : UInt32
      reserved : UInt32
    end

    # A thrown exception. Its values follow, laid out like call arguments.
    struct ExceptionObject
      type : TypeInfo*
      tag : Void*
    end

    # Bounds of a linear memory. The base never changes, and the size only
    # grows. Other threads may do that at any time if the memory is shared.
    struct Memory
      base : UInt8*
      # Size in bytes.
      size : UInt64
    end

    # Bounds of a table of references.
    struct Table
      base : Void**
      size : UInt64
    end

    # The globals of one thread that every thread has its own of. Each takes the
    # space of a `Global`.
    struct ThreadLocals
      base : UInt8*
      # Size in bytes.
      size : UInt64
    end

    # A managed wait queue. Who waits in it is known to the runtime only.
    struct WaitQueueObject
      type : TypeInfo*
    end

    # A global variable, or one of the 64-bit halves of a vector. The low half of a
    # thread-local one is the offset of its value in `ThreadLocals`.
    struct Global
      low : UInt64
      high : UInt64
    end

    # Fixed part of an instance, followed by the arrays `InstanceLayout`
    # describes.
    struct Instance
      memory0 : Memory*
      owner : Void*
    end

    # One entry from the host into native code.
    struct Context
      # Highest address a value frame may reach before growing the stack.
      stack_limit : UInt64
      # Work left before the generated code calls back to yield or stop.
      quantum : Int64
      # Native stack pointer on entry, restored to abandon all native frames.
      entry_sp : Void*
      # Helpers and stubs, indexed by `Helper` and `Stub`.
      table : Void**
      # Exception being delivered to a handler.
      exception : Void*
      # Instance that called the current host function.
      caller : Instance*
      # Native frame and address where a caught exception continues.
      resume_frame : Void*
      resume_code : Void*
      # Size of the first memory of the running instance. Only kept on
      # architectures without a register for it.
      memory_size : UInt64
      owner : Void*
      # Those of the calling thread in the store. They may lack globals that this
      # thread has not used yet, and then have to be enlarged.
      thread_locals : ThreadLocals*
    end
  end

  # :nodoc:
  #
  # Changes function references that other threads may be using.
  module FunctionReference
    # Makes calls run *code*.
    def self.set_code(function : Abi::Function*, code : Void*) : Nil
      address = function.as(UInt8*) + offsetof(Abi::Function, @code)
      Atomic::Ops.store(address.as(UInt64*), code.address, :release, true)
    end

    # Atomically updates the optimization countdown of *function* to *value*.
    def self.set_countdown(function : Abi::Function*, value : Int32) : Nil
      address = function.as(UInt8*) + offsetof(Abi::Function, @countdown)
      Atomic::Ops.store(address.as(Int32*), value, :monotonic, true)
    end
  end

  # Entries in the list of ancestors that every `Abi::TypeInfo` has. Generated
  # code reads that many without looking at the depth.
  MIN_ANCESTORS = 8

  # How far after its 32-bit address an access may end to need no guard against
  # speculative execution. Few have a higher offset.
  RESERVED_OFFSETS = 32_u64 << 20

  # Address space that every memory with 32-bit addresses must own from its base
  # on, however small it is. Whatever such an address and an offset up to
  # `RESERVED_OFFSETS` lead to is then in the memory or inaccessible, so a processor
  # that runs ahead of the bounds check reaches nothing else. Generated code
  # relies on it.
  RESERVED_MEMORY = (4_u64 << 30) + RESERVED_OFFSETS

  # Kind of a heap object, stored in `Abi::TypeInfo`.
  enum ObjectKind : UInt32
    Function
    Struct
    Array
    Exception
    WaitQueue
  end

  # Runtime functions called by generated code.
  #
  # Those up to `Unwind` are called by stubs. All others have the same
  # signature: `(Context*, Instance*, UInt64* slots, UInt64 immediate) -> Int32`.
  # They read operands from *slots*, write results there and return zero, or
  # return nonzero to unwind.
  enum Helper
    CallHost
    Yield
    GrowStack
    Compile
    Optimize
    Unwind
    MemoryGrow
    MemoryCopy
    MemoryFill
    MemoryInit
    DataDrop
    TableGrow
    TableFill
    TableCopy
    TableInit
    ElemDrop
    StructNew
    ArrayNew
    ArrayNewDefault
    ArrayNewData
    ArrayNewElem
    ArrayFill
    ArrayCopy
    ArrayInitData
    ArrayInitElem
    Throw
    ThrowRef
    MemoryWait
    MemoryNotify
    # Accesses to vectors in globals that several threads use. The numbers of these
    # follow those of the stubs, which keeps generated code the same that needs
    # neither.
    VectorGet = 39
    VectorSet
    # Makes room for the thread-local global that is the immediate.
    ThreadLocalNew
    QueueNew
    # Waits in a managed wait queue. The immediate consists of two indices and an
    # `AST::WaitQueueOpcode`, see `Helper.pack_wait`.
    QueueWait
    QueueNotify
    # Tells where an access out of bounds was: called by `Stub::Fault`.
    Fault
    # Finds the optimized code of a loop: called by `Stub::EnterLoop`.
    EnterLoop

    # Size of `Abi::Context#table`.
    def self.table_size : Int32
      EnterLoop.value + 1
    end

    # The immediate of `QueueWait`.
    def self.pack_wait(instruction : AST::WaitQueueInstruction) : UInt64
      raise CompilationError.new("Field index is too large") if instruction.field_idx > 0xFF_FFFF
      instruction.index.to_u64 | instruction.field_idx.to_u64 << 32 | instruction.wait_opcode.value.to_u64 << 56
    end

    # The opcode, the index and the index of the field in *immediate*.
    def self.unpack_wait(immediate : UInt64) : {AST::WaitQueueOpcode, UInt32, UInt32}
      {AST::WaitQueueOpcode.new((immediate >> 56).to_u32), immediate.to_u32!, (immediate >> 32).to_u32! & 0xFF_FFFF}
    end
  end

  # Pieces of native code shared by all functions, stored after the helpers.
  enum Stub
    # Calls a function of another instance.
    CallOther
    # Jumps to a function of another instance in place of the current one.
    TailCallOther
    # Entry point of host functions.
    HostEntry
    # Entry point of functions that are not compiled yet.
    LazyEntry
    Yield
    GrowStack
    Optimize
    # Called by baseline code in a loop with many iterations.
    EnterLoop
    # Raises a trap or the pending exception.
    Raise
    # Enters native code from the host.
    Enter
    # Where generated code continues after an access out of bounds, see `Faults`.
    # The table has no entry for it.
    Fault

    # Index into `Abi::Context#table`.
    def table_index : Int32
      Helper::MemoryNotify.value + 1 + value
    end
  end

  # Reasons for a trap raised by generated code. `Pending` means that a helper
  # failed and recorded the reason itself.
  enum TrapCode : UInt32
    Pending
    Unreachable
    MemoryOutOfBounds
    TableOutOfBounds
    UndefinedElement
    UninitializedElement
    IndirectCallTypeMismatch
    IntegerOverflow
    IntegerDivideByZero
    InvalidConversionToInteger
    NullReference
    NullFunctionReference
    NullStructReference
    NullArrayReference
    NullI31Reference
    NullExceptionReference
    ArrayOutOfBounds
    CastFailure
    UnalignedAtomic
    UnsharedWait
  end

  # Offsets of the per-module arrays that follow `Abi::Instance`.
  #
  # Arrays hold pointers, so imported and own entities look alike, except that
  # own functions are stored in place and imported ones are pointers.
  #
  # ```
  # layout = Awsm::JIT::InstanceLayout.new(info)
  # instance_bytes = layout.size
  # func_offset = layout.function(info.import_count)
  # ```
  struct InstanceLayout
    # Byte offset of the `Abi::Memory*` pointer array.
    getter memories : Int32
    # Byte offset of the `Abi::Table*` pointer array.
    getter tables : Int32
    # Byte offset of the `Abi::Global*` pointer array.
    getter globals : Int32
    # Byte offset of the tag pointer array.
    getter tags : Int32
    # Byte offset of the `Abi::TypeInfo*` pointer array.
    getter types : Int32
    # Byte offset of the imported `Abi::Function*` pointer array.
    getter imported_functions : Int32
    # Byte offset of the inline `Abi::Function` array for module-defined functions.
    getter functions : Int32
    # Number of imported functions.
    getter import_count : Int32
    # Total size of the instance allocation in bytes.
    getter size : Int32

    # Computes the instance memory layout for *mod*.
    def initialize(mod : ModuleInfo)
      @import_count = mod.import_count
      @memories = sizeof(Abi::Instance)
      @tables = @memories + mod.memories.size * 8
      @globals = @tables + mod.tables.size * 8
      @tags = @globals + mod.globals.size * 8
      @types = @tags + mod.tags.size * 8
      @imported_functions = @types + mod.types.size * 8
      @functions = @imported_functions + @import_count * 8
      @size = @functions + (mod.functions.size - @import_count) * sizeof(Abi::Function)
    end

    # Offset of the function object of an own function.
    def function(index : Int) : Int32
      @functions + (index.to_i32 - @import_count) * sizeof(Abi::Function)
    end

    # Offset of the pointer to an imported function.
    def import(index : Int) : Int32
      @imported_functions + index.to_i32 * 8
    end
  end

  # Placement of values in 8-byte slots, for arguments and results.
  module Layout
    # Slots taken by a value: two for vectors, one for everything else.
    def self.slots(type : Types::ValueType) : Int32
      type.v128? ? 2 : 1
    end

    # Slots taken by a sequence of values.
    def self.size(types : Enumerable(Types::ValueType)) : Int32
      types.sum { |type| slots(type) }
    end
  end

  # In-memory representation of a struct field or array element.
  enum Storage : UInt32
    I8
    I16
    B32
    B64
    B128

    # Returns the `Storage` representation for WebAssembly storage *type*.
    def self.of(type : Types::StorageType) : Storage
      case type
      in Types::PackedType then type.i8? ? I8 : I16
      in Types::ValueType
        if type.v128?
          B128
        elsif type.i32? || type.f32?
          B32
        else
          B64
        end
      end
    end

    # Base two logarithm of the size.
    def shift : Int32
      value.to_i32
    end

    # Size in bytes.
    def size : Int32
      1 << shift
    end
  end

  # Offsets of the fields of a struct type.
  #
  # ```
  # layout = Awsm::JIT::StructLayout.new(struct_type)
  # total_bytes = layout.size
  # first_field_offset = layout.offsets[0]
  # ```
  struct StructLayout
    # Byte offset of each field from the start of the `Abi::ObjectHeader`.
    getter offsets : Array(Int32)
    # Total size of the struct allocation in bytes, rounded up to 8-byte alignment.
    getter size : Int32
    # Whether any field is a reference.
    getter? references : Bool

    # Computes field offsets and total size for *type*.
    def initialize(type : Types::StructType)
      @references = type.fields.any? { |field| field.storage_type.as?(Types::ValueType).try(&.ref_type) != nil }
      offset = sizeof(Abi::ObjectHeader)
      @offsets = type.fields.map do |field|
        # Vectors are only aligned to eight bytes, like the allocator.
        size = Storage.of(field.storage_type).size
        align = Math.min(size, 8)
        offset = (offset + align - 1) & -align
        offset.tap { offset += size }
      end
      @size = (offset + 7) & -8
    end
  end
end
