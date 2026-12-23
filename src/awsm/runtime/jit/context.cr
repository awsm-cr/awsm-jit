require "awsm-asm"

# Native multi-tier WebAssembly JIT compiler, IR optimizer, and execution runtime.
#
# ```
# if Awsm::Runtime::JIT::Engine.supported?
#   jit_fn = Awsm::Runtime::JIT::Engine.compile(compiled_fn)
# end
# ```
module Awsm::Runtime::JIT
  # Trap codes written by JIT-compiled code (AArch64 or x86_64) into `JitContext#trap_code`.
  #
  # Eliminates signal handlers and `setjmp`/`longjmp` for 100% Crystal Fiber safety
  # across all supported architectures. After native execution returns, `Engine.run`
  # inspects `JitContext#trap_code` and raises the corresponding `Awsm::Error` subclass.
  #
  # ```
  # code = Awsm::Runtime::JIT::TrapCode::DivisionByZero
  # code.value # => 2
  # ```
  enum TrapCode : Int32
    None              = 0
    Unreachable       = 1
    DivisionByZero    = 2
    IntegerOverflow   = 3
    OutOfBoundsMemory = 4
    CallStackOverflow = 5
    GasExhausted      = 6
    RuntimeHelperTrap = 7
  end

  # Helper `op_idx` high-bit tags for JIT -> `RuntimeHelper` trampoline dispatch.
  HELPER_TAG_HOST_CALL = 0x8000_0000_u32 # low 31 bits = module func_idx
  HELPER_TAG_TRY_PUSH  = 0x4000_0000_u32 # low 30 bits = try_table_idx
  HELPER_TAG_TRY_POP   = 0x4000_FFFF_u32

  # Architecture-independent C-ABI context struct passed as the 1st argument
  # (`X0` on AArch64, `RDI` on System V AMD64 x86_64) to JIT-compiled functions.
  #
  # Field byte offsets are fixed and referenced directly by emitted machine code
  # in `AArch64Compiler` and `X86_64Compiler`. Do not reorder fields without
  # updating the corresponding `OFF_*` constants in both compiler backends.
  #
  # ```
  # stack = Pointer(UInt64).malloc(1024)
  # locals = Pointer(UInt64).malloc(64)
  # ctx = Awsm::Runtime::JIT::JitContext.new(
  #   mem_base: Pointer(UInt8).null,
  #   mem_size: 0_u64,
  #   stack_ptr: stack,
  #   locals_ptr: locals,
  #   yield_fn: Awsm::Runtime::JIT::COOPERATIVE_YIELD_FN.pointer,
  # )
  # ```
  struct JitContext
    property mem_base : Pointer(UInt8)           # offset 0
    property mem_size : UInt64                   # offset 8
    property stack_ptr : Pointer(UInt64)         # offset 16
    property locals_ptr : Pointer(UInt64)        # offset 24
    property yield_fn : Pointer(Void)            # offset 32
    property fuel : Int64                        # offset 40
    property trap_code : Int32                   # offset 48
    property call_depth : Int32                  # offset 52
    property max_call_depth : Int32              # offset 56
    property catch_target_pc : Int32 = -1        # offset 60 (-1 = no exception caught; >=0 = bytecode PC to jump to)
    property func_table : Pointer(Pointer(Void)) # offset 64
    property func_table_size : UInt32            # offset 72
    property _pad2 : UInt32 = 0_u32              # offset 76
    property globals_ptr : Pointer(UInt64)       # offset 80
    property globals_count : UInt32              # offset 88
    property _pad3 : UInt32 = 0_u32              # offset 92
    property gas_used : UInt64                   # offset 96
    property gas_limit : UInt64                  # offset 104
    property helper_fn : Pointer(Void)           # offset 112
    property helper_data : Pointer(Void)         # offset 120 (128-byte aligned)

    # Creates a new `JitContext` for invoking a JIT-compiled function.
    #
    # - `mem_base`: Base pointer to linear memory 0 (or null if none).
    # - `mem_size`: Byte length of linear memory 0 for bounds checks.
    # - `stack_ptr`: Base pointer to the unboxed `UInt64` virtual operand stack.
    # - `locals_ptr`: Base pointer to the unboxed `UInt64` locals frame.
    # - `yield_fn`: Function pointer called when `fuel` reaches `0` for cooperative Fiber yielding.
    # - `fuel`: Initial cooperative preemption fuel slice. Defaults to `10_000_i64`.
    # - `trap_code`: Initial `TrapCode` integer value (`0` = `TrapCode::None`).
    # - `call_depth`: Initial call nesting depth. Defaults to `0`.
    # - `max_call_depth`: Maximum allowed call nesting depth before `TrapCode::CallStackOverflow`. Defaults to `1024`.
    # - `func_table`: Table of compiled JIT entry pointers for direct cross-function calls.
    # - `func_table_size`: Number of entries in `func_table`.
    # - `globals_ptr`: Pointer to contiguous unboxed `UInt64` module globals storage.
    # - `globals_count`: Number of entries in `globals_ptr`.
    # - `gas_used`: Initial gas counter when gas metering is enabled. Defaults to `0_u64`.
    # - `gas_limit`: Maximum allowed gas before `TrapCode::GasExhausted`. Defaults to `UInt64::MAX`.
    # - `helper_fn`: Trampoline callback pointer for `RuntimeHelper`, host calls, and `try_table`.
    # - `helper_data`: Opaque user-data pointer passed through to `helper_fn` via `JitContext`.
    def initialize(
      @mem_base : Pointer(UInt8),
      @mem_size : UInt64,
      @stack_ptr : Pointer(UInt64),
      @locals_ptr : Pointer(UInt64),
      @yield_fn : Pointer(Void),
      @fuel : Int64 = 10_000_i64,
      @trap_code : Int32 = 0,
      @call_depth : Int32 = 0,
      @max_call_depth : Int32 = 1024,
      @func_table : Pointer(Pointer(Void)) = Pointer(Pointer(Void)).null,
      @func_table_size : UInt32 = 0_u32,
      @globals_ptr : Pointer(UInt64) = Pointer(UInt64).null,
      @globals_count : UInt32 = 0_u32,
      @gas_used : UInt64 = 0_u64,
      @gas_limit : UInt64 = UInt64::MAX,
      @helper_fn : Pointer(Void) = Pointer(Void).null,
      @helper_data : Pointer(Void) = Pointer(Void).null,
    )
    end
  end

  # Cooperative Fiber preemption trampoline invoked by JIT code (AArch64 or x86_64)
  # when `fuel <= 0`. Yields the current Crystal Fiber so CPU-bound Wasm loops
  # never starve sibling Fibers.
  COOPERATIVE_YIELD_FN = ->(ctx : Pointer(JitContext)) : Nil {
    Fiber.yield
    ctx.value.fuel = 10_000_i64
    nil
  }

  # Holds a compiled native function (AArch64 or x86_64) along with its W^X `ExecutableBuffer`.
  #
  # Keeps the underlying executable memory mapping alive for the lifetime of the
  # compiled function and exposes the callable C-ABI `entry` proc taking a
  # `Pointer(JitContext)`.
  #
  # ```
  # if jit_fn = Awsm::Runtime::JIT::Engine.compile(compiled_fn)
  #   results = Awsm::Runtime::JIT::Engine.run(jit_fn, [Awsm::Runtime::Value.i32(7)])
  # end
  # ```
  class CompiledJitFunction
    getter buffer : ExecutableBuffer
    getter entry : Proc(Pointer(JitContext), Nil)
    getter param_count : Int32
    getter local_count : Int32
    getter result_count : Int32
    getter result_types : Array(Types::ValueType)

    # Wraps an executable machine-code buffer and its WebAssembly signature metadata.
    #
    # - `buffer`: W^X `ExecutableBuffer` containing the compiled native machine code.
    # - `param_count`: Number of WebAssembly parameters expected in `locals[0...param_count]`.
    # - `local_count`: Total number of locals (parameters plus declared locals).
    # - `result_count`: Number of return values left on the virtual operand stack.
    # - `result_types`: WebAssembly value types of the return values.
    def initialize(
      @buffer : ExecutableBuffer,
      @param_count : Int32,
      @local_count : Int32,
      @result_count : Int32,
      @result_types : Array(Types::ValueType),
    )
      @entry = Proc(Pointer(JitContext), Nil).new(@buffer.ptr, Pointer(Void).null)
    end
  end
end
