require "awsm-asm"

module Awsm::Runtime::JIT
  # Trap codes written by JIT-compiled code (AArch64 or x86_64) into JitContext#trap_code.
  # Eliminates signal handlers and setjmp/longjmp for 100% Fiber safety across all architectures.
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

  # Architecture-independent C-ABI context struct passed as the 1st argument
  # (`X0` on AArch64, `RDI` on System V AMD64 x86_64) to JIT-compiled functions.
  # Field offsets are fixed and referenced directly by emitted machine code.
  # Helper op_idx high-bit tags for JIT -> RuntimeHelper trampoline dispatch
  HELPER_TAG_HOST_CALL = 0x8000_0000_u32 # low 31 bits = module func_idx
  HELPER_TAG_TRY_PUSH  = 0x4000_0000_u32 # low 30 bits = try_table_idx
  HELPER_TAG_TRY_POP   = 0x4000_FFFF_u32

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

  # Holds a compiled native function (AArch64 or x86_64) + its W^X executable buffer.
  class CompiledJitFunction
    getter buffer : ExecutableBuffer
    getter entry : Proc(Pointer(JitContext), Nil)
    getter param_count : Int32
    getter local_count : Int32
    getter result_count : Int32
    getter result_types : Array(Types::ValueType)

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
