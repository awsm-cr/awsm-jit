module Awsm::JIT
  # :nodoc:
  # The register machine that lowering targets and `CodeGen` translates.
  module IR
    # Register class of a value.
    enum RegClass : UInt8
      Int
      Float
      Vector

      # Returns the `RegClass` for WebAssembly value *type*.
      def self.of(type : Types::ValueType) : RegClass
        if type.v128?
          Vector
        elsif type.f32? || type.f64?
          Float
        else
          Int
        end
      end

      # Whether values live in floating point registers.
      def fp? : Bool
        !int?
      end
    end

    # A virtual register. Its value lives in its home slot of the value frame
    # unless a machine register is assigned to it.
    record Register, reg_class : RegClass, slot : Int32

    # Operand number meaning that there is no operand.
    NONE = -1
    # Operand number meaning that the operand is `Inst#imm`.
    IMM = -2

    # Operation kind of an `Inst`.
    enum Op : UInt8
      # Places label `aux`.
      Label
      # Goes to label `aux`.
      Jump
      # Goes to `aux` if comparison `code` of `a` and `b` holds, or does not
      # hold with `flag`.
      BranchCompare
      # Goes to the label at position `a` of table `aux`, or its last.
      BranchTable
      # Leaves the function; results are in the first slots of the frame.
      Return
      # Traps with `TrapCode` `code`.
      Trap
      # Traps with `code` if `a` is zero.
      TrapUnless
      # dst = comparison `code` of `c` and `aux` holds ? a : 0. `flag` inverts.
      # Follows a branch that already decided that it holds, for when the processor
      # guessed wrong.
      Guard

      # dst = a
      Move
      # dst = imm
      Const
      # dst = imm and imm2
      ConstVector
      # Frame slot `aux` = a
      Spill
      # dst = frame slot `aux`
      Reload

      # dst = a `code` b, for a numeric instruction.
      Numeric
      # dst = high half of a * imm, both with 64 bits, which are signed if `flag`.
      MultiplyHigh
      # dst = comparison `code` of `c` and `aux` holds ? a : b. `flag` inverts.
      Select
      # A vector instruction; `aux` is its lane.
      Vector
      # A vector shuffle by the lanes in imm and imm2.
      Shuffle

      # Memory `aux` at address a + imm; `flag` for 64-bit addresses.
      Load
      Store
      LoadLane
      StoreLane
      MemorySize
      # Atomic versions of these, for the `AST::AtomicOpcode` `code`.
      AtomicLoad
      AtomicStore
      # dst = what was at a + imm, where the result of combining it with b is
      # stored. For a compare and exchange, that is c if it was b.
      AtomicModify
      Fence
      # A hint that the thread waits in a loop.
      Pause

      # dst = the native address of something that `CellLoad`, `CellStore` and
      # `CellModify` access. `code` is the `AST::AtomicPlace`: global imm, the
      # element at index a of table imm, the field at byte offset imm of a, or
      # the element b of array a, stored as `aux`. Traps like other accesses.
      Address
      # Atomic accesses to address a, which is aligned, stored as `code`; `flag`
      # sign extends.
      CellLoad
      CellStore
      # Like `AtomicModify`, for the `AST::AtomicObjectOpcode` `code` and what is
      # stored as `aux`.
      CellModify
      # Other threads see what was stored before this if they see an address that is
      # stored after it. With `flag`, neither does anything read before change.
      Publish
      # dst = the address of the thread-local global `aux` of this thread, or zero if
      # it has no room for it yet.
      ThreadLocal

      GlobalGet
      GlobalSet
      # Table `aux` at index a; `flag` for 64-bit indices.
      TableGet
      TableSet
      TableSize

      # Function `aux`, with arguments and results from slot `imm`. `flag`
      # replaces the current frame.
      Call
      # The function at index a of table `aux`, of type `code`.
      CallIndirect
      # The function a of type `code`.
      CallRef
      # Runtime function `code` with slots from `aux` and argument imm.
      Helper

      # dst = reference to function `aux`
      FunctionRef
      # dst = field at byte offset imm of a, stored as `code`; `flag` sign
      # extends. `aux` is a `TrapCode` for null, or zero if a is not null.
      FieldGet
      FieldSet
      # Element b of array a, stored as `code`.
      ArrayGet
      ArraySet
      ArraySize
      # dst = whether a has the type described by `code`, `aux` and imm.
      TypeTest

      # Starts exception handler label `aux`; dst = the exception.
      Catch
      # dst = tag `aux`
      TagRef

      # Pays for imm units of work. `flag` marks the start of an iteration of a loop, which
      # has imm2 instructions.
      Charge

      # Whether another function runs, or this one in place of itself.
      def calls? : Bool
        call? || call_indirect? || call_ref?
      end

      # Whether generated code may write the result before it has read all
      # operands, so that they must not share a register.
      def early_result? : Bool
        case self
        when .vector?, .shuffle?, .select?, .load_lane?, .table_get?, .array_get?, .type_test?,
             .atomic_modify?, .cell_modify?
          true
        else
          false
        end
      end

      # Whether this is an atomic access to linear memory.
      def atomic? : Bool
        atomic_load? || atomic_store? || atomic_modify?
      end

      # Whether `a` is an address in memory `aux`.
      def memory_access? : Bool
        case self
        when .load?, .store?, .load_lane?, .store_lane?, .atomic_load?, .atomic_store?, .atomic_modify?
          true
        else
          false
        end
      end
    end

    # One instruction. Which fields matter depends on the `Op`.
    record Inst,
      op : Op,
      dst : Int32 = NONE,
      a : Int32 = NONE,
      b : Int32 = NONE,
      c : Int32 = NONE,
      code : UInt32 = 0_u32,
      aux : Int32 = 0,
      imm : UInt64 = 0_u64,
      imm2 : UInt64 = 0_u64,
      flag : Bool = false,
      # Position of the Wasm instruction, counting all of the function's
      # instructions in the order of the binary format.
      position : UInt32 = 0_u32 do
      # Yields the registers it reads.
      def each_use(& : Int32 ->) : Nil
        yield a if a >= 0
        yield b if b >= 0
        yield c if c >= 0
        # The right operand of the comparison that decides a `Select` or `Guard`.
        yield aux if (op.select? || op.guard?) && aux >= 0
      end

      # Returns whether this instruction reads virtual *register*.
      def reads?(register : Int32) : Bool
        each_use { |used| return true if used == register }
        false
      end
    end

    # Target of a `TypeTest`.
    enum TestKind : UInt32
      # Every non-null value.
      All
      # No non-null value.
      None
      I31
      Eq
      Struct
      Array
      # Type index `aux`, at depth `imm`, which may have subtypes.
      Concrete
      # Type index `aux`, which has no subtypes.
      Final
    end

    # Instructions from position `from` up to but excluding `to` whose
    # exceptions go to `label`.
    record Handler, from : UInt32, to : UInt32, label : Int32

    # A lowered function.
    class Function
      # Function index in the module's function index space, or `UInt32::MAX`
      # for standalone constant expressions.
      getter index : UInt32
      # Lowered IR instructions in emission order.
      getter insts = [] of Inst
      # Virtual registers allocated for this function, parameters and locals first.
      getter registers = [] of Register
      # Jump target label lists for `Op::BranchTable` instructions.
      getter tables = [] of Array(Int32)
      # Exception handlers, innermost first.
      getter handlers = [] of Handler
      # Total number of labels allocated in this function.
      property label_count = 0
      # Number of registers belonging to parameters and locals, which come first.
      property local_count = 0
      # Number of parameter registers at the start of `#registers`.
      property param_count = 0
      # Value frame size in 8-byte slots.
      property frame_size = 0
      # Whether the function contains at least one loop.
      property? has_loop = false

      # Creates an empty IR function for the function at *index*.
      def initialize(@index : UInt32)
      end
    end
  end
end
