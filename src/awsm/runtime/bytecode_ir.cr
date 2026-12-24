# WebAssembly runtime execution, flat bytecode IR, and JIT compilation namespace.
#
# ```
# compiled = Awsm::Runtime::BytecodeCompiler.compile(func_type, ast_func, locals)
# ```
module Awsm::Runtime
  # Flat bytecode opcodes for the high-performance unboxed-stack Wasm VM.
  #
  # Every instruction is encoded in a compact 16-byte `FlatOp` value struct with
  # pre-resolved branch targets, eliminating AST virtual dispatch, `ControlFrame`
  # allocations, and boxed `Value` tagging in hot loops and recursive calls.
  # Includes both core WebAssembly operations and fused super-instructions emitted
  # by `JIT::Optimizer` for `JIT::Tier::Optimized`.
  #
  # ```
  # op = Awsm::Runtime::FlatOp.new(Awsm::Runtime::FlatOpKind::I32Add)
  # op.op.i32_add? # => true
  # ```
  # :nodoc:
  enum FlatOpKind : UInt8
    Nop
    Unreachable
    Jump       # pc = a
    JumpIf     # if pop_i32 != 0 -> pc = a
    JumpIfZero # if pop_i32 == 0 -> pc = a
    BrTable    # a = index into CompiledFunction#br_tables
    Return     # return from current frame
    Call       # direct Wasm call: func_idx = a
    ReturnCall # tail call: func_idx = a
    Drop
    Select
    MemorySize    # push memory 0 size in 64KiB pages
    RuntimeHelper # a = index into CompiledFunction#helper_ops (trampoline to runtime helper)
    TryPush       # a = index into CompiledFunction#try_tables
    TryPop        # pop innermost try_table catch frame

    # Locals & Globals
    LocalGet  # push locals[a]
    LocalSet  # locals[a] = pop
    LocalTee  # locals[a] = peek
    GlobalGet # push global[a]
    GlobalSet # global[a] = pop

    # Constants
    Const64 # push b.unsafe_as(UInt64) (covers i32, i64, f32, f64!)

    # Memory (mem_idx in high bits / default mem 0, offset in b)
    I32Load
    I32Load8S
    I32Load8U
    I32Load16S
    I32Load16U
    I64Load
    I64Load8S
    I64Load8U
    I64Load16S
    I64Load16U
    I64Load32S
    I64Load32U
    F32Load
    F64Load
    I32Store
    I32Store8
    I32Store16
    I64Store
    I64Store8
    I64Store16
    I64Store32
    F32Store
    F64Store

    # i32 ops
    I32Eqz
    I32Eq
    I32Ne
    I32LtS
    I32LtU
    I32GtS
    I32GtU
    I32LeS
    I32LeU
    I32GeS
    I32GeU
    I32Clz
    I32Ctz
    I32Popcnt
    I32Add
    I32Sub
    I32Mul
    I32DivS
    I32DivU
    I32RemS
    I32RemU
    I32And
    I32Or
    I32Xor
    I32Shl
    I32ShrS
    I32ShrU
    I32Rotl
    I32Rotr

    # i64 ops
    I64Eqz
    I64Eq
    I64Ne
    I64LtS
    I64LtU
    I64GtS
    I64GtU
    I64LeS
    I64LeU
    I64GeS
    I64GeU
    I64Clz
    I64Ctz
    I64Popcnt
    I64Add
    I64Sub
    I64Mul
    I64DivS
    I64DivU
    I64RemS
    I64RemU
    I64And
    I64Or
    I64Xor
    I64Shl
    I64ShrS
    I64ShrU
    I64Rotl
    I64Rotr

    # f32 / f64 ops
    F32Add
    F32Sub
    F32Mul
    F32Div
    F32Eq
    F32Ne
    F32Lt
    F32Gt
    F32Le
    F32Ge
    F64Add
    F64Sub
    F64Mul
    F64Div
    F64Eq
    F64Ne
    F64Lt
    F64Gt
    F64Le
    F64Ge
    F64ConvertI32S
    F64ConvertI32U
    F64ConvertI64S
    F64ConvertI64U
    F32ConvertI32S
    F32ConvertI32U
    F32DemoteF64
    F64PromoteF32
    ReinterpretNop # bit-preserving reinterpret (i32<->f32, i64<->f64): zero-cost no-op on unboxed stack!

    # Conversions
    I32WrapI64
    I64ExtendI32S
    I64ExtendI32U
    I32Extend8S
    I32Extend16S
    I64Extend8S
    I64Extend16S
    I64Extend32S

    # Fused Super-Instructions (emitted by JIT::Optimizer for Tier::Optimized)
    LocalIncI32              # locals[a] = locals[a] + b (i32)
    LocalAddLocalI32         # locals[a >> 16] = locals[a >> 16] + locals[a & 0xFFFF] (i32)
    BranchLocalGeU           # if u32(locals[a >> 16]) >= u32(locals[a & 0xFFFF]) -> jump b
    BranchLocalGeUImm        # if u32(locals[a & 0xFFFF]) >= u32(a >> 16) -> jump b (small imm) or b=target
    BranchLocalLtSImmZero    # if !(i32(locals[a & 0xFFFF]) < i32(a >> 16)) -> jump b
    LocalGetSubConstI32      # push i32(locals[a]) - i32(b)
    LocalGetAddConstI32      # push i32(locals[a]) + i32(b)
    LocalGetI32Load          # push i32.load(locals[a] + b) (zero vstack pop!)
    LocalGetLocalGetI32Store # i32.store(locals[a >> 16] + b, locals[a & 0xFFFF]) (zero vstack!)
    LocalGetI32Load8U        # push i32.load8_u(locals[a] + b) (zero vstack pop!)
    LocalGetConstI32Store8   # i32.store8(locals[a & 0xFFFF] + b, (a >> 16) & 0xFF) (zero vstack!)
    LocalGetLocalGetI32Add   # push i32(locals[a >> 16]) + i32(locals[a & 0xFFFF])
    LocalGetLocalGetI32Mul   # push i32(locals[a >> 16]) * i32(locals[a & 0xFFFF])
    LocalGetLocalGetF64Add   # push f64(locals[a >> 16]) + f64(locals[a & 0xFFFF])
    LocalGetLocalGetF64Sub   # push f64(locals[a >> 16]) - f64(locals[a & 0xFFFF])
    LocalGetLocalGetF64Mul   # push f64(locals[a >> 16]) * f64(locals[a & 0xFFFF])
    AddLocalI32              # tos = i32(tos) + i32(locals[a])
    ShlConstI32              # tos = i32(tos) << (b & 31)
    F64AddLocal              # tos = f64(tos) + f64(locals[a])
  end

  # Compact 16-byte flat bytecode instruction.
  #
  # Combines a `FlatOpKind` opcode with a 32-bit operand `a` (such as a local
  # index, branch target PC, or packed pair of local indices) and a 64-bit
  # immediate/offset operand `b`.
  #
  # ```
  # const_op = Awsm::Runtime::FlatOp.new(Awsm::Runtime::FlatOpKind::Const64, 0_u32, 42_i64)
  # add_op = Awsm::Runtime::FlatOp.new(Awsm::Runtime::FlatOpKind::I32Add)
  # ```
  # :nodoc:
  struct FlatOp
    property op : FlatOpKind
    property a : UInt32
    property b : Int64

    # Creates a new flat bytecode instruction.
    #
    # - `op`: The instruction opcode (`FlatOpKind`).
    # - `a`: Primary 32-bit operand (local/global/function/table index or jump PC). Defaults to `0_u32`.
    # - `b`: Secondary 64-bit operand (constant payload, memory offset, or jump PC). Defaults to `0_i64`.
    def initialize(@op : FlatOpKind, @a : UInt32 = 0_u32, @b : Int64 = 0_i64)
    end
  end

  # Catch clause entry for a `try_table` instruction in flat bytecode.
  #
  # Encodes the catch clause kind (`0` = `catch`, `1` = `catch_ref`,
  # `2` = `catch_all`, `3` = `catch_all_ref`), the target exception tag index,
  # and the pre-resolved landing-pad bytecode PC.
  #
  # ```
  # entry = Awsm::Runtime::TryCatchEntry.new(kind: 0_u8, tag_idx: 0_u32, target_pc: 12)
  # entry.target_pc # => 12
  # ```
  # :nodoc:
  struct TryCatchEntry
    getter kind : UInt8 # 0=catch, 1=catch_ref, 2=catch_all, 3=catch_all_ref
    getter tag_idx : UInt32
    property target_pc : Int32

    # Creates a new `try_table` catch clause entry.
    #
    # - `kind`: Catch clause kind (`0` = `catch`, `1` = `catch_ref`, `2` = `catch_all`, `3` = `catch_all_ref`).
    # - `tag_idx`: Exception tag index in the module (unused for `catch_all` / `catch_all_ref`).
    # - `target_pc`: Bytecode PC of the catch landing pad. Defaults to `0`.
    def initialize(@kind : UInt8, @tag_idx : UInt32, @target_pc : Int32 = 0)
    end
  end

  # Compiled flat bytecode representation for a single WebAssembly function.
  #
  # Stores the flat `Slice(FlatOp)` instruction stream along with function
  # signature metadata (`param_count`, `local_count`, `result_count`,
  # `result_types`, `local_types`) and side tables for `br_table` targets,
  # `RuntimeHelper` AST fallbacks, and `try_table` catch clauses.
  #
  # ```
  # ops = Slice[
  #   Awsm::Runtime::FlatOp.new(Awsm::Runtime::FlatOpKind::LocalGet, 0_u32),
  #   Awsm::Runtime::FlatOp.new(Awsm::Runtime::FlatOpKind::Return),
  # ]
  # fn = Awsm::Runtime::CompiledFunction.new(
  #   ops: ops,
  #   param_count: 1,
  #   local_count: 1,
  #   result_count: 1,
  #   result_types: [Awsm::Types::ValueType::I32],
  # )
  # ```
  class CompiledFunction
    getter ops : Slice(FlatOp)
    getter param_count : Int32
    getter local_count : Int32 # total locals (params + declared locals)
    getter result_count : Int32
    getter result_types : Array(Types::ValueType)
    getter local_types : Array(Types::ValueType)
    getter br_tables : Array(Array(Int32))
    getter helper_ops : Array(AST::Instruction)
    getter try_tables : Array(Array(TryCatchEntry))

    # Creates a new `CompiledFunction`.
    #
    # - `ops`: Contiguous slice of flat bytecode instructions.
    # - `param_count`: Number of function parameters.
    # - `local_count`: Total number of locals (parameters plus declared locals).
    # - `result_count`: Number of return values.
    # - `result_types`: WebAssembly value types of the function's results.
    # - `local_types`: WebAssembly value types of all locals (used by JIT register allocation).
    # - `br_tables`: Pre-resolved jump target PCs for each `br_table` instruction.
    # - `helper_ops`: AST instructions lowered via `FlatOpKind::RuntimeHelper` trampolines.
    # - `try_tables`: Catch clause tables for each `try_table` instruction.
    def initialize(@ops : Slice(FlatOp), @param_count : Int32, @local_count : Int32,
                   @result_count : Int32, @result_types : Array(Types::ValueType),
                   @local_types : Array(Types::ValueType) = [] of Types::ValueType,
                   @br_tables : Array(Array(Int32)) = [] of Array(Int32),
                   @helper_ops : Array(AST::Instruction) = [] of AST::Instruction,
                   @try_tables : Array(Array(TryCatchEntry)) = [] of Array(TryCatchEntry))
    end
  end

  # Compiles an `AST::Function` into a flat `CompiledFunction` with pre-resolved jump targets.
  #
  # Lowers structured WebAssembly control flow (`block`, `loop`, `if`, `br`,
  # `br_if`, `br_table`, `try_table`) into linear `FlatOp` instructions with
  # integer PC targets. Advanced or rare instructions (SIMD, WasmGC, bulk memory,
  # multi-memory, indirect calls, exception throws) are lowered to
  # `FlatOpKind::RuntimeHelper` trampolines stored in `CompiledFunction#helper_ops`.
  #
  # ```
  # if compiled = Awsm::Runtime::BytecodeCompiler.compile(func_type, ast_func, locals)
  #   puts "Compiled #{compiled.ops.size} flat ops"
  # end
  # ```
  module BytecodeCompiler
    private struct LabelInfo
      property is_loop : Bool
      property target_pc : Int32
      property patch_indices : Array(Int32)
      property br_table_patches : Array({Int32, Int32}) # {table_idx, entry_idx}
      property try_patches : Array({Int32, Int32})      # {try_idx, clause_idx}

      # Creates a new control-flow label tracking entry for backpatching.
      def initialize(@is_loop : Bool, @target_pc : Int32 = -1)
        @patch_indices = [] of Int32
        @br_table_patches = [] of {Int32, Int32}
        @try_patches = [] of {Int32, Int32}
      end
    end

    # Compiles a WebAssembly `AST::Function` into a `CompiledFunction`.
    #
    # - `type`: The function's signature (`Types::FuncType`) providing parameter and result types.
    # - `code`: The parsed `AST::Function` body to lower.
    # - `locals`: Full list of local `Types::ValueType` entries (parameters followed by declared locals).
    #
    # Returns the `CompiledFunction` on success, or `nil` if an instruction cannot
    # be lowered into flat bytecode (allowing the caller to fall back to the AST executor).
    #
    # ```
    # compiled = Awsm::Runtime::BytecodeCompiler.compile(func_type, ast_func, local_types)
    # ```
    def self.compile(type : Types::FuncType, code : AST::Function, locals : Array(Types::ValueType)) : CompiledFunction?
      ops = [] of FlatOp
      br_tables = [] of Array(Int32)
      helper_ops = [] of AST::Instruction
      try_tables = [] of Array(TryCatchEntry)
      labels = [LabelInfo.new(is_loop: false)] # Function-level label

      return nil unless emit_block(code.body, ops, labels, br_tables, helper_ops, try_tables)

      # Patch function-level exit jumps
      end_pc = ops.size
      patch_label(labels[0], end_pc, ops, br_tables, try_tables)
      ops << FlatOp.new(FlatOpKind::Return)

      CompiledFunction.new(
        ops: ops.to_unsafe.to_slice(ops.size),
        param_count: type.params.types.size,
        local_count: locals.size,
        result_count: type.results.types.size,
        result_types: type.results.types,
        local_types: locals,
        br_tables: br_tables,
        helper_ops: helper_ops,
        try_tables: try_tables
      )
    end

    private def self.patch_label(lbl : LabelInfo, end_pc : Int32, ops : Array(FlatOp), br_tables : Array(Array(Int32)), try_tables : Array(Array(TryCatchEntry))) : Nil
      lbl.patch_indices.each do |idx|
        op = ops[idx]
        ops[idx] = FlatOp.new(op.op, end_pc.to_u32, op.b)
      end
      lbl.br_table_patches.each do |tbl_idx, entry_idx|
        br_tables[tbl_idx][entry_idx] = end_pc
      end
      lbl.try_patches.each do |try_idx, clause_idx|
        c = try_tables[try_idx][clause_idx]
        try_tables[try_idx][clause_idx] = TryCatchEntry.new(c.kind, c.tag_idx, end_pc)
      end
    end

    private def self.emit_block(body : Array(AST::Instruction), ops : Array(FlatOp), labels : Array(LabelInfo), br_tables : Array(Array(Int32)), helper_ops : Array(AST::Instruction), try_tables : Array(Array(TryCatchEntry))) : Bool
      body.each do |instr|
        return false unless emit_instr(instr, ops, labels, br_tables, helper_ops, try_tables)
      end
      true
    end

    private def self.emit_instr(instr : AST::Instruction, ops : Array(FlatOp), labels : Array(LabelInfo), br_tables : Array(Array(Int32)), helper_ops : Array(AST::Instruction), try_tables : Array(Array(TryCatchEntry))) : Bool
      case instr
      when AST::I32ConstInstruction
        ops << FlatOp.new(FlatOpKind::Const64, 0_u32, instr.value.unsafe_as(UInt32).to_u64.unsafe_as(Int64))
      when AST::I64ConstInstruction
        ops << FlatOp.new(FlatOpKind::Const64, 0_u32, instr.value)
      when AST::F32ConstInstruction
        ops << FlatOp.new(FlatOpKind::Const64, 0_u32, instr.value.unsafe_as(UInt32).to_u64.unsafe_as(Int64))
      when AST::F64ConstInstruction
        ops << FlatOp.new(FlatOpKind::Const64, 0_u32, instr.value.unsafe_as(Int64))
      when AST::VarInstruction
        case instr.opcode
        when .local_get?  then ops << FlatOp.new(FlatOpKind::LocalGet, instr.index)
        when .local_set?  then ops << FlatOp.new(FlatOpKind::LocalSet, instr.index)
        when .local_tee?  then ops << FlatOp.new(FlatOpKind::LocalTee, instr.index)
        when .global_get? then ops << FlatOp.new(FlatOpKind::GlobalGet, instr.index)
        when .global_set? then ops << FlatOp.new(FlatOpKind::GlobalSet, instr.index)
        else                   return false
        end
      when AST::BlockInstruction
        if instr.opcode.loop?
          loop_start = ops.size
          labels << LabelInfo.new(is_loop: true, target_pc: loop_start)
          return false unless emit_block(instr.body, ops, labels, br_tables, helper_ops, try_tables)
          labels.pop
        else # block
          lbl = LabelInfo.new(is_loop: false)
          labels << lbl
          return false unless emit_block(instr.body, ops, labels, br_tables, helper_ops, try_tables)
          labels.pop
          patch_label(lbl, ops.size, ops, br_tables, try_tables)
        end
      when AST::IfInstruction
        lbl = LabelInfo.new(is_loop: false)
        labels << lbl
        jmp_else_idx = ops.size
        ops << FlatOp.new(FlatOpKind::JumpIfZero, 0_u32)
        return false unless emit_block(instr.then_body, ops, labels, br_tables, helper_ops, try_tables)
        if else_body = instr.else_body
          jmp_end_idx = ops.size
          ops << FlatOp.new(FlatOpKind::Jump, 0_u32)
          else_pc = ops.size
          ops[jmp_else_idx] = FlatOp.new(FlatOpKind::JumpIfZero, else_pc.to_u32)
          return false unless emit_block(else_body, ops, labels, br_tables, helper_ops, try_tables)
          end_pc = ops.size
          ops[jmp_end_idx] = FlatOp.new(FlatOpKind::Jump, end_pc.to_u32)
        else
          end_pc = ops.size
          ops[jmp_else_idx] = FlatOp.new(FlatOpKind::JumpIfZero, end_pc.to_u32)
        end
        labels.pop
        patch_label(lbl, end_pc, ops, br_tables, try_tables)
      when AST::TryTableInstruction
        try_idx = try_tables.size
        clauses = Array(TryCatchEntry).new(instr.catches.size)
        instr.catches.each_with_index do |c, ci|
          ckind = case c.kind
                  when .catch?         then 0_u8
                  when .catch_ref?     then 1_u8
                  when .catch_all?     then 2_u8
                  when .catch_all_ref? then 3_u8
                  else                      0_u8
                  end
          depth = c.label_idx.to_i32
          target_lbl = labels[labels.size - 1 - depth]
          if target_lbl.is_loop
            clauses << TryCatchEntry.new(ckind, c.tag_idx || 0_u32, target_lbl.target_pc)
          else
            clauses << TryCatchEntry.new(ckind, c.tag_idx || 0_u32, 0)
            target_lbl.try_patches << {try_idx, ci}
          end
        end
        try_tables << clauses
        ops << FlatOp.new(FlatOpKind::TryPush, try_idx.to_u32)
        lbl = LabelInfo.new(is_loop: false)
        labels << lbl
        return false unless emit_block(instr.body, ops, labels, br_tables, helper_ops, try_tables)
        labels.pop
        patch_label(lbl, ops.size, ops, br_tables, try_tables)
        ops << FlatOp.new(FlatOpKind::TryPop)
      when AST::BrInstruction
        return false unless instr.opcode.br? || instr.opcode.br_if?
        depth = instr.label_idx.to_i32
        return false if depth >= labels.size
        target_lbl = labels[labels.size - 1 - depth]
        kind = instr.opcode.br? ? FlatOpKind::Jump : FlatOpKind::JumpIf
        if target_lbl.is_loop
          ops << FlatOp.new(kind, target_lbl.target_pc.to_u32)
        else
          target_lbl.patch_indices << ops.size
          ops << FlatOp.new(kind, 0_u32)
        end
      when AST::BrTableInstruction
        tbl_idx = br_tables.size
        # Table stores [target_0, target_1, ..., target_N-1, default_target]
        entries = Array(Int32).new(instr.labels.size + 1, 0)
        instr.labels.each_with_index do |lidx, ei|
          depth = lidx.to_i32
          return false if depth >= labels.size
          target_lbl = labels[labels.size - 1 - depth]
          if target_lbl.is_loop
            entries[ei] = target_lbl.target_pc
          else
            target_lbl.br_table_patches << {tbl_idx, ei}
          end
        end
        def_depth = instr.default_label.to_i32
        return false if def_depth >= labels.size
        def_lbl = labels[labels.size - 1 - def_depth]
        if def_lbl.is_loop
          entries[instr.labels.size] = def_lbl.target_pc
        else
          def_lbl.br_table_patches << {tbl_idx, instr.labels.size}
        end
        br_tables << entries
        ops << FlatOp.new(FlatOpKind::BrTable, tbl_idx.to_u32)
      when AST::MemorySizeGrowInstruction
        if instr.opcode.memory_size? && instr.mem_idx == 0_u32
          ops << FlatOp.new(FlatOpKind::MemorySize)
        else
          # Lower memory.grow (and multi-memory size/grow) via JIT RuntimeHelper trampoline!
          hidx = helper_ops.size
          helper_ops << instr
          ops << FlatOp.new(FlatOpKind::RuntimeHelper, hidx.to_u32)
        end
      when AST::CallInstruction
        ops << FlatOp.new(FlatOpKind::Call, instr.func_idx)
      when AST::ReturnCallInstruction
        ops << FlatOp.new(FlatOpKind::ReturnCall, instr.func_idx)
      when AST::MemoryInstruction
        if instr.memarg.mem_idx != 0
          hidx = helper_ops.size
          helper_ops << instr
          ops << FlatOp.new(FlatOpKind::RuntimeHelper, hidx.to_u32)
          return true
        end
        off = instr.memarg.offset.unsafe_as(Int64)
        kind = case instr.opcode
               when .i32_load?     then FlatOpKind::I32Load
               when .i32_load8_s?  then FlatOpKind::I32Load8S
               when .i32_load8_u?  then FlatOpKind::I32Load8U
               when .i32_load16_s? then FlatOpKind::I32Load16S
               when .i32_load16_u? then FlatOpKind::I32Load16U
               when .i64_load?     then FlatOpKind::I64Load
               when .i64_load8_s?  then FlatOpKind::I64Load8S
               when .i64_load8_u?  then FlatOpKind::I64Load8U
               when .i64_load16_s? then FlatOpKind::I64Load16S
               when .i64_load16_u? then FlatOpKind::I64Load16U
               when .i64_load32_s? then FlatOpKind::I64Load32S
               when .i64_load32_u? then FlatOpKind::I64Load32U
               when .f32_load?     then FlatOpKind::F32Load
               when .f64_load?     then FlatOpKind::F64Load
               when .i32_store?    then FlatOpKind::I32Store
               when .i32_store8?   then FlatOpKind::I32Store8
               when .i32_store16?  then FlatOpKind::I32Store16
               when .i64_store?    then FlatOpKind::I64Store
               when .i64_store8?   then FlatOpKind::I64Store8
               when .i64_store16?  then FlatOpKind::I64Store16
               when .i64_store32?  then FlatOpKind::I64Store32
               when .f32_store?    then FlatOpKind::F32Store
               when .f64_store?    then FlatOpKind::F64Store
               else                     return false
               end
        ops << FlatOp.new(kind, 0_u32, off)
      when AST::SimpleInstruction
        kind = case instr.opcode
               when .nop?               then FlatOpKind::Nop
               when .unreachable?       then FlatOpKind::Unreachable
               when .return?            then FlatOpKind::Return
               when .drop?              then FlatOpKind::Drop
               when .select?            then FlatOpKind::Select
               when .i32_eqz?           then FlatOpKind::I32Eqz
               when .i32_eq?            then FlatOpKind::I32Eq
               when .i32_ne?            then FlatOpKind::I32Ne
               when .i32_lt_s?          then FlatOpKind::I32LtS
               when .i32_lt_u?          then FlatOpKind::I32LtU
               when .i32_gt_s?          then FlatOpKind::I32GtS
               when .i32_gt_u?          then FlatOpKind::I32GtU
               when .i32_le_s?          then FlatOpKind::I32LeS
               when .i32_le_u?          then FlatOpKind::I32LeU
               when .i32_ge_s?          then FlatOpKind::I32GeS
               when .i32_ge_u?          then FlatOpKind::I32GeU
               when .i32_clz?           then FlatOpKind::I32Clz
               when .i32_ctz?           then FlatOpKind::I32Ctz
               when .i32_add?           then FlatOpKind::I32Add
               when .i32_sub?           then FlatOpKind::I32Sub
               when .i32_mul?           then FlatOpKind::I32Mul
               when .i32_div_s?         then FlatOpKind::I32DivS
               when .i32_div_u?         then FlatOpKind::I32DivU
               when .i32_rem_s?         then FlatOpKind::I32RemS
               when .i32_rem_u?         then FlatOpKind::I32RemU
               when .i32_and?           then FlatOpKind::I32And
               when .i32_or?            then FlatOpKind::I32Or
               when .i32_xor?           then FlatOpKind::I32Xor
               when .i32_shl?           then FlatOpKind::I32Shl
               when .i32_shr_s?         then FlatOpKind::I32ShrS
               when .i32_shr_u?         then FlatOpKind::I32ShrU
               when .i32_rotl?          then FlatOpKind::I32Rotl
               when .i32_rotr?          then FlatOpKind::I32Rotr
               when .i64_eqz?           then FlatOpKind::I64Eqz
               when .i64_eq?            then FlatOpKind::I64Eq
               when .i64_ne?            then FlatOpKind::I64Ne
               when .i64_lt_s?          then FlatOpKind::I64LtS
               when .i64_lt_u?          then FlatOpKind::I64LtU
               when .i64_gt_s?          then FlatOpKind::I64GtS
               when .i64_gt_u?          then FlatOpKind::I64GtU
               when .i64_le_s?          then FlatOpKind::I64LeS
               when .i64_le_u?          then FlatOpKind::I64LeU
               when .i64_ge_s?          then FlatOpKind::I64GeS
               when .i64_ge_u?          then FlatOpKind::I64GeU
               when .i64_clz?           then FlatOpKind::I64Clz
               when .i64_ctz?           then FlatOpKind::I64Ctz
               when .i64_add?           then FlatOpKind::I64Add
               when .i64_sub?           then FlatOpKind::I64Sub
               when .i64_mul?           then FlatOpKind::I64Mul
               when .i64_div_s?         then FlatOpKind::I64DivS
               when .i64_div_u?         then FlatOpKind::I64DivU
               when .i64_rem_s?         then FlatOpKind::I64RemS
               when .i64_rem_u?         then FlatOpKind::I64RemU
               when .i64_and?           then FlatOpKind::I64And
               when .i64_or?            then FlatOpKind::I64Or
               when .i64_xor?           then FlatOpKind::I64Xor
               when .i64_shl?           then FlatOpKind::I64Shl
               when .i64_shr_s?         then FlatOpKind::I64ShrS
               when .i64_shr_u?         then FlatOpKind::I64ShrU
               when .i64_rotl?          then FlatOpKind::I64Rotl
               when .i64_rotr?          then FlatOpKind::I64Rotr
               when .f32_add?           then FlatOpKind::F32Add
               when .f32_sub?           then FlatOpKind::F32Sub
               when .f32_mul?           then FlatOpKind::F32Mul
               when .f32_div?           then FlatOpKind::F32Div
               when .f32_eq?            then FlatOpKind::F32Eq
               when .f32_ne?            then FlatOpKind::F32Ne
               when .f32_lt?            then FlatOpKind::F32Lt
               when .f32_gt?            then FlatOpKind::F32Gt
               when .f32_le?            then FlatOpKind::F32Le
               when .f32_ge?            then FlatOpKind::F32Ge
               when .f64_add?           then FlatOpKind::F64Add
               when .f64_sub?           then FlatOpKind::F64Sub
               when .f64_mul?           then FlatOpKind::F64Mul
               when .f64_div?           then FlatOpKind::F64Div
               when .f64_eq?            then FlatOpKind::F64Eq
               when .f64_ne?            then FlatOpKind::F64Ne
               when .f64_lt?            then FlatOpKind::F64Lt
               when .f64_gt?            then FlatOpKind::F64Gt
               when .f64_le?            then FlatOpKind::F64Le
               when .f64_ge?            then FlatOpKind::F64Ge
               when .f64_convert_i32_s? then FlatOpKind::F64ConvertI32S
               when .f64_convert_i32_u? then FlatOpKind::F64ConvertI32U
               when .f64_convert_i64_s? then FlatOpKind::F64ConvertI64S
               when .f64_convert_i64_u? then FlatOpKind::F64ConvertI64U
               when .f32_convert_i32_s? then FlatOpKind::F32ConvertI32S
               when .f32_convert_i32_u? then FlatOpKind::F32ConvertI32U
               when .f32_demote_f64?    then FlatOpKind::F32DemoteF64
               when .f64_promote_f32?   then FlatOpKind::F64PromoteF32
               when .i32_reinterpret_f32?, .f32_reinterpret_i32?,
                    .i64_reinterpret_f64?, .f64_reinterpret_i64?
                 FlatOpKind::ReinterpretNop
               when .i32_wrap_i64?     then FlatOpKind::I32WrapI64
               when .i64_extend_i32_s? then FlatOpKind::I64ExtendI32S
               when .i64_extend_i32_u? then FlatOpKind::I64ExtendI32U
               when .i32_extend8_s?    then FlatOpKind::I32Extend8S
               when .i32_extend16_s?   then FlatOpKind::I32Extend16S
               when .i64_extend8_s?    then FlatOpKind::I64Extend8S
               when .i64_extend16_s?   then FlatOpKind::I64Extend16S
               when .i64_extend32_s?   then FlatOpKind::I64Extend32S
               else
                 # Lower remaining scalar/FP unary & trunc ops via JIT RuntimeHelper trampoline!
                 hidx = helper_ops.size
                 helper_ops << instr
                 ops << FlatOp.new(FlatOpKind::RuntimeHelper, hidx.to_u32)
                 return true
               end
        ops << FlatOp.new(kind)
      else
        # Lower ALL remaining Wasm 1.0/2.0/3.0 instructions (bulk memory, tables, call_indirect,
        # call_ref, SIMD v128, WasmGC, ref.*, throw/throw_ref, etc.) via JIT RuntimeHelper trampoline!
        hidx = helper_ops.size
        helper_ops << instr
        ops << FlatOp.new(FlatOpKind::RuntimeHelper, hidx.to_u32)
      end
      true
    end
  end

  # High-performance flat bytecode VM with unboxed UInt64 stack and contiguous
end
