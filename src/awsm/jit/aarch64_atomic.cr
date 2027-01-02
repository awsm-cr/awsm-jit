require "./aarch64"

module Awsm::JIT
  # :nodoc:
  # Atomic memory accesses. They use exclusive loads and stores, which every
  # processor has, rather than the single instructions of ARMv8.1. That way code
  # in a cache does not depend on the processor that compiled it.
  class CodeGen::AArch64
    # Whether an exclusive store failed. Only a compare and exchange has a third
    # operand, which would be here.
    private STATUS = 14_u32

    # Emits a sequentially consistent atomic load from linear memory into *dst*.
    private def atomic_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      size = atomic_size(inst)
      atomic_address(inst, address, size)
      masm.ldar(size, dst, T0)
    end

    # Emits a sequentially consistent atomic store of *value* to linear memory.
    private def atomic_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      size = atomic_size(inst)
      atomic_address(inst, address, size)
      masm.stlr(size, value, T0)
    end

    # Emits an atomic read-modify-write or compare-exchange on linear memory.
    private def atomic_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      size = atomic_size(inst)
      atomic_address(inst, address, size)
      modify(size, AST::AtomicOpcode.new(inst.code).operation, T0, operand, replacement, dst)
    end

    # Emits an LL/SC (`ldaxr`/`stlxr`) loop performing *operation* of log2 byte width *size* at *address*.
    private def modify(size : Int32, operation : AST::AtomicOperation, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      again, done = masm.label, masm.label
      masm.bind(again)
      masm.ldaxr(size, dst, address)
      if replacement
        size < 2 ? masm.cmp_ext(dst, operand, size) : masm.cmp(size == 3, dst, operand)
        masm.b_cond(Cond::NE, done)
        masm.stlxr(size, T1, replacement, address)
        masm.cbnz(false, T1, again)
        masm.bind(done)
      else
        masm.stlxr(size, STATUS, combine(operation, dst, operand), address)
        masm.cbnz(false, STATUS, again)
      end
    end

    # Register with the value to store, given the *old* one.
    private def combine(operation : AST::AtomicOperation, old : UInt32, operand : UInt32) : UInt32
      case operation
      when .add? then masm.add(true, T1, old, operand)
      when .sub? then masm.sub(true, T1, old, operand)
      when .and? then masm.and(true, T1, old, operand)
      when .or?  then masm.orr(true, T1, old, operand)
      when .xor? then masm.eor(true, T1, old, operand)
      else            return operand
      end
      T1
    end

    # Emits a full inner-shareable memory barrier (`dmb ish`).
    private def fence : Nil
      masm.dmb_ish
    end

    # Emits a spin-loop pause hint (`yield`).
    private def pause : Nil
      masm.yield_hint
    end

    # Emits a store-release or full barrier to publish newly written shared data.
    private def publish(reads : Bool) : Nil
      reads ? masm.dmb_ish : masm.dmb_ishst
    end

    # Computes the native address of thread-local *global* into *dst*, or zero if unallocated.
    private def thread_local(global : Int32, dst : UInt32) : Nil
      load_instance(dst, @layout.globals + global * 8)
      masm.ldr(dst, dst, offsetof(Abi::Global, @low).to_i64)
      masm.ldr(T0, CONTEXT, offsetof(Abi::Context, @thread_locals).to_i64)
      masm.ldr(T1, T0, offsetof(Abi::ThreadLocals, @size).to_i64)
      masm.ldr(T0, T0, offsetof(Abi::ThreadLocals, @base).to_i64)
      masm.cmp(true, dst, T1)
      masm.add(true, dst, dst, T0)
      masm.csel(true, dst, dst, ZR, Cond::LO)
    end

    # Computes the native address of a global, table slot, struct field, or array element into *dst*.
    private def cell_address(inst : IR::Inst, a : UInt32?, b : UInt32?, dst : UInt32) : Nil
      case AST::AtomicPlace.new(inst.code.to_i32)
      in .global?
        load_instance(dst, @layout.globals + inst.imm.to_i32 * 8)
      in .table?
        table_address(inst.imm.to_i32, a.not_nil!, TrapCode::TableOutOfBounds)
        masm.mov(true, dst, T0)
      in .struct?
        object = a.not_nil!
        masm.cmp_imm(true, object, 0_u64)
        emit_jump_if(Test.new(Cond::EQ.value), trap_label(TrapCode::NullStructReference))
        add_offset(dst, object, inst.imm)
      in .array?
        element_address(a.not_nil!, b.not_nil!, Storage.new(inst.aux.to_u32))
        masm.add_imm(true, dst, T0, sizeof(Abi::ArrayObject).to_u64)
      end
    end

    # Emits an atomic load-acquire from aligned native *address* into *dst*.
    private def cell_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      size = Storage.new(inst.code).shift
      masm.ldar(size, dst, address)
      masm.sxt(false, dst, dst, 8 << size) if inst.flag
    end

    # Emits an atomic store-release of *value* to aligned native *address*.
    private def cell_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      masm.stlr(Storage.new(inst.code).shift, value, address)
    end

    # Emits an atomic read-modify-write or compare-exchange on aligned native *address*.
    private def cell_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      modify(Storage.new(inst.aux.to_u32).shift, AST::AtomicObjectOpcode.new(inst.code).operation, address, operand, replacement, dst)
    end

    # Computes `dst = base + offset`, using `T1` when *offset* does not fit in an immediate.
    private def add_offset(dst : UInt32, base : UInt32, offset : UInt64) : Nil
      return masm.add_imm(true, dst, base, offset) if Asm::AArch64.arith_imm?(offset)
      masm.mov_imm(T1, offset)
      masm.add(true, dst, base, T1)
    end

    # Leaves the native address in T0, after checking alignment and bounds.
    private def atomic_address(inst : IR::Inst, address : UInt32, size : Int32) : Nil
      check_alignment(inst, address, size)
      target = memory_address(inst, address, 1 << size)
      if index = target.index
        target.narrow ? masm.add_narrow(T0, target.base, index) : masm.add(true, T0, target.base, index)
      elsif target.offset < 0
        masm.sub_imm(true, T0, target.base, (-target.offset).to_u64)
      else
        add_offset(T0, target.base, target.offset.to_u64)
      end
    end

    # Traps with `TrapCode::UnalignedAtomic` if `address + inst.imm` is not aligned to `1 << size`.
    private def check_alignment(inst : IR::Inst, address : UInt32, size : Int32) : Nil
      return if size == 0
      mask = (1_u64 << size) - 1
      if inst.imm & mask != 0
        # The rest of the offset does not change the lowest bits.
        masm.add_imm(true, T0, address, inst.imm & mask)
        address = T0
      end
      masm.ands_imm(true, ZR, address, mask)
      emit_jump_if(Test.new(Cond::NE.value), trap_label(TrapCode::UnalignedAtomic))
    end
  end
end
