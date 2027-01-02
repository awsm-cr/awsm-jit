require "./x86_64"

module Awsm::JIT
  # :nodoc:
  # Atomic memory accesses. Loads are ordered already as long as every store
  # is a locked instruction, which `xchg` always is.
  class CodeGen::X86_64
    # Emits an atomic load from linear memory into *dst* after alignment and bounds checks.
    private def atomic_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      size = atomic_size(inst)
      check_alignment(inst, address, size)
      load(Storage.new(size.to_u32), false, IR::RegClass::Int, dst, memory_address(inst, address, 1 << size))
    end

    # Emits a sequentially consistent atomic store of *value* to linear memory via `xchg`.
    private def atomic_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      size = atomic_size(inst)
      check_alignment(inst, address, size)
      target = memory_address(inst, address, 1 << size)
      masm.mov(true, RDX, value)
      masm.xchg(8 << size, target, RDX)
    end

    # Once the native address is in T0, the only operands in scratch registers
    # are in RCX and RDX.
    private def atomic_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      size = atomic_size(inst)
      check_alignment(inst, address, size)
      masm.lea(true, T0, memory_address(inst, address, 1 << size))
      modify(size, AST::AtomicOpcode.new(inst.code).operation, operand, replacement, dst)
    end

    # Changes what is at the address in T0.
    private def modify(size : Int32, operation : AST::AtomicOperation, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      bits = 8 << size
      target = Mem.new(T0)
      case operation
      when .add?, .sub?
        masm.mov(true, T1, operand)
        masm.neg(true, T1) if operation.sub?
        masm.lock_xadd(bits, target, T1)
        zero_extend(bits, dst, T1)
      when .xchg?
        masm.mov(true, T1, operand)
        masm.xchg(bits, target, T1)
        zero_extend(bits, dst, T1)
      when .cmpxchg?
        masm.mov(true, RAX, operand)
        masm.lock_cmpxchg(bits, target, replacement.not_nil!)
        zero_extend(bits, dst, RAX)
      else
        load(Storage.new(size.to_u32), false, IR::RegClass::Int, RAX, target)
        again = masm.label
        masm.bind(again)
        masm.mov(true, T1, RAX)
        masm.alu(BITWISE[operation], true, T1, operand)
        masm.lock_cmpxchg(bits, target, T1)
        jump_if(Cond::NE, again)
        zero_extend(bits, dst, RAX)
      end
    end

    # Maps bitwise atomic RMW operations to their x86-64 `Alu` opcodes.
    private BITWISE = {AST::AtomicOperation::And => Alu::And, AST::AtomicOperation::Or => Alu::Or, AST::AtomicOperation::Xor => Alu::Xor}

    # Zero-extends a *bits*-wide value from *src* into *dst*.
    private def zero_extend(bits : Int32, dst : UInt32, src : UInt32) : Nil
      case bits
      when 8, 16 then masm.movzx(bits, dst, src)
      else            masm.mov(bits == 64, dst, src)
      end
    end

    # Emits a full memory fence (`mfence`).
    private def fence : Nil
      masm.mfence
    end

    # Emits a spin-loop pause hint (`pause`).
    private def pause : Nil
      masm.pause
    end

    # Stores are seen in order, and after what was read before them.
    private def publish(reads : Bool) : Nil
    end

    # Computes the native address of thread-local *global* into *dst*, or zero if unallocated.
    private def thread_local(global : Int32, dst : UInt32) : Nil
      load_instance(T0, @layout.globals + global * 8)
      masm.load(true, T0, Mem.new(T0, offsetof(Abi::Global, @low)))
      masm.load(true, T1, context(offsetof(Abi::Context, @thread_locals)))
      masm.mov_imm(dst, 0_u64)
      masm.alu(Alu::Cmp, true, T0, Mem.new(T1, offsetof(Abi::ThreadLocals, @size)))
      masm.load(true, T1, Mem.new(T1, offsetof(Abi::ThreadLocals, @base)))
      masm.lea(true, T0, Mem.new(T1, 0, T0))
      masm.cmov(Cond::B, true, dst, T0)
    end

    # Computes the native address of a global, table slot, struct field, or array element into *dst*.
    private def cell_address(inst : IR::Inst, a : UInt32?, b : UInt32?, dst : UInt32) : Nil
      case AST::AtomicPlace.new(inst.code.to_i32)
      in .global?
        load_instance(dst, @layout.globals + inst.imm.to_i32 * 8)
      in .table?
        table_address(inst.imm.to_i32, a.not_nil!, TrapCode::TableOutOfBounds)
        masm.mov(true, dst, T1)
      in .struct?
        object = a.not_nil!
        masm.test(true, object, object)
        jump_if(Cond::E, trap_label(TrapCode::NullStructReference))
        masm.lea(true, dst, Mem.new(object, inst.imm.to_i32))
      in .array?
        masm.lea(true, dst, element_address(a.not_nil!, b.not_nil!, Storage.new(inst.aux.to_u32)))
      end
    end

    # Emits an atomic load from aligned native *address* into *dst*.
    private def cell_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      load(Storage.new(inst.code), inst.flag, IR::RegClass::Int, dst, Mem.new(address))
    end

    # Emits a sequentially consistent atomic store of *value* to aligned native *address*.
    private def cell_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      masm.mov(true, RDX, value)
      masm.xchg(Storage.new(inst.code).size * 8, Mem.new(address), RDX)
    end

    # Emits an atomic read-modify-write or compare-exchange on aligned native *address*.
    private def cell_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      masm.mov(true, T0, address)
      modify(Storage.new(inst.aux.to_u32).shift, AST::AtomicObjectOpcode.new(inst.code).operation, operand, replacement, dst)
    end

    # Traps with `TrapCode::UnalignedAtomic` if `address + inst.imm` is not aligned to `1 << size`.
    private def check_alignment(inst : IR::Inst, address : UInt32, size : Int32) : Nil
      return if size == 0
      mask = (1 << size) - 1
      if inst.imm & mask != 0
        # The rest of the offset does not change the lowest bits.
        masm.lea(true, T0, Mem.new(address, (inst.imm & mask).to_i32))
        address = T0
      end
      masm.test_imm(address, mask)
      jump_if(Cond::NE, trap_label(TrapCode::UnalignedAtomic))
    end
  end
end
