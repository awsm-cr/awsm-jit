require "./x86_64"

module Awsm::JIT
  # :nodoc:
  # Atomic memory accesses. Loads are ordered already as long as every store
  # is a locked instruction, which `xchg` always is.
  class CodeGen::X86_64
    private def atomic_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      size = atomic_size(inst)
      check_alignment(inst, address, size)
      load(Storage.new(size.to_u32), false, IR::RegClass::Int, dst, memory_address(inst, address, 1 << size))
    end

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
      bits = 8 << size
      check_alignment(inst, address, size)
      masm.lea(true, T0, memory_address(inst, address, 1 << size))
      target = Mem.new(T0)
      operation = AST::AtomicOpcode.new(inst.code).operation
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

    private BITWISE = {AST::AtomicOperation::And => Alu::And, AST::AtomicOperation::Or => Alu::Or, AST::AtomicOperation::Xor => Alu::Xor}

    private def zero_extend(bits : Int32, dst : UInt32, src : UInt32) : Nil
      case bits
      when 8, 16 then masm.movzx(bits, dst, src)
      else            masm.mov(bits == 64, dst, src)
      end
    end

    private def fence : Nil
      masm.mfence
    end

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
