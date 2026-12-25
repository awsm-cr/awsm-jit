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

    private def atomic_load(inst : IR::Inst, address : UInt32, dst : UInt32) : Nil
      size = atomic_size(inst)
      atomic_address(inst, address, size)
      masm.ldar(size, dst, T0)
    end

    private def atomic_store(inst : IR::Inst, address : UInt32, value : UInt32) : Nil
      size = atomic_size(inst)
      atomic_address(inst, address, size)
      masm.stlr(size, value, T0)
    end

    private def atomic_modify(inst : IR::Inst, address : UInt32, operand : UInt32, replacement : UInt32?, dst : UInt32) : Nil
      size = atomic_size(inst)
      atomic_address(inst, address, size)
      again, done = masm.label, masm.label
      masm.bind(again)
      masm.ldaxr(size, dst, T0)
      if replacement
        size < 2 ? masm.cmp_ext(dst, operand, size) : masm.cmp(size == 3, dst, operand)
        masm.b_cond(Cond::NE, done)
        masm.stlxr(size, T1, replacement, T0)
        masm.cbnz(false, T1, again)
        masm.bind(done)
      else
        masm.stlxr(size, STATUS, combine(inst, dst, operand), T0)
        masm.cbnz(false, STATUS, again)
      end
    end

    # Register with the value to store, given the *old* one.
    private def combine(inst : IR::Inst, old : UInt32, operand : UInt32) : UInt32
      case AST::AtomicOpcode.new(inst.code).operation
      when .add? then masm.add(true, T1, old, operand)
      when .sub? then masm.sub(true, T1, old, operand)
      when .and? then masm.and(true, T1, old, operand)
      when .or?  then masm.orr(true, T1, old, operand)
      when .xor? then masm.eor(true, T1, old, operand)
      else            return operand
      end
      T1
    end

    private def fence : Nil
      masm.dmb_ish
    end

    # Leaves the native address in T0, after checking alignment and bounds.
    private def atomic_address(inst : IR::Inst, address : UInt32, size : Int32) : Nil
      check_alignment(inst, address, size)
      target = memory_address(inst, address, 1 << size)
      if index = target.index
        masm.add(true, T0, target.base, index)
      elsif target.offset < 0
        masm.sub_imm(true, T0, target.base, (-target.offset).to_u64)
      elsif Asm::AArch64.arith_imm?(target.offset.to_u64)
        masm.add_imm(true, T0, target.base, target.offset.to_u64)
      else
        masm.mov_imm(T1, target.offset.to_u64)
        masm.add(true, T0, target.base, T1)
      end
    end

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
