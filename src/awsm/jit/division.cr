require "./ir"

module Awsm::JIT
  # :nodoc:
  # Division by constants, which compilers leave to the engine.
  #
  # The quotient `x / d` is `x * m >> k` for a multiplier slightly above `2**k / d`,
  # if that is exact enough for every `x`. A multiplication takes a fraction of the
  # time of a division. See Granlund and Montgomery, "Division by Invariant Integers
  # using Multiplication".
  struct Division
    # Width of the numbers in bits (32 or 64).
    getter bits : Int32
    # Whether the division is signed.
    getter? signed : Bool
    # Absolute value of the divisor.
    getter divisor : UInt64
    # Whether the original signed divisor was negative.
    getter? negative : Bool
    # Multiplier, which may have one bit more than the numbers.
    getter multiplier = 0_u128
    # Right-shift amount applied after multiplying by `#multiplier`.
    getter shift = 0

    # Division of *bits*-bit numbers by *constant*. Returns nil for divisors that can
    # make it trap, for one if it is signed, and for
    # large ones of which every quotient is zero or one.
    def self.by?(constant : UInt64, bits : Int32, signed : Bool) : Division?
      value = signed ? (bits == 32 ? constant.to_i32!.to_i64 : constant.to_i64!) : 0_i64
      return if constant == 0 || constant > 1_u64 << 63 && !signed || (signed && -1 <= value <= 1)
      new(signed ? value.abs_unsigned : constant, bits, signed, value < 0)
    end

    # Computes the magic `#multiplier` and `#shift` for a non-power-of-two *divisor*.
    private def initialize(@divisor, @bits, @signed, @negative)
      return if power?
      # The error must not reach one for the largest number.
      largest = @signed ? @bits - 1 : @bits
      @shift = @bits
      loop do
        power = 1_u128 << @shift
        @multiplier = power // @divisor + 1
        break if @divisor - power % @divisor <= 1_u128 << (@shift - largest)
        @shift += 1
      end
    end

    # Whether the divisor is a power of two.
    def power? : Bool
      @divisor & (@divisor - 1) == 0
    end

    # Base two logarithm of the divisor.
    def exponent : Int32
      @divisor.trailing_zeros_count.to_i32
    end

    # Whether the multiplier fits in *bits* bits.
    def fits? : Bool
      @multiplier >> @bits == 0
    end
  end

  class Lowering
    # Kinds of division, by opcode: the width, whether signed, and whether the
    # result is the remainder.
    private DIVISIONS = {
      AST::Opcode::I32DivS => {32, true, false}, AST::Opcode::I32DivU => {32, false, false},
      AST::Opcode::I32RemS => {32, true, true}, AST::Opcode::I32RemU => {32, false, true},
      AST::Opcode::I64DivS => {64, true, false}, AST::Opcode::I64DivU => {64, false, false},
      AST::Opcode::I64RemS => {64, true, true}, AST::Opcode::I64RemU => {64, false, true},
    }

    # Lowers a division of register *a* by *constant*, whose operands were just
    # popped, to other instructions. Returns whether it did.
    private def lower_division(opcode : AST::Opcode, a : Int32, constant : UInt64) : Bool
      return false unless kind = DIVISIONS[opcode]?
      bits, signed, remainder = kind
      return false unless division = Division.by?(constant, bits, signed)
      # Intermediate results are above the operand, which is still needed.
      start = @top
      reserve(1)
      if remainder && division.power? && !signed
        @top = start
        emit_numeric(wide(bits, :and), a, IR::IMM, division.divisor - 1)
        return true
      end
      quotient = signed ? signed_quotient(division, a) : unsigned_quotient(division, a)
      if remainder
        product = if division.power?
                    compute(wide(bits, :shl), quotient, division.exponent.to_u64)
                  else
                    compute(wide(bits, :mul), quotient, division.divisor)
                  end
        @top = start
        emit_numeric(wide(bits, :sub), a, product)
      else
        @top = start
        if division.negative?
          zero = compute_constant(0_u64)
          # The last intermediate result is not the last instruction now.
          @top = start
          emit_numeric(wide(bits, :sub), zero, quotient)
        else
          @function.insts[-1] = @function.insts[-1].copy_with(dst: push(IR::RegClass::Int))
        end
      end
      true
    end

    # Emits the unsigned quotient of register *a* by *division* and returns the result register.
    private def unsigned_quotient(division : Division, a : Int32) : Int32
      bits = division.bits
      return compute(wide(bits, :shr_u), a, division.exponent.to_u64) if division.power?
      multiplier = division.multiplier.to_u64!
      if division.fits?
        return compute(AST::Opcode::I64ShrU, compute(AST::Opcode::I64Mul, a, multiplier), division.shift.to_u64) if bits == 32
        return compute(AST::Opcode::I64ShrU, multiply_high(a, multiplier, false), (division.shift - 64).to_u64)
      end
      # The highest bit of the multiplier adds the number itself, which could
      # overflow: the average of both does not.
      high = if bits == 32
               compute(AST::Opcode::I64ShrU, compute(AST::Opcode::I64Mul, a, multiplier & UInt32::MAX), 32_u64)
             else
               multiply_high(a, multiplier, false)
             end
      half = compute(wide(bits, :shr_u), compute_with(wide(bits, :sub), a, high), 1_u64)
      compute(wide(bits, :shr_u), compute_with(wide(bits, :add), half, high), (division.shift - bits - 1).to_u64)
    end

    # The quotient by the absolute value of the divisor, rounded towards zero.
    private def signed_quotient(division : Division, a : Int32) : Int32
      bits = division.bits
      if division.power?
        # Rounding down is right for negative numbers once this is added.
        missing = compute(wide(bits, :shr_u), compute(wide(bits, :shr_s), a, (bits - 1).to_u64), (bits - division.exponent).to_u64)
        return compute(wide(bits, :shr_s), compute_with(wide(bits, :add), a, missing), division.exponent.to_u64)
      end
      multiplier = division.multiplier.to_u64!
      if bits == 32
        product = compute(AST::Opcode::I64Mul, compute(AST::Opcode::I64ExtendI32S, a), multiplier)
        rounded = compute(AST::Opcode::I32WrapI64, compute(AST::Opcode::I64ShrS, product, division.shift.to_u64))
      else
        rounded = multiply_high(a, multiplier, true)
        # The multiplier counts as negative if its highest bit is set.
        rounded = compute_with(AST::Opcode::I64Add, rounded, a) if multiplier.bit(63) == 1
        rounded = compute(AST::Opcode::I64ShrS, rounded, (division.shift - 64).to_u64) if division.shift > 64
      end
      compute_with(wide(bits, :add), rounded, compute(wide(bits, :shr_u), a, (bits - 1).to_u64))
    end

    # Width-independent integer operations used when lowering constant divisions.
    private enum Operation
      Add
      Sub
      Mul
      And
      Shl
      ShrS
      ShrU
    end

    # Returns the 32-bit or 64-bit `AST::Opcode` for *operation* according to *bits*.
    private def wide(bits : Int32, operation : Operation) : AST::Opcode
      narrow, wide = case operation
                     in .add?   then {AST::Opcode::I32Add, AST::Opcode::I64Add}
                     in .sub?   then {AST::Opcode::I32Sub, AST::Opcode::I64Sub}
                     in .mul?   then {AST::Opcode::I32Mul, AST::Opcode::I64Mul}
                     in .and?   then {AST::Opcode::I32And, AST::Opcode::I64And}
                     in .shl?   then {AST::Opcode::I32Shl, AST::Opcode::I64Shl}
                     in .shr_s? then {AST::Opcode::I32ShrS, AST::Opcode::I64ShrS}
                     in .shr_u? then {AST::Opcode::I32ShrU, AST::Opcode::I64ShrU}
                     end
      bits == 32 ? narrow : wide
    end

    # A new register for an intermediate result, which nothing on the stack has.
    private def intermediate : Int32
      new_register(IR::RegClass::Int, @top).tap { reserve(1) }
    end

    # Emits a unary or immediate numeric *opcode* on *a* into a fresh intermediate register.
    private def compute(opcode : AST::Opcode, a : Int32, imm : UInt64? = nil) : Int32
      intermediate.tap do |dst|
        emit(IR::Op::Numeric, dst: dst, a: a, b: imm ? IR::IMM : IR::NONE, imm: imm || 0_u64, code: opcode.value.to_u32)
      end
    end

    # Emits a binary numeric *opcode* on registers *a* and *b* into a fresh intermediate register.
    private def compute_with(opcode : AST::Opcode, a : Int32, b : Int32) : Int32
      intermediate.tap { |dst| emit(IR::Op::Numeric, dst: dst, a: a, b: b, code: opcode.value.to_u32) }
    end

    # Materializes integer constant *value* into a fresh intermediate register.
    private def compute_constant(value : UInt64) : Int32
      intermediate.tap { |dst| emit(IR::Op::Const, dst: dst, imm: value) }
    end

    # Emits a high-half 64-bit multiply of *a* by *multiplier* into a fresh intermediate register.
    private def multiply_high(a : Int32, multiplier : UInt64, signed : Bool) : Int32
      intermediate.tap { |dst| emit(IR::Op::MultiplyHigh, dst: dst, a: a, imm: multiplier, flag: signed) }
    end
  end
end
