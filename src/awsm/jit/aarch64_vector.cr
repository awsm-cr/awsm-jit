require "./aarch64"

module Awsm::JIT
  # :nodoc:
  class CodeGen::AArch64
    # Operand order and encoding of instructions that take two vectors.
    private record Same, u : Int32, size : Int32, op : Int32, swap : Bool = false, negate : Bool = false

    # Table of NEON "three same" encodings indexed by `AST::SimdOpcode`.
    private SAME = begin
      table = {} of AST::SimdOpcode => Same
      {% for shape, size in {"I8x16" => 0, "I16x8" => 1, "I32x4" => 2, "I64x2" => 3} %}
        table[AST::SimdOpcode::{{shape.id}}Eq] = Same.new(1, {{size}}, 0x11)
        table[AST::SimdOpcode::{{shape.id}}Ne] = Same.new(1, {{size}}, 0x11, negate: true)
        table[AST::SimdOpcode::{{shape.id}}GtS] = Same.new(0, {{size}}, 0x06)
        table[AST::SimdOpcode::{{shape.id}}LtS] = Same.new(0, {{size}}, 0x06, swap: true)
        table[AST::SimdOpcode::{{shape.id}}GeS] = Same.new(0, {{size}}, 0x07)
        table[AST::SimdOpcode::{{shape.id}}LeS] = Same.new(0, {{size}}, 0x07, swap: true)
        table[AST::SimdOpcode::{{shape.id}}Add] = Same.new(0, {{size}}, 0x10)
        table[AST::SimdOpcode::{{shape.id}}Sub] = Same.new(1, {{size}}, 0x10)
        {% if size < 3 %}
          table[AST::SimdOpcode::{{shape.id}}GtU] = Same.new(1, {{size}}, 0x06)
          table[AST::SimdOpcode::{{shape.id}}LtU] = Same.new(1, {{size}}, 0x06, swap: true)
          table[AST::SimdOpcode::{{shape.id}}GeU] = Same.new(1, {{size}}, 0x07)
          table[AST::SimdOpcode::{{shape.id}}LeU] = Same.new(1, {{size}}, 0x07, swap: true)
          table[AST::SimdOpcode::{{shape.id}}MaxS] = Same.new(0, {{size}}, 0x0C)
          table[AST::SimdOpcode::{{shape.id}}MaxU] = Same.new(1, {{size}}, 0x0C)
          table[AST::SimdOpcode::{{shape.id}}MinS] = Same.new(0, {{size}}, 0x0D)
          table[AST::SimdOpcode::{{shape.id}}MinU] = Same.new(1, {{size}}, 0x0D)
        {% end %}
        {% if size < 2 %}
          table[AST::SimdOpcode::{{shape.id}}AddSatS] = Same.new(0, {{size}}, 0x01)
          table[AST::SimdOpcode::{{shape.id}}AddSatU] = Same.new(1, {{size}}, 0x01)
          table[AST::SimdOpcode::{{shape.id}}SubSatS] = Same.new(0, {{size}}, 0x05)
          table[AST::SimdOpcode::{{shape.id}}SubSatU] = Same.new(1, {{size}}, 0x05)
          table[AST::SimdOpcode::{{shape.id}}AvgrU] = Same.new(1, {{size}}, 0x02)
        {% end %}
      {% end %}
      table[AST::SimdOpcode::I16x8Mul] = Same.new(0, 1, 0x13)
      table[AST::SimdOpcode::I32x4Mul] = Same.new(0, 2, 0x13)
      table[AST::SimdOpcode::I16x8Q15mulrSatS] = Same.new(1, 1, 0x16)
      table[AST::SimdOpcode::I16x8RelaxedQ15mulrS] = Same.new(1, 1, 0x16)
      # For floating point, bit 1 of the size is part of the operation.
      {% for shape, size in {"F32x4" => 0, "F64x2" => 1} %}
        table[AST::SimdOpcode::{{shape.id}}Eq] = Same.new(0, {{size}}, 0x1C)
        table[AST::SimdOpcode::{{shape.id}}Ne] = Same.new(0, {{size}}, 0x1C, negate: true)
        table[AST::SimdOpcode::{{shape.id}}Gt] = Same.new(1, {{size}} | 2, 0x1C)
        table[AST::SimdOpcode::{{shape.id}}Lt] = Same.new(1, {{size}} | 2, 0x1C, swap: true)
        table[AST::SimdOpcode::{{shape.id}}Ge] = Same.new(1, {{size}}, 0x1C)
        table[AST::SimdOpcode::{{shape.id}}Le] = Same.new(1, {{size}}, 0x1C, swap: true)
        table[AST::SimdOpcode::{{shape.id}}Add] = Same.new(0, {{size}}, 0x1A)
        table[AST::SimdOpcode::{{shape.id}}Sub] = Same.new(0, {{size}} | 2, 0x1A)
        table[AST::SimdOpcode::{{shape.id}}Mul] = Same.new(1, {{size}}, 0x1B)
        table[AST::SimdOpcode::{{shape.id}}Div] = Same.new(1, {{size}}, 0x1F)
        table[AST::SimdOpcode::{{shape.id}}Min] = Same.new(0, {{size}} | 2, 0x1E)
        table[AST::SimdOpcode::{{shape.id}}Max] = Same.new(0, {{size}}, 0x1E)
        table[AST::SimdOpcode::{{shape.id}}RelaxedMin] = Same.new(0, {{size}} | 2, 0x1E)
        table[AST::SimdOpcode::{{shape.id}}RelaxedMax] = Same.new(0, {{size}}, 0x1E)
      {% end %}
      table
    end

    # Encoding of instructions that take one vector: `u`, size, and operation.
    private MISC = begin
      table = {
        AST::SimdOpcode::I8x16Popcnt               => {0, 0, 0x05},
        AST::SimdOpcode::I16x8ExtaddPairwiseI8x16S => {0, 0, 0x02},
        AST::SimdOpcode::I16x8ExtaddPairwiseI8x16U => {1, 0, 0x02},
        AST::SimdOpcode::I32x4ExtaddPairwiseI16x8S => {0, 1, 0x02},
        AST::SimdOpcode::I32x4ExtaddPairwiseI16x8U => {1, 1, 0x02},
        AST::SimdOpcode::I32x4TruncSatF32x4S       => {0, 2, 0x1B},
        AST::SimdOpcode::I32x4TruncSatF32x4U       => {1, 2, 0x1B},
        AST::SimdOpcode::I32x4RelaxedTruncF32x4S   => {0, 2, 0x1B},
        AST::SimdOpcode::I32x4RelaxedTruncF32x4U   => {1, 2, 0x1B},
        AST::SimdOpcode::F32x4ConvertI32x4S        => {0, 0, 0x1D},
        AST::SimdOpcode::F32x4ConvertI32x4U        => {1, 0, 0x1D},
      }
      {% for shape, size in {"I8x16" => 0, "I16x8" => 1, "I32x4" => 2, "I64x2" => 3} %}
        table[AST::SimdOpcode::{{shape.id}}Abs] = {0, {{size}}, 0x0B}
        table[AST::SimdOpcode::{{shape.id}}Neg] = {1, {{size}}, 0x0B}
      {% end %}
      {% for shape, size in {"F32x4" => 0, "F64x2" => 1} %}
        table[AST::SimdOpcode::{{shape.id}}Abs] = {0, {{size}} | 2, 0x0F}
        table[AST::SimdOpcode::{{shape.id}}Neg] = {1, {{size}} | 2, 0x0F}
        table[AST::SimdOpcode::{{shape.id}}Sqrt] = {1, {{size}} | 2, 0x1F}
        table[AST::SimdOpcode::{{shape.id}}Ceil] = {0, {{size}} | 2, 0x18}
        table[AST::SimdOpcode::{{shape.id}}Floor] = {0, {{size}}, 0x19}
        table[AST::SimdOpcode::{{shape.id}}Trunc] = {0, {{size}} | 2, 0x19}
        table[AST::SimdOpcode::{{shape.id}}Nearest] = {0, {{size}}, 0x18}
      {% end %}
      table
    end

    # `dst` never shares a register with an operand.
    private def vector(inst : IR::Inst, dst : UInt32) : Nil
      opcode = AST::SimdOpcode.new(inst.code)
      a = use(inst.a, 0)
      b = inst.b >= 0 ? use(inst.b, 1) : ZR
      if same = SAME[opcode]?
        a, b = b, a if same.swap
        masm.simd_same(same.u, same.size, same.op, dst, a, b)
        masm.vnot(dst, dst) if same.negate
      elsif misc = MISC[opcode]?
        masm.simd_misc(misc[0], misc[1], misc[2], dst, a)
      else
        vector_special(opcode, inst, dst, a, b)
      end
    end

    # Log2 of the lane size of an opcode's result, from its text name.
    private def lane_size(opcode : AST::SimdOpcode) : Int32
      name = opcode.to_name
      case name
      when .starts_with?("i8x16")                         then 0
      when .starts_with?("i16x8")                         then 1
      when .starts_with?("i32x4"), .starts_with?("f32x4") then 2
      else                                                     3
      end
    end

    # Emits NEON code for SIMD *opcode* that is not covered by `SAME` or `MISC`.
    private def vector_special(opcode : AST::SimdOpcode, inst : IR::Inst, dst : UInt32, a : UInt32, b : UInt32) : Nil
      size = lane_size(opcode)
      case opcode
      when .i8x16_splat?, .i16x8_splat?, .i32x4_splat?, .i64x2_splat?
        masm.dup(size, dst, a)
      when .f32x4_splat?, .f64x2_splat?
        masm.dup_lane(size, dst, a, 0)
      when .i8x16_extract_lane_s?, .i16x8_extract_lane_s?
        masm.smov(size, dst, a, inst.aux)
      when .i8x16_extract_lane_u?, .i16x8_extract_lane_u?, .i32x4_extract_lane?, .i64x2_extract_lane?
        masm.umov(size, dst, a, inst.aux)
      when .f32x4_extract_lane?, .f64x2_extract_lane?
        masm.dup_lane(size, dst, a, inst.aux)
      when .i8x16_replace_lane?, .i16x8_replace_lane?, .i32x4_replace_lane?, .i64x2_replace_lane?
        masm.vmov(dst, a)
        masm.ins(size, dst, inst.aux, b)
      when .f32x4_replace_lane?, .f64x2_replace_lane?
        masm.vmov(dst, a)
        masm.ins_lane(size, dst, inst.aux, b, 0)
      when .i8x16_swizzle?, .i8x16_relaxed_swizzle?
        masm.tbl(dst, a, b)
      when .v128_not?    then masm.vnot(dst, a)
      when .v128_and?    then masm.vand(dst, a, b)
      when .v128_andnot? then masm.vbic(dst, a, b)
      when .v128_or?     then masm.vorr(dst, a, b)
      when .v128_xor?    then masm.veor(dst, a, b)
      when .v128_bitselect?, .i8x16_relaxed_laneselect?, .i16x8_relaxed_laneselect?,
           .i32x4_relaxed_laneselect?, .i64x2_relaxed_laneselect?
        # The mask is loaded into the same scratch register as the result.
        mask = use(inst.c, 2)
        masm.vmov(dst, mask) unless mask == dst
        masm.vbsl(dst, a, b)
      when .f32x4_pmin?, .f64x2_pmin? then pick(size, dst, a, b, a, b)
      when .f32x4_pmax?, .f64x2_pmax? then pick(size, dst, b, a, a, b)
      when .f32x4_relaxed_madd?, .f64x2_relaxed_madd?
        multiply_add(size - 2, inst, dst, a, b)
      when .f32x4_relaxed_nmadd?, .f64x2_relaxed_nmadd?
        multiply_add(size - 2 | 2, inst, dst, a, b)
      when .v128_any_true?
        masm.simd_across(1, 0, 0x0A, V0, a)
        masm.fmov_to_int(false, dst, V0)
        masm.cmp_imm(false, dst, 0_u64)
        masm.cset(dst, Cond::NE)
      when .i64x2_all_true?
        masm.simd_misc(0, 3, 0x09, V0, a)
        masm.simd_across(1, 2, 0x0A, V0, V0)
        masm.fmov_to_int(false, dst, V0)
        masm.cmp_imm(false, dst, 0_u64)
        masm.cset(dst, Cond::EQ)
      when .i8x16_all_true?, .i16x8_all_true?, .i32x4_all_true?
        masm.simd_across(1, size, 0x1A, V0, a)
        masm.fmov_to_int(false, dst, V0)
        masm.cmp_imm(false, dst, 0_u64)
        masm.cset(dst, Cond::NE)
      when .i8x16_bitmask?, .i16x8_bitmask?, .i32x4_bitmask?, .i64x2_bitmask?
        bitmask(size, dst, a)
      when .i8x16_narrow_i16x8_s?, .i16x8_narrow_i32x4_s? then narrow(0, 0x14, size, dst, a, b)
      when .i8x16_narrow_i16x8_u?, .i16x8_narrow_i32x4_u? then narrow(1, 0x12, size, dst, a, b)
      when .i8x16_shl?, .i16x8_shl?, .i32x4_shl?, .i64x2_shl?
        shift(1, size, dst, a, b, left: true)
      when .i8x16_shr_s?, .i16x8_shr_s?, .i32x4_shr_s?, .i64x2_shr_s?
        shift(0, size, dst, a, b, left: false)
      when .i8x16_shr_u?, .i16x8_shr_u?, .i32x4_shr_u?, .i64x2_shr_u?
        shift(1, size, dst, a, b, left: false)
      when .i16x8_extend_low_i8x16_s?, .i32x4_extend_low_i16x8_s?, .i64x2_extend_low_i32x4_s?
        masm.simd_shift_imm(0, 4 << size, 0x14, dst, a, q: false)
      when .i16x8_extend_high_i8x16_s?, .i32x4_extend_high_i16x8_s?, .i64x2_extend_high_i32x4_s?
        masm.simd_shift_imm(0, 4 << size, 0x14, dst, a)
      when .i16x8_extend_low_i8x16_u?, .i32x4_extend_low_i16x8_u?, .i64x2_extend_low_i32x4_u?
        masm.simd_shift_imm(1, 4 << size, 0x14, dst, a, q: false)
      when .i16x8_extend_high_i8x16_u?, .i32x4_extend_high_i16x8_u?, .i64x2_extend_high_i32x4_u?
        masm.simd_shift_imm(1, 4 << size, 0x14, dst, a)
      when .i16x8_extmul_low_i8x16_s?, .i32x4_extmul_low_i16x8_s?, .i64x2_extmul_low_i32x4_s?
        masm.simd_diff(0, size - 1, 0x0C, dst, a, b)
      when .i16x8_extmul_high_i8x16_s?, .i32x4_extmul_high_i16x8_s?, .i64x2_extmul_high_i32x4_s?
        masm.simd_diff(0, size - 1, 0x0C, dst, a, b, high: true)
      when .i16x8_extmul_low_i8x16_u?, .i32x4_extmul_low_i16x8_u?, .i64x2_extmul_low_i32x4_u?
        masm.simd_diff(1, size - 1, 0x0C, dst, a, b)
      when .i16x8_extmul_high_i8x16_u?, .i32x4_extmul_high_i16x8_u?, .i64x2_extmul_high_i32x4_u?
        masm.simd_diff(1, size - 1, 0x0C, dst, a, b, high: true)
      when .i32x4_dot_i16x8_s?, .i16x8_relaxed_dot_i8x16_i7x16_s?
        dot(size, dst, a, b)
      when .i32x4_relaxed_dot_i8x16_i7x16_add_s?
        dot(1, V0, a, b)
        masm.simd_misc(0, 1, 0x02, V0, V0) # saddlp
        masm.simd_same(0, 2, 0x10, dst, V0, use(inst.c, 2))
      when .i64x2_mul?
        2.times do |lane|
          masm.umov(3, T0, a, lane)
          masm.umov(3, T1, b, lane)
          masm.mul(true, T0, T0, T1)
          masm.ins(3, dst, lane, T0)
        end
      when .i32x4_trunc_sat_f64x2_s_zero?, .i32x4_relaxed_trunc_f64x2_s_zero?
        masm.simd_misc(0, 3, 0x1B, V0, a)
        masm.simd_misc(0, 2, 0x14, dst, V0, q: false)
      when .i32x4_trunc_sat_f64x2_u_zero?, .i32x4_relaxed_trunc_f64x2_u_zero?
        masm.simd_misc(1, 3, 0x1B, V0, a)
        masm.simd_misc(1, 2, 0x14, dst, V0, q: false)
      when .f64x2_convert_low_i32x4_s?
        masm.simd_shift_imm(0, 32, 0x14, V0, a, q: false)
        masm.simd_misc(0, 1, 0x1D, dst, V0)
      when .f64x2_convert_low_i32x4_u?
        masm.simd_shift_imm(1, 32, 0x14, V0, a, q: false)
        masm.simd_misc(1, 1, 0x1D, dst, V0)
      when .f32x4_demote_f64x2_zero?
        masm.simd_misc(0, 1, 0x16, dst, a, q: false)
      when .f64x2_promote_low_f32x4?
        masm.simd_misc(0, 1, 0x17, dst, a, q: false)
      else
        raise "BUG: unexpected vector instruction #{opcode}"
      end
    end

    # dst = left > right ? on_true : on_false, for each lane, where the true
    # value is *b*.
    private def pick(size : Int32, dst : UInt32, left : UInt32, right : UInt32, a : UInt32, b : UInt32) : Nil
      masm.simd_same(1, size - 2 | 2, 0x1C, dst, left, right)
      masm.vbsl(dst, b, a)
    end

    # Emits a fused multiply-add or multiply-subtract (`fmla`/`fmls`) on *a*, *b*, and `inst.c`.
    private def multiply_add(size : Int32, inst : IR::Inst, dst : UInt32, a : UInt32, b : UInt32) : Nil
      masm.vmov(V0, use(inst.c, 2))
      masm.simd_same(0, size, 0x19, V0, a, b)
      masm.vmov(dst, V0)
    end

    # Emits a saturating narrow of *a* (low half) and *b* (high half) into *dst*.
    private def narrow(u : Int32, op : Int32, size : Int32, dst : UInt32, a : UInt32, b : UInt32) : Nil
      masm.simd_misc(u, size, op, dst, a, q: false)
      masm.simd_misc(u, size, op, dst, b)
    end

    # Emits a variable-count lane shift of *a* by *amount* modulo lane width.
    private def shift(u : Int32, size : Int32, dst : UInt32, a : UInt32, amount : UInt32, left : Bool) : Nil
      masm.and_imm(false, T0, amount, (8_u64 << size) - 1)
      masm.sub(false, T0, ZR, T0) unless left
      masm.dup(size, V0, T0)
      masm.simd_same(u, size, 0x08, dst, a, V0)
    end

    # Sums of the products of adjacent lanes.
    private def dot(size : Int32, dst : UInt32, a : UInt32, b : UInt32) : Nil
      masm.simd_diff(0, size - 1, 0x0C, V1, a, b, high: true)
      masm.simd_diff(0, size - 1, 0x0C, V0, a, b)
      masm.simd_same(0, size, 0x17, dst, V0, V1)
    end

    # Extracts the sign bit of each lane of *a* into the low bits of integer register *dst*.
    private def bitmask(size : Int32, dst : UInt32, a : UInt32) : Nil
      if size == 3
        masm.umov(3, T0, a, 0)
        masm.umov(3, T1, a, 1)
        masm.lsr_imm(true, T0, T0, 63)
        masm.lsr_imm(true, T1, T1, 63)
        masm.add_lsl(true, dst, T0, T1, 1)
        return
      end
      width = 8 << size
      masm.simd_shift_imm(0, 2 * width - (width - 1), 0x00, V0, a) # sshr
      low, high = case size
                  when 0 then {0x8040201008040201_u64, 0x8040201008040201_u64}
                  when 1 then {0x0008000400020001_u64, 0x0080004000200010_u64}
                  else        {0x0000000200000001_u64, 0x0000000800000004_u64}
                  end
      load_float_constant(IR::RegClass::Vector, V1, low, high)
      masm.vand(V0, V0, V1)
      if size == 0
        masm.dup_lane(3, V1, V0, 1)
        masm.permute(0, 3, V0, V0, V1)
        size = 1
      end
      masm.simd_across(0, size, 0x1B, V0, V0)
      masm.fmov_to_int(false, dst, V0)
    end

    # Emits `i8x16.shuffle` using `tbl` over one or two source vectors.
    private def shuffle(inst : IR::Inst, dst : UInt32) : Nil
      if source = only_source?(inst)
        load_float_constant(IR::RegClass::Vector, V1, inst.imm & LANES, inst.imm2 & LANES)
        return masm.tbl(dst, use(source, 0), V1, 1)
      end
      a, b = use(inst.a, 0), use(inst.b, 1)
      masm.vmov(V0, a)
      masm.vmov(V1, b)
      load_float_constant(IR::RegClass::Vector, dst, inst.imm, inst.imm2)
      masm.tbl(dst, V0, dst, 2)
    end
  end
end
