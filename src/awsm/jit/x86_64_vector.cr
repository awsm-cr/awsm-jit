require "./x86_64"

module Awsm::JIT
  # :nodoc:
  class CodeGen::X86_64
    # Encoding of an instruction that takes two vectors: its opcode, whether it
    # is in the `0F 38` map, its prefix otherwise, and whether the operands are
    # swapped or the result is inverted.
    private record Same, opcode : Int32, long : Bool = false, prefix : Prefix = Prefix::P66, swap : Bool = false,
      negate : Bool = false

    # Table of two-operand SSE vector encodings indexed by `AST::SimdOpcode`.
    private SAME = begin
      table = {} of AST::SimdOpcode => Same
      {% for name, opcode in {
                               I8x16Add: 0xFC, I16x8Add: 0xFD, I32x4Add: 0xFE, I64x2Add: 0xD4,
                               I8x16Sub: 0xF8, I16x8Sub: 0xF9, I32x4Sub: 0xFA, I64x2Sub: 0xFB,
                               I8x16AddSatS: 0xEC, I16x8AddSatS: 0xED, I8x16AddSatU: 0xDC, I16x8AddSatU: 0xDD,
                               I8x16SubSatS: 0xE8, I16x8SubSatS: 0xE9, I8x16SubSatU: 0xD8, I16x8SubSatU: 0xD9,
                               I16x8Mul: 0xD5, I8x16MinU: 0xDA, I8x16MaxU: 0xDE, I16x8MinS: 0xEA, I16x8MaxS: 0xEE,
                               I8x16AvgrU: 0xE0, I16x8AvgrU: 0xE3, I32x4DotI16x8S: 0xF5,
                               I8x16NarrowI16x8S: 0x63, I8x16NarrowI16x8U: 0x67, I16x8NarrowI32x4S: 0x6B,
                               V128And: 0xDB, V128Or: 0xEB, V128Xor: 0xEF,
                             } %}
        table[AST::SimdOpcode::{{name}}] = Same.new({{opcode}})
      {% end %}
      {% for name, opcode in {
                               I8x16MinS: 0x38, I32x4MinS: 0x39, I16x8MinU: 0x3A, I32x4MinU: 0x3B,
                               I8x16MaxS: 0x3C, I32x4MaxS: 0x3D, I16x8MaxU: 0x3E, I32x4MaxU: 0x3F,
                               I32x4Mul: 0x40, I16x8NarrowI32x4U: 0x2B,
                             } %}
        table[AST::SimdOpcode::{{name}}] = Same.new({{opcode}}, long: true)
      {% end %}
      # Computes `~left & right`.
      table[AST::SimdOpcode::V128Andnot] = Same.new(0xDF, swap: true)
      {% for shape, i in %w[I8x16 I16x8 I32x4 I64x2] %}
        {% equal = [0x74, 0x75, 0x76, 0x29][i] %}
        {% greater = [0x64, 0x65, 0x66, 0x37][i] %}
        {% long = i == 3 %}
        table[AST::SimdOpcode::{{shape.id}}Eq] = Same.new({{equal}}, long: {{long}})
        table[AST::SimdOpcode::{{shape.id}}Ne] = Same.new({{equal}}, long: {{long}}, negate: true)
        table[AST::SimdOpcode::{{shape.id}}GtS] = Same.new({{greater}}, long: {{long}})
        table[AST::SimdOpcode::{{shape.id}}LtS] = Same.new({{greater}}, long: {{long}}, swap: true)
        table[AST::SimdOpcode::{{shape.id}}LeS] = Same.new({{greater}}, long: {{long}}, negate: true)
        table[AST::SimdOpcode::{{shape.id}}GeS] = Same.new({{greater}}, long: {{long}}, swap: true, negate: true)
      {% end %}
      {% for shape, prefix in {F32x4: "None", F64x2: "P66"} %}
        {% for name, opcode in {Add: 0x58, Sub: 0x5C, Mul: 0x59, Div: 0x5E} %}
          table[AST::SimdOpcode::{{shape}}{{name}}] = Same.new({{opcode}}, prefix: Prefix::{{prefix.id}})
        {% end %}
        # These return the second operand unless the first is strictly less or
        # greater, which is what the pseudo-minimum of swapped operands is.
        {% for name, opcode in {Pmin: 0x5D, Pmax: 0x5F, RelaxedMin: 0x5D, RelaxedMax: 0x5F} %}
          table[AST::SimdOpcode::{{shape}}{{name}}] = Same.new({{opcode}}, prefix: Prefix::{{prefix.id}}, swap: true)
        {% end %}
      {% end %}
      table
    end

    # Predicate of `cmpps` and whether to swap the operands.
    private FLOAT_COMPARISONS = begin
      table = {} of AST::SimdOpcode => {Int32, Bool}
      {% for shape in %w[F32x4 F64x2] %}
        table[AST::SimdOpcode::{{shape.id}}Eq] = {0, false}
        table[AST::SimdOpcode::{{shape.id}}Ne] = {4, false}
        table[AST::SimdOpcode::{{shape.id}}Lt] = {1, false}
        table[AST::SimdOpcode::{{shape.id}}Le] = {2, false}
        table[AST::SimdOpcode::{{shape.id}}Gt] = {1, true}
        table[AST::SimdOpcode::{{shape.id}}Ge] = {2, true}
      {% end %}
      table
    end

    # Copies vector register *src* to *dst* unless they are the same register.
    private def copy(dst : UInt32, src : UInt32) : Nil
      masm.movaps(dst, src) unless dst == src
    end

    # `dst` never shares a register with an operand, except for the third.
    private def vector(inst : IR::Inst, dst : UInt32) : Nil
      opcode = AST::SimdOpcode.new(inst.code)
      a = use(inst.a, 0)
      b = inst.b >= 0 ? use(inst.b, 1) : 0_u32
      if same = SAME[opcode]?
        a, b = b, a if same.swap
        copy(dst, a)
        same.long ? masm.sse38(same.opcode, dst, b) : masm.sse(same.prefix, same.opcode, dst, b)
        invert(dst) if same.negate
      elsif comparison = FLOAT_COMPARISONS[opcode]?
        predicate, swap = comparison
        a, b = b, a if swap
        copy(dst, a)
        compare_lanes(opcode.value >= AST::SimdOpcode::F64x2Eq.value, dst, b, predicate)
      else
        vector_special(opcode, inst, dst, a, b)
      end
    end

    # Bitwise-inverts all 128 bits of vector register *dst*.
    private def invert(dst : UInt32) : Nil
      ones(V0)
      p66(0xEF, dst, V0)
    end

    # Emits packed floating-point comparison (`cmpps`/`cmppd`) with *predicate*.
    private def compare_lanes(double : Bool, dst : UInt32, b : UInt32, predicate : Int32) : Nil
      masm.sse_imm(packed(double), 0xC2, dst, b, predicate)
    end

    # Returns the SSE prefix for packed single-precision (`None`) or double-precision (`P66`).
    private def packed(double : Bool) : Prefix
      double ? Prefix::P66 : Prefix::None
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

    # Opcode in the `0F 38` map that widens lanes of the given size.
    private def extension(size : Int32, signed : Bool) : Int32
      {0x20, 0x23, 0x25}[size] + (signed ? 0 : 0x10)
    end

    # Emits `pshufd` on *src* into *dst* with immediate lane permutation *order*.
    private def shuffle_dwords(dst : UInt32, src : UInt32, order : Int32) : Nil
      masm.sse_imm(Prefix::P66, 0x70, dst, src, order)
    end

    # Copies the low bits of an integer register to every lane.
    private def splat(size : Int32, dst : UInt32, a : UInt32) : Nil
      p66(0x6E, dst, a, wide: size == 3)
      case size
      when 0
        p66(0xEF, V0, V0)
        masm.sse38(0x00, dst, V0) # pshufb
      when 1
        masm.sse_imm(Prefix::F2, 0x70, dst, dst, 0) # pshuflw
        p66(0x6C, dst, dst)                         # punpcklqdq
      when 2 then shuffle_dwords(dst, dst, 0)
      else        p66(0x6C, dst, dst)
      end
    end

    # Inserts *src* into *lane* of *dst* for log2 lane width *size*.
    private def insert(size : Int32, dst : UInt32, lane : Int32, src : Asm::X86_64::Operand) : Nil
      case size
      when 0 then masm.sse3a(0x20, dst, src, lane)
      when 1 then masm.sse_imm(Prefix::P66, 0xC4, dst, src, lane)
      else        masm.sse3a(0x22, dst, src, lane, wide: size == 3)
      end
    end

    # Extracts *lane* of *src* into integer register *dst* for log2 lane width *size*.
    private def extract(size : Int32, dst : UInt32, src : UInt32, lane : Int32) : Nil
      case size
      when 0 then masm.sse3a(0x14, src, dst, lane)
      when 1 then masm.sse_imm(Prefix::P66, 0xC5, dst, src, lane)
      else        masm.sse3a(0x16, src, dst, lane, wide: size == 3)
      end
    end

    # Emits SSE code for SIMD *opcode* that is not handled by `SAME` or `FLOAT_COMPARISONS`.
    private def vector_special(opcode : AST::SimdOpcode, inst : IR::Inst, dst : UInt32, a : UInt32, b : UInt32) : Nil
      size = lane_size(opcode)
      double = size == 3
      case opcode
      when .i8x16_splat?, .i16x8_splat?, .i32x4_splat?, .i64x2_splat?
        splat(size, dst, a)
      when .f32x4_splat? then shuffle_dwords(dst, a, 0x00)
      when .f64x2_splat? then shuffle_dwords(dst, a, 0x44)
      when .i8x16_extract_lane_s?, .i16x8_extract_lane_s?
        extract(size, dst, a, inst.aux)
        masm.movsx(false, 8 << size, dst, dst)
      when .i8x16_extract_lane_u?, .i16x8_extract_lane_u?, .i32x4_extract_lane?, .i64x2_extract_lane?
        extract(size, dst, a, inst.aux)
      when .f32x4_extract_lane? then shuffle_dwords(dst, a, inst.aux)
      when .f64x2_extract_lane? then shuffle_dwords(dst, a, inst.aux == 0 ? 0x44 : 0xEE)
      when .i8x16_replace_lane?, .i16x8_replace_lane?, .i32x4_replace_lane?, .i64x2_replace_lane?
        copy(dst, a)
        insert(size, dst, inst.aux, b)
      when .f32x4_replace_lane?
        copy(dst, a)
        masm.sse3a(0x21, dst, b, inst.aux << 4) # insertps
      when .f64x2_replace_lane?
        copy(dst, a)
        # movsd or unpcklpd
        inst.aux == 0 ? masm.sse(Prefix::F2, 0x10, dst, b) : p66(0x14, dst, b)
      when .i8x16_swizzle?, .i8x16_relaxed_swizzle?
        # Indices above 15 must select zero, which takes their highest bit.
        load_float_constant(IR::RegClass::Vector, V0, 0x7070707070707070_u64, 0x7070707070707070_u64)
        p66(0xDC, V0, b) # paddusb
        copy(dst, a)
        masm.sse38(0x00, dst, V0) # pshufb
      when .v128_not?
        ones(dst)
        p66(0xEF, dst, a)
      when .v128_bitselect?, .i8x16_relaxed_laneselect?, .i16x8_relaxed_laneselect?,
           .i32x4_relaxed_laneselect?, .i64x2_relaxed_laneselect?
        copy(V0, use(inst.c, 2))
        copy(V1, V0)
        p66(0xDB, V0, a)
        p66(0xDF, V1, b)
        p66(0xEB, V0, V1)
        copy(dst, V0)
      when .f32x4_relaxed_madd?, .f64x2_relaxed_madd?
        copy(V0, a)
        masm.sse(packed(double), 0x59, V0, b)
        masm.sse(packed(double), 0x58, V0, use(inst.c, 2))
        copy(dst, V0)
      when .f32x4_relaxed_nmadd?, .f64x2_relaxed_nmadd?
        copy(V0, a)
        masm.sse(packed(double), 0x59, V0, b)
        copy(V1, use(inst.c, 2))
        masm.sse(packed(double), 0x5C, V1, V0)
        copy(dst, V1)
      when .f32x4_min?, .f64x2_min? then minimum_lanes(double, dst, a, b)
      when .f32x4_max?, .f64x2_max? then maximum_lanes(double, dst, a, b)
      when .v128_any_true?
        masm.sse38(0x17, a, a) # ptest
        set_if(Cond::NE, dst)
      when .i8x16_all_true?, .i16x8_all_true?, .i32x4_all_true?, .i64x2_all_true?
        p66(0xEF, V0, V0)
        size == 3 ? masm.sse38(0x29, V0, a) : p66(0x74 + size, V0, a)
        masm.sse38(0x17, V0, V0)
        set_if(Cond::E, dst)
      when .i8x16_bitmask? then p66(0xD7, dst, a)
      when .i16x8_bitmask?
        copy(V0, a)
        p66(0xEF, V1, V1)
        p66(0x63, V0, V1) # packsswb
        p66(0xD7, dst, V0)
      when .i32x4_bitmask?, .i64x2_bitmask?
        masm.sse(packed(double), 0x50, dst, a)
      when .i8x16_lt_u?, .i16x8_lt_u?, .i32x4_lt_u?, .i8x16_gt_u?, .i16x8_gt_u?, .i32x4_gt_u?,
           .i8x16_le_u?, .i16x8_le_u?, .i32x4_le_u?, .i8x16_ge_u?, .i16x8_ge_u?, .i32x4_ge_u?
        compare_unsigned(opcode, size, dst, a, b)
      when .i8x16_shl?, .i16x8_shl?, .i32x4_shl?, .i64x2_shl?         then shift(Shift::Shl, size, dst, a, b)
      when .i8x16_shr_s?, .i16x8_shr_s?, .i32x4_shr_s?, .i64x2_shr_s? then shift(Shift::Sar, size, dst, a, b)
      when .i8x16_shr_u?, .i16x8_shr_u?, .i32x4_shr_u?, .i64x2_shr_u? then shift(Shift::Shr, size, dst, a, b)
      when .i8x16_abs?, .i16x8_abs?, .i32x4_abs?                      then masm.sse38(0x1C + size, dst, a)
      when .i64x2_abs?
        p66(0xEF, V0, V0)
        masm.sse38(0x37, V0, a) # pcmpgtq
        copy(dst, a)
        p66(0xEF, dst, V0)
        p66(0xFB, dst, V0) # psubq
      when .i8x16_neg?, .i16x8_neg?, .i32x4_neg?, .i64x2_neg?
        p66(0xEF, dst, dst)
        p66(0xF8 + size, dst, a)
      when .i8x16_popcnt? then count_lanes(dst, a)
      when .f32x4_abs?, .f64x2_abs?
        sign_mask(double, dst)
        p66(0xDF, dst, a)
      when .f32x4_neg?, .f64x2_neg?
        sign_mask(double, dst)
        p66(0xEF, dst, a)
      when .f32x4_sqrt?, .f64x2_sqrt?       then masm.sse(packed(double), 0x51, dst, a)
      when .f32x4_ceil?, .f64x2_ceil?       then round(double, 2, dst, a)
      when .f32x4_floor?, .f64x2_floor?     then round(double, 1, dst, a)
      when .f32x4_trunc?, .f64x2_trunc?     then round(double, 3, dst, a)
      when .f32x4_nearest?, .f64x2_nearest? then round(double, 0, dst, a)
      when .i64x2_mul?                      then multiply_wide(dst, a, b)
      when .i16x8_q15mulr_sat_s?, .i16x8_relaxed_q15mulr_s?
        copy(dst, a)
        masm.sse38(0x0B, dst, b) # pmulhrsw
        # Only the product of the lowest numbers comes out as 0x8000.
        ones(V0)
        shift_lanes(Shift::Shl, 1, V0, 15)
        p66(0x75, V0, dst)
        p66(0xEF, dst, V0)
      when .i16x8_relaxed_dot_i8x16_i7x16_s?
        copy(dst, b)
        masm.sse38(0x04, dst, a) # pmaddubsw
      when .i32x4_relaxed_dot_i8x16_i7x16_add_s?
        copy(V0, b)
        masm.sse38(0x04, V0, a)
        ones(V1)
        shift_lanes(Shift::Shr, 1, V1, 15)
        p66(0xF5, V0, V1) # pmaddwd
        p66(0xFE, V0, use(inst.c, 2))
        copy(dst, V0)
      when .i16x8_extadd_pairwise_i8x16_s?, .i16x8_extadd_pairwise_i8x16_u?
        ones(V0)
        masm.sse38(0x1C, V0, V0) # pabsb
        if opcode.i16x8_extadd_pairwise_i8x16_s?
          copy(dst, V0)
          masm.sse38(0x04, dst, a)
        else
          copy(dst, a)
          masm.sse38(0x04, dst, V0)
        end
      when .i32x4_extadd_pairwise_i16x8_s?
        ones(V0)
        shift_lanes(Shift::Shr, 1, V0, 15)
        copy(dst, a)
        p66(0xF5, dst, V0)
      when .i32x4_extadd_pairwise_i16x8_u?
        copy(V0, a)
        shift_lanes(Shift::Shl, 2, V0, 16)
        shift_lanes(Shift::Shr, 2, V0, 16)
        copy(dst, a)
        shift_lanes(Shift::Shr, 2, dst, 16)
        p66(0xFE, dst, V0)
      else
        vector_widening(opcode, size, dst, a, b)
      end
    end

    # Emits SSE code for conversion, truncation, widening, and extending-multiply SIMD opcodes.
    private def vector_widening(opcode : AST::SimdOpcode, size : Int32, dst : UInt32, a : UInt32, b : UInt32) : Nil
      name = opcode.to_name
      signed = name.ends_with?("_s")
      case opcode
      when .f32x4_convert_i32x4_s? then masm.sse(Prefix::None, 0x5B, dst, a)
      when .f32x4_convert_i32x4_u?
        # Both halves convert exactly, so only the sum is rounded.
        copy(V0, a)
        shift_lanes(Shift::Shl, 2, V0, 16)
        shift_lanes(Shift::Shr, 2, V0, 16)
        masm.sse(Prefix::None, 0x5B, V0, V0)
        copy(dst, a)
        shift_lanes(Shift::Shr, 2, dst, 16)
        masm.sse(Prefix::None, 0x5B, dst, dst)
        splat_constant(V1, 65536_f32)
        masm.sse(Prefix::None, 0x59, dst, V1)
        masm.sse(Prefix::None, 0x58, dst, V0)
      when .f64x2_convert_low_i32x4_s? then masm.sse(Prefix::F3, 0xE6, dst, a)
      when .f64x2_convert_low_i32x4_u?
        # Makes the lanes the low bits of 2 ** 52 + lane.
        load_float_constant(IR::RegClass::Vector, V0, 0x4330000043300000_u64, 0x4330000043300000_u64)
        copy(dst, a)
        p66(0x62, dst, V0) # punpckldq
        splat_constant(V1, 2.0 ** 52)
        p66(0x5C, dst, V1)
      when .f32x4_demote_f64x2_zero?     then p66(0x5A, dst, a)
      when .f64x2_promote_low_f32x4?     then masm.sse(Prefix::None, 0x5A, dst, a)
      when .i32x4_relaxed_trunc_f32x4_s? then masm.sse(Prefix::F3, 0x5B, dst, a)
      when .i32x4_trunc_sat_f32x4_s?
        copy(V1, a)
        compare_lanes(false, V1, V1, 0)
        p66(0xDB, V1, a) # NaN becomes zero
        splat_constant(V0, 2_f32 ** 31)
        compare_lanes(false, V0, V1, 2)
        masm.sse(Prefix::F3, 0x5B, dst, V1)
        # Turns the lowest number into the highest where it was too large.
        p66(0xEF, dst, V0)
      when .i32x4_trunc_sat_f32x4_u?, .i32x4_relaxed_trunc_f32x4_u?
        truncate_unsigned(dst, a)
      when .i32x4_trunc_sat_f64x2_s_zero?, .i32x4_relaxed_trunc_f64x2_s_zero?
        copy(V0, a)
        compare_lanes(true, V0, V0, 0)
        splat_constant(V1, Int32::MAX.to_f64)
        p66(0xDB, V0, V1)
        copy(dst, a)
        p66(0x5D, dst, V0) # minpd, which takes the zero for NaN
        p66(0xE6, dst, dst)
      when .i32x4_trunc_sat_f64x2_u_zero?, .i32x4_relaxed_trunc_f64x2_u_zero?
        p66(0xEF, V0, V0)
        copy(dst, a)
        p66(0x5F, dst, V0) # maxpd, which takes the zero for NaN
        splat_constant(V1, UInt32::MAX.to_f64)
        p66(0x5D, dst, V1)
        round(true, 3, dst, dst)
        splat_constant(V1, 2.0 ** 52)
        p66(0x58, dst, V1)
        masm.sse_imm(Prefix::None, 0xC6, dst, V0, 0x88) # shufps
      else
        high = name.includes?("_high_")
        if name.includes?("extend")
          extend_lanes(size - 1, signed, high, dst, a)
        elsif name.includes?("extmul")
          if size == 3
            order = high ? 0xFA : 0x50
            shuffle_dwords(dst, a, order)
            shuffle_dwords(V0, b, order)
            signed ? masm.sse38(0x28, dst, V0) : p66(0xF4, dst, V0)
          else
            extend_lanes(size - 1, signed, high, dst, a)
            extend_lanes(size - 1, signed, high, V0, b)
            size == 1 ? p66(0xD5, dst, V0) : masm.sse38(0x40, dst, V0)
          end
        else
          raise "BUG: unexpected vector instruction #{opcode}"
        end
      end
    end

    # Loads a 128-bit vector with *value* replicated across all four `f32` lanes.
    private def splat_constant(dst : UInt32, value : Float32) : Nil
      bits = value.unsafe_as(UInt32).to_u64
      bits |= bits << 32
      load_float_constant(IR::RegClass::Vector, dst, bits, bits)
    end

    # Loads a 128-bit vector with *value* replicated across both `f64` lanes.
    private def splat_constant(dst : UInt32, value : Float64) : Nil
      bits = value.unsafe_as(UInt64)
      load_float_constant(IR::RegClass::Vector, dst, bits, bits)
    end

    # Sign- or zero-extends the low or *high* half of *a* from log2 lane width *size* into *dst*.
    private def extend_lanes(size : Int32, signed : Bool, high : Bool, dst : UInt32, a : UInt32) : Nil
      if high
        shuffle_dwords(dst, a, 0xEE)
        a = dst
      end
      masm.sse38(extension(size, signed), dst, a)
    end

    # Emits `roundps`/`roundpd` on *a* into *dst* with IEEE rounding *mode*.
    private def round(double : Bool, mode : Int32, dst : UInt32, a : UInt32) : Nil
      masm.sse3a(double ? 0x09 : 0x08, dst, a, mode | 8)
    end

    # There are only signed comparisons, but there are unsigned minimums.
    private def compare_unsigned(opcode : AST::SimdOpcode, size : Int32, dst : UInt32, a : UInt32, b : UInt32) : Nil
      name = opcode.to_name
      least = name.ends_with?("le_u") || name.ends_with?("gt_u")
      copy(dst, a)
      if size == 0
        p66(least ? 0xDA : 0xDE, dst, b)
      else
        masm.sse38((least ? 0x3A : 0x3E) + size - 1, dst, b)
      end
      p66(0x74 + size, dst, a)
      invert(dst) if name.ends_with?("t_u")
    end

    # Shifts each lane of *a* by *amount* modulo lane width using *op*.
    private def shift(op : Shift, size : Int32, dst : UInt32, a : UInt32, amount : UInt32) : Nil
      masm.mov(false, T0, amount)
      masm.alu_imm(Alu::And, false, T0, (8 << size) - 1)
      return shift_bytes(op, dst, a) if size == 0
      p66(0x6E, V0, T0)
      copy(dst, a)
      return shift_lanes_by(op, size, dst, V0) unless size == 3 && op.sar?
      # Shifts in zeros, then extends the sign from its new place.
      sign_mask(true, V1)
      p66(0xD3, V1, V0)
      p66(0xD3, dst, V0)
      p66(0xEF, dst, V1)
      p66(0xFB, dst, V1)
    end

    # Shifts lanes by the number in vector register *count*.
    private def shift_lanes_by(op : Shift, size : Int32, dst : UInt32, count : UInt32) : Nil
      base = case op
             when .shl? then 0xF0
             when .shr? then 0xD0
             else            0xE0
             end
      p66(base + size, dst, count)
    end

    # Shifts bytes by T0, which the processor cannot do directly.
    private def shift_bytes(op : Shift, dst : UInt32, a : UInt32) : Nil
      if op.sar?
        copy(dst, a)
        p66(0x60, dst, a) # punpcklbw
        copy(V1, a)
        p66(0x68, V1, a) # punpckhbw
        masm.alu_imm(Alu::Add, false, T0, 8)
        p66(0x6E, V0, T0)
        shift_lanes_by(op, 1, dst, V0)
        shift_lanes_by(op, 1, V1, V0)
        p66(0x63, dst, V1) # packsswb
        return
      end
      p66(0x6E, V0, T0)
      copy(dst, a)
      shift_lanes_by(op, 1, dst, V0)
      # Clears the bits that came from the neighbor.
      ones(V1)
      shift_lanes_by(op, 1, V1, V0)
      shift_lanes(Shift::Shr, 1, V1, 8) if op.shr?
      p66(0xEF, V0, V0)
      masm.sse38(0x00, V1, V0)
      p66(0xDB, dst, V1)
    end

    # Looks up the number of bits of both halves of every byte.
    private def count_lanes(dst : UInt32, a : UInt32) : Nil
      low, high = 0x0302020102010100_u64, 0x0403030203020201_u64
      vector = IR::RegClass::Vector
      load_float_constant(vector, V0, 0x0F0F0F0F0F0F0F0F_u64, 0x0F0F0F0F0F0F0F0F_u64)
      copy(V1, a)
      shift_lanes(Shift::Shr, 1, V1, 4)
      p66(0xDB, V1, V0)
      p66(0xDB, V0, a)
      load_float_constant(vector, dst, low, high)
      masm.sse38(0x00, dst, V0)
      load_float_constant(vector, V0, low, high)
      masm.sse38(0x00, V0, V1)
      p66(0xFC, dst, V0)
    end

    # Emits `i64x2.mul` by decomposing each 64-bit product into 32-bit `pmuludq` parts.
    private def multiply_wide(dst : UInt32, a : UInt32, b : UInt32) : Nil
      copy(V0, a)
      shift_lanes(Shift::Shr, 3, V0, 32)
      p66(0xF4, V0, b) # pmuludq
      copy(V1, b)
      shift_lanes(Shift::Shr, 3, V1, 32)
      p66(0xF4, V1, a)
      p66(0xD4, V0, V1)
      shift_lanes(Shift::Shl, 3, V0, 32)
      copy(dst, a)
      p66(0xF4, dst, b)
      p66(0xD4, dst, V0)
    end

    # The processor's minimum depends on the order of the operands for zeros
    # and NaN, so both orders are combined.
    private def minimum_lanes(double : Bool, dst : UInt32, a : UInt32, b : UInt32) : Nil
      prefix = packed(double)
      copy(V0, b)
      masm.sse(prefix, 0x5D, V0, a)
      copy(dst, a)
      masm.sse(prefix, 0x5D, dst, b)
      masm.sse(prefix, 0x56, V0, dst) # or
      quiet(double, dst, V0) { masm.sse(prefix, 0x56, V0, dst) }
    end

    # Emits lane-wise WebAssembly floating-point maximum handling `-0.0` and NaN.
    private def maximum_lanes(double : Bool, dst : UInt32, a : UInt32, b : UInt32) : Nil
      prefix = packed(double)
      copy(V0, b)
      masm.sse(prefix, 0x5F, V0, a)
      copy(dst, a)
      masm.sse(prefix, 0x5F, dst, b)
      # Bits that depend on the order: the sign of zero, or all of a NaN.
      masm.sse(prefix, 0x57, dst, V0) # xor
      masm.sse(prefix, 0x56, V0, dst)
      masm.sse(prefix, 0x5C, V0, dst)
      quiet(double, dst, V0) { }
    end

    # dst = src with every NaN made canonical. Yields when *dst* is the mask of
    # NaNs.
    private def quiet(double : Bool, dst : UInt32, src : UInt32, &) : Nil
      compare_lanes(double, dst, src, 3)
      yield
      shift_lanes(Shift::Shr, double ? 3 : 2, dst, double ? 13 : 10)
      masm.sse(packed(double), 0x55, dst, src) # andn
    end

    # Emits saturating unsigned `i32x4` truncation of `f32x4` *a* into *dst*.
    private def truncate_unsigned(dst : UInt32, a : UInt32) : Nil
      p66(0xEF, V1, V1)
      copy(dst, a)
      masm.sse(Prefix::None, 0x5F, dst, V1) # maxps, which takes the zero for NaN
      splat_constant(V1, 2_f32 ** 31)
      # What is left above the signed range, converted with saturation.
      copy(V0, dst)
      masm.sse(Prefix::None, 0x5C, V0, V1)
      compare_lanes(false, V1, V0, 2)
      masm.sse(Prefix::F3, 0x5B, V0, V0)
      p66(0xEF, V0, V1)
      p66(0xEF, V1, V1)
      masm.sse38(0x3D, V0, V1) # pmaxsd
      masm.sse(Prefix::F3, 0x5B, dst, dst)
      p66(0xFE, dst, V0)
    end

    # Emits `i8x16.shuffle` using one or two `pshufb` instructions.
    private def shuffle(inst : IR::Inst, dst : UInt32) : Nil
      if source = only_source?(inst)
        copy(V0, use(source, 0))
        load_float_constant(IR::RegClass::Vector, V1, inst.imm & LANES, inst.imm2 & LANES)
        masm.sse38(0x00, V0, V1)
        return copy(dst, V0)
      end
      a, b = use(inst.a, 0), use(inst.b, 1)
      # A lane number with the highest bit set selects zero.
      load_float_constant(IR::RegClass::Vector, V1, lanes_below(inst.imm, 0), lanes_below(inst.imm2, 0))
      copy(V0, a)
      masm.sse38(0x00, V0, V1)
      load_float_constant(IR::RegClass::Vector, V1, lanes_below(inst.imm, 16), lanes_below(inst.imm2, 16))
      copy(dst, b)
      masm.sse38(0x00, dst, V1)
      p66(0xEB, dst, V0)
    end

    # Lane numbers relative to *first*, or 0x80 if they belong to the other
    # operand.
    private def lanes_below(lanes : UInt64, first : Int32) : UInt64
      result = 0_u64
      8.times do |i|
        lane = (lanes >> (8 * i) & 0xFF).to_i32 - first
        result |= (0 <= lane < 16 ? lane : 0x80).to_u64 << (8 * i)
      end
      result
    end
  end
end
