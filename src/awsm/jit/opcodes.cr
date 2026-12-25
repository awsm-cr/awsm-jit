require "./ir"

module Awsm::JIT
  # :nodoc:
  # Classification of the instructions that `IR::Op::Numeric`, `Load` and
  # `Store` carry as their `code`.
  module Numeric
    # Codes of saturating conversions follow those of `AST::Opcode`.
    SATURATING = 0x100_u32

    def self.saturating_code(opcode : AST::FcOpcode) : UInt32
      SATURATING + opcode.value.to_u32
    end

    def self.comparison?(code : UInt32) : Bool
      0x45 <= code <= 0x66
    end

    def self.binary?(opcode : AST::Opcode) : Bool
      case opcode.value
      when 0x46..0x4F, 0x51..0x66, 0x6A..0x78, 0x7C..0x8A, 0x92..0x98, 0xA0..0xA6
        true
      else
        false
      end
    end

    def self.store?(opcode : AST::Opcode) : Bool
      0x36 <= opcode.value <= 0x3E
    end

    # Register class of the value an instruction produces.
    def self.result_class(opcode : AST::Opcode) : IR::RegClass
      case opcode.value
      when 0x2A..0x2B, 0x8B..0xA6, 0xB2..0xBB, 0xBE..0xBF
        IR::RegClass::Float
      else
        IR::RegClass::Int
      end
    end
  end

  # :nodoc:
  # Classification of vector instructions.
  module Vector
    # Added to the `code` of vector instructions in `IR::Op::Load` and `Store`.
    ACCESS = 0x1000_u32

    # Number of operands and result of an instruction.
    record Shape, operands : Int32, result : IR::RegClass

    def self.store?(opcode : AST::SimdOpcode) : Bool
      opcode.v128_store? || AST::SimdOpcode::V128Store8Lane <= opcode <= AST::SimdOpcode::V128Store64Lane
    end

    def self.shape(opcode : AST::SimdOpcode) : Shape
      SHAPES[opcode.value]
    end

    private SHAPES = begin
      shapes = Array.new(AST::SimdOpcode.values.max_of(&.value) + 1, Shape.new(2, IR::RegClass::Vector))
      {% for constant in AST::SimdOpcode.constants %}
        {% name = constant.stringify %}
        {% unary = %w[Splat ExtractLane Not AnyTrue AllTrue Bitmask Abs Neg Popcnt Ceil Floor Trunc Nearest Sqrt
             ExtaddPairwise Extend Convert Demote Promote].any? { |part| name.includes?(part) } %}
        {% ternary = %w[Bitselect Madd Nmadd Laneselect AddS].any? { |part| name.includes?(part) } && !name.includes?("AddSat") %}
        {% if unary || ternary || name.includes?("ExtractLane") %}
          shapes[AST::SimdOpcode::{{constant}}.value] = Shape.new({{ternary ? 3 : 1}},
            {% if name.includes?("ExtractLane") && name.starts_with?("F") %}
              IR::RegClass::Float
            {% elsif name.includes?("ExtractLane") || name.includes?("True") || name.includes?("Bitmask") %}
              IR::RegClass::Int
            {% else %}
              IR::RegClass::Vector
            {% end %})
        {% end %}
      {% end %}
      shapes
    end
  end
end
