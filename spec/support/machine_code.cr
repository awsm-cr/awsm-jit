# What an instruction does, as far as `SpeculationCheck` wants to know.
struct MachineInstruction
  enum Kind
    # Computes `dst` from `sources`.
    Compute
    # `dst` = `sources[0]`
    Move
    Constant
    # `dst` = `condition` holds ? `sources[0]` : `sources[1]`
    Select
    # Reads or writes memory at `base`, `index` and `offset`. Loads into `dst`.
    Access
    # Jumps to another place in the function if `condition` holds.
    Branch
    Jump
    # Jumps to `base`, or where memory at `base` and `offset` says.
    JumpIndirect
    CallIndirect
    Call
    Return
    # Stops processors that run past a jump.
    Barrier
    Other
  end

  # -1 stands for none.
  getter kind : Kind
  getter dst : Int32
  getter second_dst : Int32
  getter sources : Array(Int32)
  getter base : Int32
  getter index : Int32
  getter offset : Int64
  # Offset of where a branch or jump goes.
  property target = -1
  # Register stored whole, to follow values in slots.
  getter stored : Int32
  # In the encoding of the processor. The lowest bit inverts it.
  getter condition : Int32
  getter? sets_flags : Bool
  # Whether what is in memory is the target of the jump.
  getter? through_memory : Bool
  # If `dst` is a sum of 64 bits: what is added to `sources`. For constants, the
  # value or the part of it that is written.
  getter addend : Int64?
  # The bits of `dst` that a constant leaves as they are.
  getter keeps : UInt64
  # Whether only the low half of the index, or of the last source, counts.
  getter? narrow : Bool
  # What the index is multiplied with.
  getter scale : Int32
  # How many bytes an access takes, or 1 if the decoder does not tell.
  getter size : Int32

  def initialize(@kind, @dst = -1, @sources = [] of Int32, *, @second_dst = -1, @base = -1, @index = -1, @offset = 0_i64,
                 @stored = -1, @condition = -1, @sets_flags = false, @through_memory = false, @addend = nil,
                 @keeps = 0_u64, @narrow = false, @scale = 1, @size = 1)
  end
end

# Decodes what the code generator for AArch64 uses of the integer instructions.
# Others are `Other` or `Compute`.
struct AArch64Decoder
  # Reads as zero.
  ZERO = 31

  def initialize(@code : Bytes)
  end

  # Yields every instruction and its offset.
  def each(& : MachineInstruction, Int32 ->) : Nil
    words = @code.unsafe_slice_of(UInt32)
    # Constants follow the code.
    finish = words.size
    words.each_with_index do |word, i|
      break if i >= finish
      finish = Math.min(finish, i + signed(field(word, 5, 19), 19).to_i32) if word & 0x3f000000 == 0x1c000000
      inst = decode(word)
      inst.target = 4 * (i + distance(word, inst)) if inst.kind.branch? || inst.kind.jump?
      yield inst, 4 * i
    end
  end

  private def field(word : UInt32, at : Int32, size : Int32 = 5) : Int32
    ((word >> at) & ((1_u32 << size) - 1)).to_i32
  end

  private def signed(value : Int32, bits : Int32) : Int64
    ((value << (32 - bits)) >> (32 - bits)).to_i64
  end

  # How many instructions a branch or jump skips.
  private def distance(word : UInt32, inst : MachineInstruction) : Int32
    return signed(field(word, 0, 26), 26).to_i32 if inst.kind.jump?
    # tbz has less room than the others.
    word & 0x7e000000 == 0x36000000 ? signed(field(word, 5, 14), 14).to_i32 : signed(field(word, 5, 19), 19).to_i32
  end

  private def decode(word : UInt32) : MachineInstruction
    rd, rn, rm = field(word, 0), field(word, 5), field(word, 16)
    return MachineInstruction.new(:barrier) if word == 0xd5033f9f || word == 0xd5033fdf
    return access(word) if word & 0x0a000000 == 0x08000000
    case
    when word & 0xff000010 == 0x54000000 then MachineInstruction.new(:branch, condition: field(word, 0, 4))
    when word & 0x7c000000 == 0x34000000 then MachineInstruction.new(:branch) # cbz, tbz
    when word & 0xfc000000 == 0x14000000 then MachineInstruction.new(:jump)
    when word & 0xfc000000 == 0x94000000 then MachineInstruction.new(:call)
    when word & 0xfffffc1f == 0xd61f0000 then MachineInstruction.new(:jump_indirect, base: rn)
    when word & 0xfffffc1f == 0xd63f0000 then MachineInstruction.new(:call_indirect, base: rn)
    when word & 0xfffffc1f == 0xd65f0000 then MachineInstruction.new(:return)
    when word & 0x7fe00c00 == 0x1a800000
      MachineInstruction.new(:select, rd, [rn, rm], condition: field(word, 12, 4))
    when word & 0x1f000000 == 0x10000000 then MachineInstruction.new(:constant, rd) # adr
    when word & 0x1f800000 == 0x12800000 then constant(word)
    when word & 0x7fe0ffe0 == 0x2a0003e0 then MachineInstruction.new(:move, rd, [rm], narrow: word.bit(31) == 0)
    when word & 0x1f800000 == 0x11000000
      addend = field(word, 10, 12).to_i64 << (word.bit(22) == 1 ? 12 : 0) if word.bit(31) == 1
      addend = -addend if addend && word.bit(30) == 1
      MachineInstruction.new(:compute, word.bit(29) == 1 && rd == ZERO ? -1 : rd, [rn], sets_flags: word.bit(29) == 1, addend: addend)
    when word & 0xffe0fc00 == 0x8b204000 || word & 0xffe0fc00 == 0x8b000000 # add, of the low half or all
      MachineInstruction.new(:compute, rd, [rn, rm], addend: 0_i64, narrow: word.bit(21) == 1)
    when word & 0xff8003e0 == 0xb20003e0 # orr with xzr, which moves a constant
      MachineInstruction.new(:constant, rd, addend: bitmask(word))
    when word & 0x1f800000 == 0x12000000
      flags = field(word, 29, 2) == 3
      MachineInstruction.new(:compute, flags && rd == ZERO ? -1 : rd, [rn], sets_flags: flags)
    when word & 0x1f000000 == 0x0b000000
      MachineInstruction.new(:compute, rd == ZERO ? -1 : rd, [rn, rm], sets_flags: word.bit(29) == 1)
    when word & 0x1f000000 == 0x0a000000
      MachineInstruction.new(:compute, rd == ZERO ? -1 : rd, [rn, rm], sets_flags: field(word, 29, 2) == 3)
    when word & 0x0e000000 == 0x0a000000 # conditional select and the like
      flags = word & 0x1fe00000 == 0x1a400000
      MachineInstruction.new(:compute, flags ? -1 : rd, [rn, rm], sets_flags: flags)
    when word & 0x7f000000 == 0x1f000000 || word & 0x5f000000 == 0x1e000000 && word & 0xfc00 != 0
      # Between the register files only without operands of data processing.
      compare = word & 0xff203c07 == 0x1e202000
      gpr = word & 0x7f20fc00 == 0x1e200000
      MachineInstruction.new(:compute, gpr ? rd : -1, sets_flags: compare)
    when word & 0x9fe0fc00 == 0x0e003c00 then MachineInstruction.new(:compute, rd) # umov
    else                                      MachineInstruction.new(:other)
    end
  end

  # movn, movz or movk
  # The immediate of a 64-bit logical instruction: a run of ones, rotated and
  # repeated.
  private def bitmask(word : UInt32) : Int64
    rotation, ones = field(word, 16, 6), field(word, 10, 6)
    size = word.bit(22) == 1 ? 64 : 1 << (31 - (~ones & 0x3f).leading_zeros_count)
    run = (1_u64 << ((ones & (size - 1)) + 1)) - 1
    element = (0...size).sum(0_u64) { |i| run.bit((i + rotation) % size).to_u64 << i }
    (0...64 // size).reduce(0_u64) { |all, i| all | element << (i * size) }.to_i64!
  end

  private def constant(word : UInt32) : MachineInstruction
    shift = 16 * field(word, 21, 2)
    value = field(word, 5, 16).to_u64 << shift
    operation = field(word, 29, 2)
    value = ~value if operation == 0
    value &= UInt32::MAX if word.bit(31) == 0
    keeps = operation == 3 ? ~(0xffff_u64 << shift) : 0_u64
    MachineInstruction.new(:constant, field(word, 0), addend: value.to_i64!, keeps: keeps)
  end

  private def access(word : UInt32) : MachineInstruction
    rt, rn, rm = field(word, 0), field(word, 5), field(word, 16)
    float = word.bit(26) == 1
    kind = field(word, 27, 3)
    case
    when kind == 5 # pair
      load, scale = word.bit(22) == 1, float ? 2 + field(word, 30, 2) : 2 + word.bit(31).to_i32
      general = load && !float
      MachineInstruction.new(:access, general ? rt : -1, second_dst: general ? field(word, 10) : -1, base: rn,
        offset: signed(field(word, 15, 7), 7) << scale, size: 2 << scale)
    when kind == 3 then MachineInstruction.new(:other) # relative to the program counter
    when kind == 7
      size = field(word, 30, 2)
      size = 4 if float && word.bit(23) == 1
      load = field(word, 22, 2) != 0
      if word.bit(24) == 1
        MachineInstruction.new(:access, load && !float ? rt : -1, base: rn, offset: field(word, 10, 12).to_i64 << size,
          stored: !load && !float && size == 3 ? rt : -1, size: 1 << size)
      elsif word.bit(21) == 0
        MachineInstruction.new(:access, load && !float ? rt : -1, base: rn, offset: signed(field(word, 12, 9), 9),
          stored: !load && !float && size == 3 ? rt : -1, size: 1 << size)
      elsif field(word, 10, 2) == 2
        MachineInstruction.new(:access, load && !float ? rt : -1, base: rn, index: rm, narrow: field(word, 13, 3) == 2,
          scale: 1 << (word.bit(12) == 1 ? size : 0), size: 1 << size)
      else # atomic
        MachineInstruction.new(:access, rt, base: rn, size: 1 << size)
      end
    when kind == 1 && !float # exclusive, acquire and release, compare and swap
      MachineInstruction.new(:access, word.bit(22) == 1 ? rt : rm, second_dst: rm, base: rn, size: 1 << field(word, 30, 2))
    else MachineInstruction.new(:access, base: rn) # lanes
    end
  end
end

# Decodes what the code generator for x86-64 uses. Raises for opcodes it does not
# know, since their length is unknown.
class X86Decoder
  @at = 0
  @rex = 0_u8
  @wide = false
  @word = false
  @reg = 0
  # A register, or else memory.
  @rm : Int32?
  @base = -1
  @index = -1
  @scale = 1
  @offset = 0_i64
  @distance = 0_i64

  # Where constants begin, which follow the code.
  @finish : Int32
  # Whether the memory operand is relative to the program counter.
  @relative = false

  def initialize(@code : Bytes)
    @finish = @code.size
  end

  # Yields every instruction and its offset.
  def each(& : MachineInstruction, Int32 ->) : Nil
    while @at < @finish
      start = @at
      inst = decode
      # Jumps end with their distance.
      inst.target = @at + @distance.to_i32 if inst.kind.branch? || inst.kind.jump?
      yield inst, start
    end
  end

  private def byte : UInt8
    @code[@at].tap { @at += 1 }
  end

  private def immediate(size : Int32) : Int64
    value = 0_i64
    size.times { |i| value |= byte.to_i64 << 8 * i }
    shift = 64 - 8 * size
    size == 0 ? 0_i64 : value << shift >> shift
  end

  private def modrm : Nil
    byte = byte()
    mod, low = byte >> 6, (byte & 7).to_i32
    @reg = ((byte >> 3) & 7).to_i32 | (@rex & 4).to_i32 << 1
    @rm, @base, @index, @scale, @offset = nil, -1, -1, 1, 0_i64
    extension = (@rex & 1).to_i32 << 3
    @relative = false
    return @rm = low | extension if mod == 3
    if low == 4
      sib = byte()
      low = (sib & 7).to_i32
      index = ((sib >> 3) & 7).to_i32 | (@rex & 2).to_i32 << 2
      @index = index unless index == 4
      @scale = 1 << (sib >> 6)
    end
    @relative = low == 5 && mod == 0
    if @relative
      @offset = immediate(4)
    else
      @base = low | extension
      @offset = immediate(mod == 2 ? 4 : mod.to_i32)
    end
  end

  # An instruction that computes *dst* from registers, and memory if there is an
  # operand there.
  private def compute(dst : Int32, sources : Array(Int32), flags : Bool = true) : MachineInstruction
    return MachineInstruction.new(:compute, dst, sources, sets_flags: flags) if @rm
    MachineInstruction.new(:access, dst, sources, base: @base, index: @index, scale: @scale, offset: @offset, sets_flags: flags)
  end

  private def decode : MachineInstruction
    @rex, @word, @wide = 0_u8, false, false
    prefix = 0_u8
    while (opcode = byte).in?(0x66_u8, 0xf0_u8, 0xf2_u8, 0xf3_u8)
      @word ||= opcode == 0x66
      prefix = opcode
    end
    if opcode & 0xf0 == 0x40
      @rex = opcode
      @wide = opcode & 8 != 0
      opcode = byte
    end
    extension = (@rex & 1).to_i32 << 3
    low = (opcode & 7).to_i32 | extension
    number = @word ? 2 : 4
    case opcode
    when 0x0f       then return decode_0f(prefix)
    when 0x50..0x57 then return MachineInstruction.new(:other)
    when 0x58..0x5f then return MachineInstruction.new(:compute, low)
    when 0x70..0x7f then @distance = immediate(1); return MachineInstruction.new(:branch, condition: (opcode & 15).to_i32)
    when 0x98, 0x99 then return MachineInstruction.new(:compute, 2)
    when 0xb8..0xbf
      value = immediate(@wide ? 8 : 4)
      return MachineInstruction.new(:constant, low, addend: @wide ? value : value & UInt32::MAX)
    when 0xc3 then return MachineInstruction.new(:return)
    when 0xcc then return MachineInstruction.new(:barrier)
    when 0x90 then return MachineInstruction.new(:other)
    when 0xe8 then immediate(4); return MachineInstruction.new(:call)
    when 0xe9 then @distance = immediate(4); return MachineInstruction.new(:jump)
    when 0xeb then @distance = immediate(1); return MachineInstruction.new(:jump)
    when 0x00..0x3f
      return decode_unknown(opcode) if opcode & 7 >= 4
      modrm
      to_register = opcode.bit(1) == 1
      compare = opcode >> 3 == 7
      return compute(-1, [@reg, @rm || -1]) if compare
      # The shortest way to write zero.
      return MachineInstruction.new(:constant, @reg, sets_flags: true) if opcode >> 3 == 6 && @rm == @reg
      if opcode == 0x01 && @wide && (register = @rm)
        return MachineInstruction.new(:compute, register, [@reg, register], sets_flags: true, addend: 0_i64)
      end
      return compute(to_register ? @reg : @rm || -1, [@reg, @rm || -1])
    when 0x63       then modrm; return load_or_move(@reg)
    when 0x69       then modrm; immediate(number); return compute(@reg, [@rm || -1])
    when 0x6b       then modrm; immediate(1); return compute(@reg, [@rm || -1])
    when 0x80, 0x83 then modrm; immediate(1); return compute(@reg & 7 == 7 ? -1 : @rm || -1, [@rm || -1])
    when 0x81       then modrm; immediate(number); return compute(@reg & 7 == 7 ? -1 : @rm || -1, [@rm || -1])
    when 0x84, 0x85 then modrm; return compute(-1, [@reg, @rm || -1])
    when 0x86, 0x87 then modrm; return compute(@reg, [@reg, @rm || -1], flags: false)
    when 0x88, 0x89
      modrm
      if register = @rm
        return MachineInstruction.new(:move, register, [@reg], narrow: !@wide && opcode == 0x89)
      end
      return MachineInstruction.new(:access, base: @base, index: @index, scale: @scale, offset: @offset, stored: @wide ? @reg : -1)
    when 0x8a, 0x8b then modrm; return load_or_move(@reg)
    when 0x8d
      modrm
      parts = [@base, @index].reject(-1)
      return MachineInstruction.new(:constant, @reg) if parts.empty?
      return MachineInstruction.new(:compute, @reg, parts, addend: @wide && @scale == 1 ? @offset : nil)
    when 0xc0, 0xc1 then modrm; immediate(1); return compute(@rm || -1, [@rm || -1])
    when 0xd0..0xd3 then modrm; return compute(@rm || -1, [@rm || -1])
    when 0xc6       then modrm; immediate(1); return MachineInstruction.new(:access, base: @base, index: @index, scale: @scale, offset: @offset)
    when 0xc7
      modrm
      immediate(number)
      return MachineInstruction.new(:constant, @rm.not_nil!) if @rm
      return MachineInstruction.new(:access, base: @base, index: @index, scale: @scale, offset: @offset)
    when 0xf6, 0xf7
      modrm
      operation = @reg & 7
      immediate(opcode == 0xf6 ? 1 : number) if operation < 2
      # Multiplication and division write rax and rdx.
      return MachineInstruction.new(:compute, 0, second_dst: 2, sets_flags: true) if operation >= 4
      return compute(operation < 2 ? -1 : @rm || -1, [@rm || -1])
    when 0xff
      modrm
      call = @reg & 7 == 2
      unless call || @reg & 7 == 4
        return decode_unknown(opcode)
      end
      return MachineInstruction.new(call ? MachineInstruction::Kind::CallIndirect : MachineInstruction::Kind::JumpIndirect,
        base: @rm || @base, index: @index, scale: @scale, offset: @offset, through_memory: @rm.nil?)
    end
    decode_unknown(opcode)
  end

  private def load_or_move(dst : Int32) : MachineInstruction
    if register = @rm
      return MachineInstruction.new(:move, dst, [register])
    end
    MachineInstruction.new(:access, dst, base: @base, index: @index, scale: @scale, offset: @offset)
  end

  private def decode_0f(prefix : UInt8) : MachineInstruction
    opcode = byte
    case opcode
    when 0x0b then MachineInstruction.new(:barrier)
    when 0x1f then modrm; MachineInstruction.new(:other)
    when 0x40..0x4f
      modrm
      MachineInstruction.new(:select, @reg, [@rm || -1, @reg], condition: (opcode & 15).to_i32)
    when 0x80..0x8f             then @distance = immediate(4); MachineInstruction.new(:branch, condition: (opcode & 15).to_i32)
    when 0x90..0x9f             then modrm; MachineInstruction.new(:compute, @rm || -1)
    when 0xa3, 0xab, 0xb3, 0xbb then modrm; compute(@rm || -1, [@rm || -1])
    when 0xba                   then modrm; immediate(1); compute(@rm || -1, [@rm || -1])
    when 0xaf, 0xb8, 0xbc, 0xbd then modrm; compute(@reg, [@rm || -1])
    when 0xb0, 0xb1             then modrm; compute(0, [@reg])
    when 0xc0, 0xc1             then modrm; compute(@reg, [@reg])
    when 0xb6, 0xb7, 0xbe, 0xbf then modrm; compute(@reg, [@rm || -1], flags: false)
    when 0xae                   then modrm; MachineInstruction.new(:other)
    when 0x38                   then byte; modrm; compute(-1, [] of Int32, flags: false)
    when 0x3a                   then byte; modrm; immediate(1); compute(@rm || -1, [] of Int32, flags: false)
    when 0x10..0x17, 0x28..0x2f, 0x50..0x7f, 0xc2, 0xc4..0xc6, 0xd0..0xff
      modrm
      @finish = Math.min(@finish, @at + @offset.to_i32) if @relative
      immediate(1) if 0x70 <= opcode <= 0x73 || 0xc4 <= opcode <= 0xc6 || opcode == 0xc2
      dst = case opcode
            when 0x2c, 0x2d, 0x50, 0xc5, 0xd7 then @reg
            when 0x7e                         then prefix == 0xf3 ? -1 : @rm || -1
            else                                   -1
            end
      compute(dst, [] of Int32, flags: opcode.in?(0x2e, 0x2f))
    else decode_unknown(opcode)
    end
  end

  private def decode_unknown(opcode : UInt8) : NoReturn
    raise "unknown opcode #{opcode.to_s(16)} before #{@code[@at, Math.min(8, @code.size - @at)].hexstring}"
  end
end
