require "./spec_helper"

private alias Op = Awsm::JIT::IR::Op

private ARCHITECTURES = {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}
private ATOMIC        = {Op::AtomicLoad, Op::AtomicStore, Op::AtomicModify, Op::Fence}

private def shared(code : String, memory = "(memory 1 1 shared)") : Awsm::JIT::ModuleInfo
  module_info("(module #{memory} (func #{code}))")
end

private def little_endian(*words : UInt32) : Bytes
  io = IO::Memory.new
  words.each { |word| io.write_bytes(word, IO::ByteFormat::LittleEndian) }
  io.to_slice
end

describe "Atomic instructions" do
  it "are kept in order, whether or not their results are used" do
    info = shared(<<-WAT)
      (drop (i32.atomic.load (i32.const 0)))
      (atomic.fence)
      (drop (i32.atomic.rmw.add (i32.const 0) (i32.const 0)))
      (i32.atomic.store (i32.const 0) (i32.const 0))
      (i32.atomic.store (i32.const 0) (i32.const 0))
      (atomic.fence)
      WAT
    ops = Awsm::JIT::Lowering.lower(info, 0_u32, false).insts.map(&.op).select(&.in?(ATOMIC))
    ops.should eq [Op::AtomicLoad, Op::Fence, Op::AtomicModify, Op::AtomicStore, Op::AtomicStore, Op::Fence]
  end

  {true, false}.each do |optimize|
    it "use sequentially consistent machine instructions #{optimize ? "with" : "without"} optimization" do
      fence = shared("atomic.fence")
      # dmb ish, and mfence
      includes?(generate(ARCHITECTURES[0], fence, optimize: optimize).code, little_endian(0xd5033bbf_u32)).should be_true
      includes?(generate(ARCHITECTURES[1], fence, optimize: optimize).code, Bytes[0x0f, 0xae, 0xf0]).should be_true
      add = shared("(drop (i64.atomic.rmw.add (i32.const 8) (i64.const 1)))")
      # lock xadd
      code = generate(ARCHITECTURES[1], add, optimize: optimize).code
      (0..code.size - 4).any? { |at| code[at] == 0xf0 && code[at + 2] == 0x0f && code[at + 3] == 0xc1 }.should be_true
      # ldaxr and stlxr of 64 bits
      words = generate(ARCHITECTURES[0], add, optimize: optimize).code.to_a.each_slice(4).map do |bytes|
        bytes.reverse.reduce(0_u32) { |word, byte| word << 8 | byte }
      end.to_a
      words.count { |word| word & 0xfffffc00_u32 == 0xc85ffc00_u32 }.should eq 1
      words.count { |word| word & 0xffe0fc00_u32 == 0xc800fc00_u32 }.should eq 1
    end
  end

  # The size of a shared memory that generated code knows can be out of date. Atomic
  # accesses do not leave the check to the processor.
  it "check again before an access to a shared memory is out of bounds" do
    code = "(param i32) (drop (i32.atomic.load (local.get 0)))"
    ARCHITECTURES.each do |architecture|
      plain = generate(architecture, shared(code, "(memory 1 1)")).code.size
      generate(architecture, shared(code)).code.size.should be > plain
    end
  end
end
