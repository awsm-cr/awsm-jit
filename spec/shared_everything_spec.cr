require "./spec_helper"

private alias Op = Awsm::JIT::IR::Op

private ARCHITECTURES = {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}

private def ops(source : String) : Array(Op)
  Awsm::JIT::Lowering.lower(module_info(source), 0_u32, false).insts.map(&.op)
end

private def machine_code(architecture, source : String, optimize = true) : Bytes
  generate(architecture, module_info(source), optimize: optimize).code
end

private def words(*words : UInt32) : Bytes
  io = IO::Memory.new
  words.each { |word| io.write_bytes(word, IO::ByteFormat::LittleEndian) }
  io.to_slice
end

describe "Shared everything" do
  it "publishes shared objects after they are initialized" do
    {
      "(struct.new $s (i32.const 1))", "(struct.new_default $s)",
      "(array.new $a (i32.const 1) (i32.const 2))", "(array.new_default $a (i32.const 2))",
      "(array.new_fixed $a 2 (i32.const 1) (i32.const 2))",
      "(array.new_data $a $d (i32.const 0) (i32.const 1))",
    }.each do |allocation|
      {true, false}.each do |shared|
        open, close = shared ? {"(shared", ")"} : {"", ""}
        source = <<-WAT
          (module (type $s #{open} (struct (field i32)) #{close}) (type $a #{open} (array i32) #{close}) (data $d "abcd")
            (func (drop #{allocation})))
          WAT
        ops = ops(source)
        ops.count(Op::Publish).should eq(shared ? 1 : 0)
        ops.rindex(Op::Publish).should eq(ops.rindex(Op::Return).not_nil! - 1) if shared
        # dmb ishst
        includes?(machine_code(ARCHITECTURES[0], source), words(0xd5033abf_u32)).should eq shared
      end
    end
  end

  it "loads the size of a shared table before its elements" do
    {"(drop (table.get (i32.const 0)))", "(drop (table.size))", "(call_indirect (type $f) (i32.const 0))"}.each do |code|
      {true, false}.each do |shared|
        table = shared ? "(table shared 1 (ref null $f))" : "(table 1 (ref null $f))"
        bytes = machine_code(ARCHITECTURES[0], "(module (type $f (shared (func))) #{table} (func #{code}))")
        # ldar of 64 bits
        acquires = bytes.to_a.each_slice(4).count { |b| (b[0].to_u32 | b[1].to_u32 << 8 | b[2].to_u32 << 16 | b[3].to_u32 << 24) & 0xfffffc00_u32 == 0xc8dffc00_u32 }
        acquires.should eq(shared ? 1 : 0)
      end
    end
  end

  it "hints that it waits" do
    {true, false}.each do |optimize|
      includes?(machine_code(ARCHITECTURES[0], "(module (func pause))", optimize), words(0xd503203f_u32)).should be_true
      includes?(machine_code(ARCHITECTURES[1], "(module (func pause))", optimize), Bytes[0xf3, 0x90]).should be_true
    end
  end

  it "asks the runtime for vectors that another thread may be writing" do
    count = ->(type : String) do
      ops(%[(module (global $g #{type} (v128.const i64x2 0 0)) (func (drop (global.get $g))))]).count(Op::Helper)
    end
    count.call("(shared mut v128)").should eq 1
    count.call("(shared v128)").should eq 0
    count.call("(mut v128)").should eq 0
  end

  it "keeps the numbers of helpers and stubs that other code uses" do
    Awsm::JIT::Helper::MemoryNotify.value.should eq 28
    Awsm::JIT::Stub::CallOther.table_index.should eq 29
    taken = Awsm::JIT::Helper.values.map(&.value) + Awsm::JIT::Stub.values.map(&.table_index)
    taken.sort.should eq (0...Awsm::JIT::Helper.table_size).to_a
  end
end
