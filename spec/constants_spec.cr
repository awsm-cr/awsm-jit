require "./spec_helper"
require "./support/machine_code"

private def division(kind : String, divisor : String) : String
  "(module (func (param i64) (result i64) (i64.#{kind} (local.get 0) (i64.const #{divisor}))))"
end

describe "Constants" do
  {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}.each do |architecture|
    it "are stored once after #{architecture} code" do
      constant = "(v128.const i64x2 0x0123456789abcdef 0x1122334455667788)"
      one, two = {"(local.get 0)", constant}.map do |operand|
        generate(architecture, module_info("(module (func (param v128) (result v128) (i8x16.add #{constant} #{operand})))")).code
      end
      bytes = Slice[0x0123456789abcdef_u64, 0x1122334455667788_u64].to_unsafe_bytes
      {one, two}.each do |code|
        code[code.size - 16, 16].should eq bytes
        includes?(code[0, code.size - 16], bytes).should be_false
      end
    end

    it "make divisions multiplications in #{architecture} code" do
      %w[div_u div_s rem_u rem_s].each do |kind|
        known, unknown = {"10", "0"}.map { |divisor| Awsm::JIT::Lowering.lower(module_info(division(kind, divisor)), 0_u32, false) }
        known.insts.count(&.op.multiply_high?).should eq 1
        unknown.insts.count(&.op.multiply_high?).should eq 0
        Awsm::JIT::Lowering.lower(module_info(division(kind, "64")), 0_u32, false).insts.count(&.op.multiply_high?).should eq 0
        generate(architecture, module_info(division(kind, "10"))).code.should_not be_empty
      end
    end
  end
end
