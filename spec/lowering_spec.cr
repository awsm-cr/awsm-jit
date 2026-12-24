require "./spec_helper"

describe Awsm::JIT::Lowering do
  it "leaves out code that cannot be reached" do
    dead = module_info(%[(module (func (result i32) (return (i32.const 1)) (drop (i32.add (i32.const 2) (i32.const 3))) (i32.const 4)))])
    live = module_info(%[(module (func (result i32) (return (i32.const 1))))])
    {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}.each do |architecture|
      generate(architecture, dead).code.should eq generate(architecture, live).code
    end
  end

  it "tells whether a function has loops" do
    info = module_info(%[(module (func (loop nop)) (func (loop (br 0))) (func nop))])
    Awsm::JIT::Lowering.lower(info, 1_u32, false).has_loop?.should be_true
    Awsm::JIT::Lowering.lower(info, 2_u32, false).has_loop?.should be_false
  end
end
