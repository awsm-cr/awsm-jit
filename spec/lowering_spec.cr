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

  it "does not let an instruction overwrite its own operands" do
    info = module_info(<<-WAT)
      (module
        (func (param i32 i32 i32) (local.set 0 (select (local.get 0) (local.get 1) (local.get 2))))
        (func (param v128 v128) (local.set 0 (v128.andnot (local.get 1) (local.get 0))))
        (func (param i32 i32 i32) (local.set 0 (select (local.get 1) (local.get 1) (local.get 2)))))
      WAT
    lowered = (0_u32..2_u32).map { |index| Awsm::JIT::Lowering.lower(info, index, false) }
    lowered.map { |function| function.insts.find!(&.op.early_result?).dst == 0 }.should eq [false, false, true]
  end
end
