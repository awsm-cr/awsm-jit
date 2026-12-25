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

  describe "paying for work" do
    # What each `Charge` in the first function of *source* costs, and its size.
    costs = ->(source : String) do
      function = Awsm::JIT::Lowering.lower(module_info(source), 0_u32, false)
      {function.insts.select(&.op.charge?).map(&.imm), function.insts.size}
    end
    divide = "(local.set 0 (i64.div_u (local.get 0) (local.get 1)))"

    it "lets small functions without calls and loops run for free" do
      costs.call("(module (func (param i64 i64) #{divide}))")[0].should eq [0]
    end

    it "counts the size of larger ones" do
      paid, size = costs.call("(module (func (param i64 i64) #{divide * 200}))")
      size.should be > 200
      paid.should eq [size // 64]
    end

    it "counts calls and iterations by their size" do
      costs.call("(module (func (call 1)) (func))")[0].should eq [1]
      costs.call("(module (func (loop (br 0))))")[0].should eq [1, 1]
      paid, _ = costs.call("(module (func (loop #{"(call 1)" * 1280} (br 0))) (func))")
      paid.each(&.should(be >= 20))
    end

    it "does not make an inner loop pay for what follows it" do
      paid, _ = costs.call("(module (func (param i64 i64) (loop (loop (br_if 0 (i64.eqz (local.get 0)))) #{divide * 800} (br 0))))")
      paid[1].should be >= 12
      paid[2].should eq 1
    end
  end
end
