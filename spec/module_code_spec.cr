require "./spec_helper"

private SOURCE = <<-WAT
  (module
    (import "" "" (func))
    (func (result i32) (i32.const 1))
    (func (loop)))
  WAT

private def code(tier : Awsm::JIT::Tier) : Awsm::JIT::ModuleCode
  Awsm::JIT::ModuleCode.new(module_info(SOURCE), tier: tier)
end

describe Awsm::JIT::ModuleCode do
  it "compiles a function once and remembers the result" do
    Awsm::JIT::Tier.each do |tier|
      code = code(tier)
      lazy = code.entry(1)
      code.compiled?(1).should be_nil
      compiled = code.compile(1)
      code.compiled?(1).should eq compiled
      compiled.should_not eq lazy
      code.entry(1).should eq compiled
      code.compile(1).should eq compiled
      code.entry(2).should_not eq compiled
    end
  end

  it "optimizes functions that run often" do
    code = code(:automatic)
    baseline = code.compile(1)
    optimized = code.optimize(1)
    optimized.should_not eq baseline
    code.entry(1).should eq optimized
    code.optimize(1).should eq optimized
    code.compile(1).should eq optimized
  end

  it "finds where optimized code continues with a loop" do
    info = module_info(%[(module (func (param i32) (loop (br_if 0 (local.get 0))) (loop (br_if 0 (local.get 0)))))])
    code = Awsm::JIT::ModuleCode.new(info)
    baseline = code.compile(0)
    charges = [] of UInt32
    Awsm::JIT::Lowering.lower(info, 0_u32, false).insts.each_with_index do |inst, index|
      charges << index.to_u32 if inst.op.charge? && inst.flag
    end
    charges.size.should eq 2
    entries = charges.map { |charge| code.enter_loop(0, charge).not_nil! }
    optimized = code.optimize(0)
    optimized.should_not eq baseline
    entries.uniq.size.should eq 2
    entries.each do |entry|
      location = Awsm::JIT::ModuleCode.find(entry.address).not_nil!
      location.function.index.should eq 0
      (entry - optimized).should be > 0
    end
    code.enter_loop(0, charges[0] + 1).should be_nil
  end

  it "stays in baseline code if nothing else is wanted" do
    info = module_info(%[(module (func (loop (br 0))))])
    Awsm::JIT::ModuleCode.new(info, tier: Awsm::JIT::Tier::Baseline).enter_loop(0, 0_u32).should be_nil
  end

  it "never optimizes in the baseline tier" do
    code = code(:baseline)
    code.optimize(1).should eq code.compile(1)
  end

  it "uses functions that were compiled before" do
    info = module_info(SOURCE)
    functions = {1, 2}.map { |index| generate(Awsm::JIT::Architecture.host, info, index) }.to_a
    code = Awsm::JIT::ModuleCode.new(info)
    code.install(functions)
    installed = code.entry(1)
    code.compile(1).should eq installed
    installed.as(UInt8*).to_slice(functions[0].code.size).should eq functions[0].code
  end

  it "finds the function that an address belongs to" do
    info = module_info(%[(module (func nop call 1) (func))])
    code = Awsm::JIT::ModuleCode.new(info, tier: Awsm::JIT::Tier::Optimized)
    start = code.compile(0).address
    code.compile(1)
    site = generate(Awsm::JIT::Architecture.host, info).sites.find!(&.position.== 1)
    location = Awsm::JIT::ModuleCode.find(start + site.offset).not_nil!
    location.function.index.should eq 0
    location.position.should eq 1
    location.module.should be(info.module)
  end
end
