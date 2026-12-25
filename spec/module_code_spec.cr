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

  it "optimizes functions with loops right away" do
    info = module_info(%[(module (func (loop (br 0))))])
    code = Awsm::JIT::ModuleCode.new(info)
    code.optimize(0).should eq code.compile(0)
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
