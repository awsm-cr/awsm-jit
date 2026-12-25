require "./spec_helper"

private LONG = "(module (func (param i32) (result i32) local.get 0 #{"i32.const 1 i32.add " * 20_000}))"

# A function with *locals* locals that are live at all targets of *tables* branch
# tables, each with *labels* labels.
private def branches(locals : Int32, tables : Int32, labels : Int32) : String
  names = (1..locals)
  String.build do |io|
    io << "(module (global (mut i32) (i32.const 0)) (func (param i32) (local" << " i32" * locals << ") "
    names.each { |i| io << "i32.const " << i << " local.set " << i << ' ' }
    io << "(block " * labels
    tables.times { io << "(block (br_table " << (0..labels).join(' ') << " (local.get 0)))" }
    io << ")" * labels << ' '
    names.each { |i| io << "local.get " << i << " global.set 0 " }
    io << "))"
  end
end

private def registers(info : Awsm::JIT::ModuleInfo) : Int32
  allocation = Awsm::JIT::Allocation.allocate(Awsm::JIT::Lowering.lower(info, 0_u32, false), [19_u32, 20_u32], [8_u32], false) do
    {Awsm::JIT::Allocation::Constraint::None, 0_u32}
  end
  allocation.assigned.count(&.>= 0)
end

describe "work of compiling" do
  it "stops at a limit without publishing anything" do
    code = Awsm::JIT::ModuleCode.new(module_info(LONG))
    lazy = code.entry(0)
    limit = Awsm::WorkLimit.new(30_000_u64)
    expect_raises(Awsm::Error::WorkLimitExceeded) { limit.apply { code.compile(0) } }
    code.entry(0).should eq lazy
    compiled = code.compile(0)
    code.entry(0).should eq compiled
    expect_raises(Awsm::Error::WorkLimitExceeded) { Awsm::WorkLimit.new(30_000_u64).apply { code.optimize(0) } }
    code.entry(0).should eq compiled
    code.optimize(0).should_not eq compiled
  end

  it "gives up registers rather than taking quadratic time" do
    registers(module_info(branches(100, 10, 10))).should be > 0
    info = module_info(branches(20_000, 400, 400))
    limit = Awsm::WorkLimit.new
    limit.apply { registers(info) }.should eq 0
    limit.used.should be < 2_000_000
    Awsm::JIT::Architecture.each { |architecture| generate(architecture, info).code.size.should be > 0 }
  end
end
