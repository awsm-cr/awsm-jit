require "./spec_helper"
require "./support/machine_code"

private ARCHITECTURES = {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}

private LOOP = <<-WAT
  (module (func (param i32) (result i32) (local i32)
    (loop
      (local.set 1 (i32.add (local.get 1) (local.get 0)))
      (br_if 0 (local.tee 0 (i32.sub (local.get 0) (i32.const 1)))))
    (local.get 1)))
  WAT

describe Awsm::JIT::CodeGen do
  ARCHITECTURES.each do |architecture|
    describe architecture do
      it "generates the same code every time" do
        info = module_info(LOOP)
        generate(architecture, info).code.should eq generate(architecture, module_info(LOOP)).code
      end

      it "makes loops shorter by keeping variables in registers" do
        info = module_info(LOOP)
        # Except for the padding in front of loops, which only makes them faster,
        # and what runs seldom.
        sizes = {true, false}.map do |optimize|
          code = generate(architecture, info, optimize: optimize).code
          decoder = architecture.a_arch64? ? AArch64Decoder.new(code) : X86Decoder.new(code)
          count, returned = 0, false
          decoder.each do |inst, _|
            returned ||= inst.kind.return?
            count += 1 unless returned || inst.kind.other?
          end
          count
        end
        sizes[0].should be < sizes[1]
      end

      it "only counts instructions when asked to" do
        info = module_info(LOOP)
        {true, false}.each do |optimize|
          plain = generate(architecture, info, metered: false, optimize: optimize)
          metered = generate(architecture, info, metered: true, optimize: optimize)
          metered.code.size.should be > plain.code.size
        end
      end

      it "records where calls were made" do
        info = module_info(%[(module (func nop call 1 nop call 1) (func))])
        function = generate(architecture, info)
        function.sites.map(&.position).should contain 1
        function.sites.map(&.position).should contain 3
        function.sites.map(&.offset).should eq function.sites.map(&.offset).sort
        function.sites.each { |site| site.offset.should be <= function.code.size }
      end

      it "lists exception handlers from the inside out" do
        info = module_info(<<-WAT)
          (module (func (block $a (block $b
            (try_table (catch_all $a) (call 1) (try_table (catch_all $b) (call 1)))))) (func))
          WAT
        handlers = generate(architecture, info).handlers
        handlers.size.should eq 2
        inner, outer = handlers
        (outer.from <= inner.from && inner.to <= outer.to).should be_true
      end

      it "compiles functions with more values than registers" do
        count = 100
        gets = (0...count).join(' ') { |i| "local.get #{i}" }
        info = module_info(<<-WAT)
          (module (func (param #{"i64 " * count}) (result i64) #{gets} #{"i64.add " * (count - 1)}))
          WAT
        {true, false}.each { |optimize| generate(architecture, info, optimize: optimize).code.should_not be_empty }
      end
    end
  end
end
