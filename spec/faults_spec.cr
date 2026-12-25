require "./spec_helper"

private MEMORY = "(module (memory 1) (memory 1) (memory i64 1) (func (param i32 i64) %s))"

# The accesses that the processor checks in a function with *body*.
private def accesses(architecture, body : String, optimize : Bool = true)
  generate(architecture, module_info(MEMORY % body), optimize: optimize).accesses
end

describe Awsm::JIT::Faults do
  {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}.each do |architecture|
    describe architecture do
      {true, false}.each do |optimize|
        it "leaves checks to the processor in #{optimize ? "optimized" : "baseline"} code" do
          body = "(drop (i32.load (local.get 0))) nop (i64.store offset=8 (local.get 0) (local.get 1))"
          found = accesses(architecture, body, optimize)
          if Awsm::JIT::Faults::ENABLED
            found.map(&.position).should eq [1, 6]
            found.map(&.offset).should eq found.map(&.offset).sort
          else
            found.should be_empty
          end
        end
      end

      it "checks what the reserved address space does not cover" do
        ["(drop (i32.load offset=0x2000000 (local.get 0)))", "(drop (i32.load 2 (local.get 1)))"].each do |body|
          accesses(architecture, body).should be_empty
        end
      end

      it "checks accesses to other memories and atomic ones" do
        ["(drop (i32.load 1 (local.get 0)))", "(drop (i32.atomic.load (local.get 0)))"].each do |body|
          accesses(architecture, body).should be_empty
        end
      end

      it "takes less code than a check" do
        next unless Awsm::JIT::Faults::ENABLED
        first, other = {"", "1 "}.map { |memory| MEMORY % "(drop (i32.load #{memory}(local.get 0)))" }
        sizes = {first, other}.map { |source| generate(architecture, module_info(source)).code.size }
        sizes[0].should be < sizes[1]
      end

      it "does not say where the quantum is unless a register has it" do
        generate(architecture, module_info(MEMORY % "(drop (i32.load (local.get 0)))")).quantum.should eq 0
        source = MEMORY % "(loop (br_if 0 (i32.load (local.get 0))))"
        quantum = generate(architecture, module_info(source)).quantum
        architecture.x86_64? ? quantum.should(be > 0) : quantum.should(eq(0))
      end
    end
  end
end
