require "./spec_helper"
require "./support/speculation_check"

# Functions with accesses that a check protects, how many of them must be guarded,
# and how many need no guard because the memory has reserved address space for
# whatever they reach. Every parameter is something that only the guest knows.
private ACCESSES = {
  "loads" => {0, 1, <<-WAT},
    (module (memory 1) (func (param i32) (result i32) (i32.load (local.get 0))))
    WAT
  "loads with an offset" => {0, 1, <<-WAT},
    (module (memory 1) (func (param i32) (result i64) (i64.load offset=77 (local.get 0))))
    WAT
  "loads with an offset that instructions have no room for" => {1, 0, <<-WAT},
    (module (memory 40000) (func (param i32) (result i64) (i64.load offset=0x90000001 (local.get 0))))
    WAT
  "loads with the highest offset that needs no guard" => {0, 2, <<-WAT},
    (module (memory 1) (memory 600) (func (param i32 i32) (result i32 i64)
      (i32.load offset=0x1fffffc (local.get 0)) (i64.load 1 offset=0x1fffff8 (local.get 1))))
    WAT
  "loads that may end just outside of the reserved space" => {2, 0, <<-WAT},
    (module (memory 1) (memory 600) (func (param i32 i32) (result i32 i64)
      (i32.load offset=0x1fffffe (local.get 0)) (i64.load 1 offset=0x1fffffa (local.get 1))))
    WAT
  "loads with an address of the high half of a number" => {0, 1, <<-WAT},
    (module (memory 1) (func (param i64) (result i32)
      (i32.load offset=16 (i32.wrap_i64 (i64.shr_u (local.get 0) (i64.const 3))))))
    WAT
  "accesses that need no check after one with a guard" => {1, 2, <<-WAT},
    (module (memory 1000) (func (param i32) (result i32 i32 i32)
      (i32.load offset=0x2000000 (local.get 0)) (i32.load offset=8 (local.get 0)) (i32.load (local.get 0))))
    WAT
  "loads from a memory that may be empty" => {0, 1, <<-WAT},
    (module (memory 0) (func (param i32) (result i32) (i32.load (local.get 0))))
    WAT
  "loads whose offset may be out of bounds" => {0, 1, <<-WAT},
    (module (memory 1) (func (param i32) (result i32) (i32.load offset=65536 (local.get 0))))
    WAT
  "loads of floats and vectors" => {0, 3, <<-WAT},
    (module (memory 1) (func (param i32 i32 i32) (result f32 f64 v128)
      (f32.load (local.get 0)) (f64.load offset=8 (local.get 1)) (v128.load offset=16 (local.get 2))))
    WAT
  "loads of parts of vectors" => {0, 3, <<-WAT},
    (module (memory 1) (func (param i32 i32 i32 v128) (result v128 v128 v128)
      (v128.load8_splat (local.get 0)) (v128.load16_lane offset=2 3 (local.get 1) (local.get 3))
      (v128.load32x2_u (local.get 2))))
    WAT
  "stores" => {0, 4, <<-WAT},
    (module (memory 1) (func (param i32 i32 i32 i32 i64 f64 v128)
      (i32.store8 (local.get 0) (local.get 0)) (i64.store offset=8 (local.get 1) (local.get 4))
      (f64.store (local.get 2) (local.get 5)) (v128.store (local.get 3) (local.get 6))))
    WAT
  "64-bit addresses" => {3, 0, <<-WAT},
    (module (memory i64 1) (func (param i64 i64 i64 i32) (result i32 i64)
      (i32.load (local.get 0)) (i64.load offset=0x1234567890 (local.get 1)) (i32.store offset=16 (local.get 2) (local.get 3))))
    WAT
  "several memories" => {1, 2, <<-WAT},
    (module (memory 1) (memory 1) (memory i64 0) (func (param i32 i32 i64) (result i32 i32 i32)
      (i32.load (local.get 0)) (i32.load 1 offset=4 (local.get 1)) (i32.load 2 offset=4 (local.get 2))))
    WAT
  "shared memories" => {0, 2, <<-WAT},
    (module (memory 1 2 shared) (func (param i32 i32) (result i32 i32)
      (i32.load (local.get 0)) (i32.load offset=8 (local.get 1))))
    WAT
  "atomics" => {0, 4, <<-WAT},
    (module (memory 1 2 shared) (func (param i32 i32 i32 i32 i64) (result i32 i64 i64)
      (i32.atomic.load (local.get 0)) (i64.atomic.rmw.add offset=8 (local.get 1) (local.get 4))
      (i64.atomic.rmw.cmpxchg (local.get 2) (local.get 4) (local.get 4))
      (i64.atomic.store (local.get 3) (local.get 4))))
    WAT
  "accesses whose check another one makes needless" => {0, 4, <<-WAT},
    (module (memory 1) (func (param i32) (result i32 i32 i32)
      (i32.load offset=12 (local.get 0)) (i32.load offset=8 (local.get 0)) (i32.load (local.get 0))
      (i32.store offset=4 (local.get 0) (i32.const 1))))
    WAT
  "accesses whose check is needless after a call" => {0, 2, <<-WAT},
    (module (memory 1) (func (param i32) (result i32 i32)
      (i32.load offset=12 (local.get 0)) (call 1) (i32.load offset=8 (local.get 0))) (func))
    WAT
  "tables" => {3, 0, <<-WAT},
    (module (table 10 funcref) (table i64 0 externref) (func (param i32 i64 externref i32 funcref) (result funcref externref)
      (table.get 0 (local.get 0)) (table.get 1 (local.get 1)) (table.set 0 (local.get 3) (local.get 4))))
    WAT
  "arrays" => {5, 0, <<-WAT},
    (module (type $a (array (mut i8))) (type $b (array (mut v128))) (type $c (array (mut i64)))
      (func (param (ref $a) (ref $b) (ref null $c) i32 i32 i32 i32 i64) (result i32 v128 i64)
      (array.get_u $a (local.get 0) (local.get 3)) (array.get $b (local.get 1) (local.get 4))
      (array.get $c (local.get 2) (local.get 5))
      (array.set $c (local.get 2) (local.get 6) (local.get 7))
      (array.set $a (local.get 0) (local.get 6) (local.get 3))))
    WAT
  "shared tables" => {5, 0, <<-WAT},
    (module (table shared 10 20 (ref null (shared eq))) (func (param i32 i32 i32 i32 i32 (ref null (shared eq))) (result (ref null (shared eq)) (ref null (shared any)))
      (table.set (local.get 0) (local.get 5)) (table.atomic.set seqcst 0 (local.get 1) (local.get 5))
      (drop (table.atomic.rmw.xchg acqrel 0 (local.get 2) (local.get 5)))
      (table.get (local.get 3)) (table.atomic.get acqrel 0 (local.get 4))))
    WAT
  "atomic accesses to arrays" => {5, 0, <<-WAT},
    (module (type $a (shared (array (mut i8)))) (type $b (shared (array (mut i64)))) (type $c (array (mut i32)))
      (func (param (ref null $a) (ref null $b) (ref $c) i32 i32 i32 i32 i32 i64) (result i32 i64 i32)
      (array.atomic.get_s seqcst $a (local.get 0) (local.get 3))
      (array.atomic.set seqcst $a (local.get 0) (local.get 4) (local.get 3))
      (array.atomic.rmw.add seqcst $b (local.get 1) (local.get 5) (local.get 8))
      (array.atomic.set acqrel $b (local.get 1) (local.get 6) (local.get 8))
      (array.atomic.rmw.cmpxchg acqrel $c (local.get 2) (local.get 7) (local.get 3) (local.get 4))))
    WAT
}

# Functions that check what a reference is before they use it as that.
private CASTS = {
  "casts to structs" => {2, <<-WAT},
    (module (type $s (struct (field i64))) (func (param anyref) (result i64)
      (struct.get $s 0 (ref.cast (ref $s) (local.get 0)))))
    WAT
  "casts to types that others extend" => {2, <<-WAT},
    (module (type $s (sub (struct (field i64)))) (type $t (sub $s (struct (field i64) (field i64))))
      (func (param anyref) (result i64) (struct.get $t 1 (ref.cast (ref $t) (local.get 0)))))
    WAT
  "casts of structs that may be null" => {2, <<-WAT},
    (module (type $s (struct (field i64))) (func (param anyref) (result i64)
      (struct.get $s 0 (ref.cast (ref null $s) (local.get 0)))))
    WAT
  "casts to deep types" => {3, <<-WAT},
    (module (type $t0 (sub (struct (field i64))))
      #{(1..10).join('\n') { |i| "(type $t#{i} (sub $t#{i - 1} (struct (field i64))))" }}
      (func (param anyref) (result i64) (struct.get $t10 0 (ref.cast (ref $t10) (local.get 0)))))
    WAT
  "casts to arrays" => {2, <<-WAT},
    (module (func (param anyref) (result i32) (array.len (ref.cast (ref array) (local.get 0)))))
    WAT
  "branches when a cast passes" => {2, <<-WAT},
    (module (type $s (struct (field i64))) (func (param anyref) (result i64)
      (block $l (result (ref $s)) (br_on_cast $l anyref (ref $s) (local.get 0)) (return (i64.const 0)))
      (struct.get $s 0)))
    WAT
  "branches when a cast fails" => {2, <<-WAT},
    (module (type $s (struct (field i64))) (func (param anyref) (result i64)
      (block $l (result anyref) (br_on_cast_fail $l anyref (ref $s) (local.get 0)) (return (struct.get $s 0)))
      (return (i64.const 0))))
    WAT
}

# Functions that jump where something in memory says.
private JUMPS = {
  "calls through tables" => <<-WAT,
    (module (type $f (func (param i32))) (table 10 funcref) (func (param i32)
      (call_indirect (type $f) (local.get 0) (local.get 0))))
    WAT
  "calls through tables with a type that others extend" => <<-WAT,
    (module (type $f (sub (func (param i32)))) (table 10 funcref) (func (param i32)
      (call_indirect (type $f) (local.get 0) (local.get 0))))
    WAT
  "calls of references" => <<-WAT,
    (module (type $f (func)) (func (param (ref null $f)) (call_ref $f (local.get 0))))
    WAT
}

private def check(architecture, source, optimize, metered = false, **options) : SpeculationCheck
  mod = module_info(source)
  SpeculationCheck.new(generate(architecture, mod, metered: metered, optimize: optimize).code, architecture, **options, mod: mod)
end

# Without guards, the same check has to fail: otherwise it would find nothing.
private def expect_guarded(check : SpeculationCheck, file = __FILE__, line = __LINE__) : Nil
  if Awsm::Asm::Speculation::GUARDED
    fail check.problems.join('\n'), file, line unless check.problems.empty?
    check.unstopped.should be_empty, file: file, line: line
  else
    fail "missed that there are no guards", file, line if check.problems.empty?
  end
end

# Code that loads from an unchecked index in the first memory, of which only the low
# half counts if *narrow*.
private def load_from_memory(architecture, narrow : Bool, offset : Int64) : Bytes
  if architecture.a_arch64?
    masm = Awsm::Asm::AArch64.new
    memory = Awsm::JIT::CodeGen::AArch64::MEMORY
    narrow ? masm.add_narrow(16, memory, 0) : masm.add(true, 16, memory, 0)
    masm.mov_imm(17, offset.to_u64)
    masm.ldst_reg(0, 1, 0, 16, 17)
  else
    masm = Awsm::Asm::X86_64.new
    masm.mov(!narrow, 10, 0)
    masm.load(false, 0, Awsm::Asm::X86_64::Mem.new(Awsm::JIT::CodeGen::X86_64::MEMORY, offset.to_i32, 10))
  end
  masm.finish
end

describe "Speculative execution" do
  {Awsm::JIT::Architecture::AArch64, Awsm::JIT::Architecture::X86_64}.each do |architecture|
    {true, false}.each do |optimize|
      describe "of #{optimize ? "optimized" : "baseline"} #{architecture} code" do
        ACCESSES.each do |name, (guarded, reserved, source)|
          it "cannot leave bounds in #{name}" do
            {true, false}.each do |metered|
              check = check(architecture, source, optimize, metered)
              if guarded > 0
                expect_guarded(check)
              else
                check.problems.should be_empty
              end
              check.guarded.should be >= guarded if Awsm::Asm::Speculation::GUARDED
              # The reservation does not depend on guards. Atomic operations may take
              # several accesses.
              reserved == 0 ? check.reserved.should eq(0) : check.reserved.should be >= reserved
            end
          end
        end

        CASTS.each do |name, (count, source)|
          it "cannot confuse types in #{name}" do
            check = check(architecture, source, optimize, references: false)
            expect_guarded(check)
            check.guarded.should be >= count if Awsm::Asm::Speculation::GUARDED
          end
        end

        it "cannot confuse the values of exceptions" do
          source = "(module (tag (param i64)) (func (result i64) (block (result i64) (try_table (catch 0 0) (call 1)) (i64.const 0))) (func))"
          check = check(architecture, source, optimize, references: false)
          # The tag, which every exception has, is read through the reference as it
          # is, but not the value.
          check.problems.size.should eq(Awsm::Asm::Speculation::GUARDED ? 1 : 2)
        end

        JUMPS.each do |name, source|
          it "cannot jump anywhere else in #{name}" do
            check = check(architecture, source, optimize)
            expect_guarded(check)
            check.jumps.should be >= 1 if Awsm::Asm::Speculation::GUARDED
          end
        end

        it "cannot pass another function to a tail call" do
          source = <<-WAT
            (module (type $f (func (param i32))) (table 10 funcref) (func (param i32)
              (return_call_indirect (type $f) (local.get 0) (local.get 0))))
            WAT
          check = check(architecture, source, optimize)
          expect_guarded(check)
          check.passed.should eq SpeculationCheck::Origin::Guarded if Awsm::Asm::Speculation::GUARDED
        end

        it "cannot leave the table of a branch" do
          source = <<-WAT
            (module (func (param i32) (result i32) (block (block (block (block
              (br_table 0 1 2 3 (local.get 0)))
              (return (i32.const 1))) (return (i32.const 2))) (return (i32.const 3))) (i32.const 4)))
            WAT
          check = check(architecture, source, optimize, table: true)
          check.problems.should be_empty
          check.unstopped.empty?.should eq Awsm::Asm::Speculation::GUARDED
          check.guarded.should eq 1
        end
      end
    end

    it "needs a 32-bit index and a low offset to stay in the memory in #{architecture} code" do
      mod = module_info("(module (memory 1))")
      memory64 = module_info("(module (memory i64 1))")
      # The highest offset at which a byte is still in the reserved space.
      last = Awsm::JIT::RESERVED_OFFSETS.to_i64
      narrow = load_from_memory(architecture, true, last)
      whole = load_from_memory(architecture, false, 0)
      far = load_from_memory(architecture, true, last + 1)
      SpeculationCheck.new(narrow, architecture, mod: mod).problems.should be_empty
      SpeculationCheck.new(narrow, architecture, mod: memory64).problems.size.should eq 1
      SpeculationCheck.new(whole, architecture, mod: mod).problems.size.should eq 1
      SpeculationCheck.new(far, architecture, mod: mod).problems.size.should eq 1
    end

    it "cannot call a function of another instance with this one in #{architecture} code" do
      stubs = Awsm::JIT::Stubs.generate(architecture)
      from, to = {0, 1}.map { |i| stubs.offsets[Awsm::JIT::Stub::TailCallOther.value + i] }
      # The function comes from a tail call. If it is of another instance after
      # all, that is switched to.
      check = SpeculationCheck.new(stubs.bytes[from...to], architecture)
      check.jumps.should eq(Awsm::Asm::Speculation::GUARDED ? 1 : 0)
      check.unstopped.empty?.should eq Awsm::Asm::Speculation::GUARDED
    end

    it "stops processors that run past the jumps and returns of #{architecture} stubs" do
      check = SpeculationCheck.new(Awsm::JIT::Stubs.generate(architecture).bytes, architecture)
      check.unstopped.empty?.should eq Awsm::Asm::Speculation::GUARDED
    end

    it "takes as long for both operands of a select in #{architecture} code" do
      %w[i32 i64 f32 f64 v128].each do |type|
        selecting, returning = {"(select (local.get 0) (local.get 1) (local.get 2))", "(local.get 0)"}.map do |body|
          source = "(module (func (param #{type} #{type} i32) (result #{type}) #{body}))"
          {true, false}.map { |optimize| check(architecture, source, optimize).branches }
        end
        selecting.should eq returning
      end
    end
  end
end
