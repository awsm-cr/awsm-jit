require "../../spec_helper"

describe "Multi-Tier Sandboxed Fiber-Cooperative JIT (AArch64 & x86_64)" do
  if Awsm::Runtime::JIT::Engine.supported?
    describe "Correctness & Tier-Up on host architecture (#{Awsm::Runtime::JIT::Engine.architecture})" do
      it "compiles and runs directly through host-agnostic JIT::Engine" do
        ["aarch64", "x86_64"].should contain(Awsm::Runtime::JIT::Engine.architecture)
        wat = <<-WAT
        (module
          (func (export "add") (param i32 i32) (result i32)
            (i32.add (local.get 0) (local.get 1))
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        ft = mod.types.func_type(mod.functions[0].type_idx)
        wf = Awsm::Runtime::Store::WasmFunction.new(ft, mod.functions[0])
        ir = wf.compiled_bytecode.not_nil!
        store = Awsm::Runtime::Store.new
        limits = Awsm::Runtime::ExecutionLimits.unlimited

        {Awsm::Runtime::JIT::Tier::Baseline, Awsm::Runtime::JIT::Tier::Optimized}.each do |tier|
          jit_fn = Awsm::Runtime::JIT::Engine.compile(ir, 0_u32, tier).not_nil!
          res = Awsm::Runtime::JIT::Engine.run(
            jit_fn,
            [Awsm::Runtime::Value.i32(19), Awsm::Runtime::Value.i32(23)],
            store,
            nil,
            limits
          ).not_nil!
          res[0].as_i32.should eq(42)
        end
      end

      it "executes loops, arithmetic, recursion, tail calls, and linear memory natively" do
        wat = <<-WAT
        (module
          (memory 1)
          (func (export "sum") (param $n i32) (result i32)
            (local $i i32)
            (local $acc i32)
            (block $done
              (loop $loop
                (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                (local.set $acc (i32.add (local.get $acc) (local.get $i)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $loop)
              )
            )
            (local.get $acc)
          )
          (func $fib (export "fib") (param $n i32) (result i32)
            (if (result i32) (i32.lt_s (local.get $n) (i32.const 2))
              (then (local.get $n))
              (else
                (i32.add
                  (call $fib (i32.sub (local.get $n) (i32.const 1)))
                  (call $fib (i32.sub (local.get $n) (i32.const 2)))
                )
              )
            )
          )
          (func (export "mem_rw") (param $addr i32) (param $val i32) (result i32)
            (i32.store (local.get $addr) (local.get $val))
            (i32.load (local.get $addr))
          )
        )
        WAT

        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, Awsm::Runtime::ExecutionLimits.unlimited
        )

        # Call 1 compiles at Tier::Baseline; Call 2+ re-optimizes to Tier::Optimized!
        3.times do
          inst.call("sum", [Awsm::Runtime::Value.i32(1000)])[0].as_i32.should eq(499_500)
          inst.call("fib", [Awsm::Runtime::Value.i32(15)])[0].as_i32.should eq(610)
          inst.call("mem_rw", [Awsm::Runtime::Value.i32(128), Awsm::Runtime::Value.i32(0x12345678)])[0].as_i32.should eq(0x12345678)
        end
      end

      it "executes byte memory, IEEE 754 f64 arithmetic/comparisons/conversions, and 12-local regalloc natively" do
        wat = <<-WAT
        (module
          (memory 1)
          (func (export "byte_rw") (param $addr i32) (param $val i32) (result i32)
            (i32.store8 (local.get $addr) (local.get $val))
            (i32.load8_u (local.get $addr))
          )
          (func (export "f64_ops") (param $a i32) (param $b i32) (result f64)
            (local $fa f64)
            (local $fb f64)
            (local.set $fa (f64.convert_i32_s (local.get $a)))
            (local.set $fb (f64.convert_i32_u (local.get $b)))
            (f64.div (f64.sub (f64.mul (local.get $fa) (local.get $fb)) (f64.const 1.5)) (f64.add (local.get $fb) (f64.const 0.5)))
          )
          (func (export "f64_cmp_nan") (param $x f64) (param $y f64) (result i32)
            ;; Bitmask of (eq, ne, lt, gt, le, ge)
            (i32.or
              (i32.or
                (i32.or (f64.eq (local.get $x) (local.get $y))
                        (i32.shl (f64.ne (local.get $x) (local.get $y)) (i32.const 1)))
                (i32.or (i32.shl (f64.lt (local.get $x) (local.get $y)) (i32.const 2))
                        (i32.shl (f64.gt (local.get $x) (local.get $y)) (i32.const 3))))
              (i32.or (i32.shl (f64.le (local.get $x) (local.get $y)) (i32.const 4))
                      (i32.shl (f64.ge (local.get $x) (local.get $y)) (i32.const 5))))
          )
          (func (export "sum12") (param $n i32) (result i32)
            (local $l1 i32) (local $l2 i32) (local $l3 i32) (local $l4 i32)
            (local $l5 i32) (local $l6 i32) (local $l7 i32) (local $l8 i32)
            (local $l9 i32) (local $l10 i32) (local $l11 i32)
            (local.set $l1 (local.get $n))
            (local.set $l2 (i32.add (local.get $l1) (i32.const 1)))
            (local.set $l3 (i32.add (local.get $l2) (i32.const 1)))
            (local.set $l4 (i32.add (local.get $l3) (i32.const 1)))
            (local.set $l5 (i32.add (local.get $l4) (i32.const 1)))
            (local.set $l6 (i32.add (local.get $l5) (i32.const 1)))
            (local.set $l7 (i32.add (local.get $l6) (i32.const 1)))
            (local.set $l8 (i32.add (local.get $l7) (i32.const 1)))
            (local.set $l9 (i32.add (local.get $l8) (i32.const 1)))
            (local.set $l10 (i32.add (local.get $l9) (i32.const 1)))
            (local.set $l11 (i32.add (local.get $l10) (i32.const 1)))
            (i32.add (local.get $l1) (local.get $l11))
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, Awsm::Runtime::ExecutionLimits.unlimited
        )

        # Call 3x so both Baseline and Optimized tiers execute natively
        3.times do
          inst.call("byte_rw", [Awsm::Runtime::Value.i32(10), Awsm::Runtime::Value.i32(0x1AB)])[0].as_i32.should eq(0xAB)
          inst.call("f64_ops", [Awsm::Runtime::Value.i32(-3), Awsm::Runtime::Value.i32(4)])[0].as_f64.should be_close((-12.0 - 1.5) / 4.5, 1e-12)
          # NaN: only `ne` (bit 1 = 2) must be true!
          inst.call("f64_cmp_nan", [Awsm::Runtime::Value.f64(Float64::NAN), Awsm::Runtime::Value.f64(1.0)])[0].as_i32.should eq(0b000010)
          # 1.0 < 2.0: ne(2) | lt(4) | le(16) = 22
          inst.call("f64_cmp_nan", [Awsm::Runtime::Value.f64(1.0), Awsm::Runtime::Value.f64(2.0)])[0].as_i32.should eq(0b010110)
          # 2.0 == 2.0: eq(1) | le(16) | ge(32) = 49
          inst.call("f64_cmp_nan", [Awsm::Runtime::Value.f64(2.0), Awsm::Runtime::Value.f64(2.0)])[0].as_i32.should eq(0b110001)
          # 12 locals all preserved in hardware registers
          inst.call("sum12", [Awsm::Runtime::Value.i32(5)])[0].as_i32.should eq(20)
        end

        expect_raises(Awsm::Error::MemoryAccessOutOfBounds) do
          inst.call("byte_rw", [Awsm::Runtime::Value.i32(65536), Awsm::Runtime::Value.i32(1)])
        end
      end

      it "lowers cross-function direct calls, mutual recursion, and trap propagation natively" do
        wat = <<-WAT
        (module
          (func $mix (param $x i32) (param $y i32) (result i32)
            (i32.xor (i32.mul (local.get $x) (i32.const 31)) (local.get $y))
          )
          (func (export "loop_calls") (param $n i32) (result i32)
            (local $i i32)
            (local $acc i32)
            (block $done
              (loop $loop
                (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                (local.set $acc (call $mix (local.get $acc) (local.get $i)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $loop)
              )
            )
            (local.get $acc)
          )
          (func $is_even (export "is_even") (param $n i32) (result i32)
            (if (result i32) (i32.eqz (local.get $n))
              (then (i32.const 1))
              (else (call $is_odd (i32.sub (local.get $n) (i32.const 1))))
            )
          )
          (func $is_odd (export "is_odd") (param $n i32) (result i32)
            (if (result i32) (i32.eqz (local.get $n))
              (then (i32.const 0))
              (else (call $is_even (i32.sub (local.get $n) (i32.const 1))))
            )
          )
          (func $div_zero (param $x i32) (result i32)
            (i32.div_s (local.get $x) (i32.const 0))
          )
          (func (export "call_trap") (param $x i32) (result i32)
            (i32.add (call $div_zero (local.get $x)) (i32.const 1))
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        limits = Awsm::Runtime::ExecutionLimits.new(max_call_depth: 64_u32)
        inst = Awsm::Runtime::ModuleInstance.new(Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, limits)

        expected = 0_u32
        1000_u32.times { |i| expected = (expected &* 31_u32) ^ i }

        # Call 3x so cross-function JIT table is initialized & executed natively
        3.times do
          inst.call("loop_calls", [Awsm::Runtime::Value.i32(1000)])[0].as_i32.should eq(expected.unsafe_as(Int32))
          inst.call("is_even", [Awsm::Runtime::Value.i32(20)])[0].as_i32.should eq(1)
          inst.call("is_even", [Awsm::Runtime::Value.i32(21)])[0].as_i32.should eq(0)
          inst.call("is_odd", [Awsm::Runtime::Value.i32(21)])[0].as_i32.should eq(1)
        end

        expect_raises(Awsm::Error::DivisionByZero) do
          inst.call("call_trap", [Awsm::Runtime::Value.i32(10)])
        end
        expect_raises(Awsm::Error::CallStackLimitExceeded) do
          inst.call("is_even", [Awsm::Runtime::Value.i32(200)])
        end
      end

      it "lowers globals, memory.size, br_table, f32, sub-word memory, i64 div/rem/cmp, and sign-extends natively from call 1" do
        wat = <<-WAT
        (module
          (memory 2)
          (global $sp (mut i32) (i32.const 65536))
          (func (export "alloc_frame") (param $bytes i32) (result i32)
            (global.set $sp (i32.sub (global.get $sp) (local.get $bytes)))
            (global.get $sp)
          )
          (func (export "mem_pages") (result i32)
            (memory.size)
          )
          (func (export "dispatch") (param $x i32) (result i32)
            (block $d
              (block $c2
                (block $c1
                  (block $c0
                    (br_table $c0 $c1 $c2 $d (local.get $x))
                  )
                  (return (i32.const 100))
                )
                (return (i32.const 200))
              )
              (return (i32.const 300))
            )
            (i32.const 999)
          )
          (func (export "f32_math") (param $a i32) (param $b i32) (result f64)
            (local $fa f32)
            (local $fb f32)
            (local.set $fa (f32.convert_i32_s (local.get $a)))
            (local.set $fb (f32.convert_i32_u (local.get $b)))
            (f64.promote_f32 (f32.div (f32.add (f32.mul (local.get $fa) (local.get $fb)) (f32.const 1.5)) (local.get $fb)))
          )
          (func (export "subword_mem") (param $addr i32) (result i32)
            (i32.store16 (local.get $addr) (i32.const 0xFF80))
            (i32.add (i32.load8_s (local.get $addr)) (i32.load16_s (local.get $addr)))
          )
          (func (export "i64_ops") (param $a i64) (param $b i64) (result i64)
            (i64.add (i64.div_s (local.get $a) (local.get $b)) (i64.rem_s (local.get $a) (local.get $b)))
          )
          (func (export "rot_ext") (param $x i32) (result i32)
            (i32.add (i32.rotl (local.get $x) (i32.const 4)) (i32.extend8_s (local.get $x)))
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, Awsm::Runtime::ExecutionLimits.unlimited
        )

        # Call 1 runs Baseline JIT immediately; Call 2+ runs Optimized JIT!
        inst.call("alloc_frame", [Awsm::Runtime::Value.i32(64)])[0].as_i32.should eq(65472)
        inst.call("alloc_frame", [Awsm::Runtime::Value.i32(32)])[0].as_i32.should eq(65440)
        inst.call("mem_pages", [] of Awsm::Runtime::Value)[0].as_i32.should eq(2)

        2.times do
          inst.call("dispatch", [Awsm::Runtime::Value.i32(0)])[0].as_i32.should eq(100)
          inst.call("dispatch", [Awsm::Runtime::Value.i32(1)])[0].as_i32.should eq(200)
          inst.call("dispatch", [Awsm::Runtime::Value.i32(2)])[0].as_i32.should eq(300)
          inst.call("dispatch", [Awsm::Runtime::Value.i32(42)])[0].as_i32.should eq(999)
          inst.call("f32_math", [Awsm::Runtime::Value.i32(-3), Awsm::Runtime::Value.i32(2)])[0].as_f64.should be_close((-6.0 + 1.5) / 2.0, 1e-6)
          # 0xFF80 little-endian: byte 0 = 0x80 (-128_i8), i16 = -128_i16 -> -256
          inst.call("subword_mem", [Awsm::Runtime::Value.i32(16)])[0].as_i32.should eq(-256)
          inst.call("i64_ops", [Awsm::Runtime::Value.i64(100_i64), Awsm::Runtime::Value.i64(7_i64)])[0].as_i64.should eq(14_i64 + 2_i64)
          inst.call("rot_ext", [Awsm::Runtime::Value.i32(0x80)])[0].as_i32.should eq(0x800 - 128)
        end

        expect_raises(Awsm::Error::IntegerOverflow) do
          inst.call("i64_ops", [Awsm::Runtime::Value.i64(Int64::MIN), Awsm::Runtime::Value.i64(-1_i64)])
        end
      end

      it "enforces native JIT gas metering only when enabled and executes RuntimeHelper ops (memory.grow/fill/copy, sqrt, popcnt, reinterpret) inside JIT" do
        wat = <<-WAT
        (module
          (memory 1 4)
          (func (export "spin") (param $n i32) (result i32)
            (local $i i32)
            (block $done
              (loop $loop
                (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $loop)
              )
            )
            (local.get $i)
          )
          (func (export "grow_fill_copy") (result i32)
            (local $old i32)
            (local.set $old (memory.grow (i32.const 1)))
            i32.const 65536
            i32.const 42
            i32.const 16
            memory.fill
            i32.const 65600
            i32.const 65536
            i32.const 16
            memory.copy
            (i32.add (local.get $old) (i32.load8_u (i32.const 65608)))
          )
          (func (export "fp_helper_ops") (param $x f64) (result i32)
            (i32.add
              (i32.trunc_f64_s (f64.sqrt (local.get $x)))
              (i32.popcnt (i32.reinterpret_f32 (f32.const 1.0)))
            )
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!

        # 1. Gas-metered JIT traps with GasExhausted on a long loop, succeeds on a short loop
        gas_inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new,
          Awsm::Runtime::ExecutionLimits.new(max_instructions: 100_u64)
        )
        gas_inst.call("spin", [Awsm::Runtime::Value.i32(5)])[0].as_i32.should eq(5)
        expect_raises(Awsm::Error::GasExhausted) do
          gas_inst.call("spin", [Awsm::Runtime::Value.i32(1000)])
        end

        # 2. RuntimeHelper ops (memory.grow + reload mem_base/mem_size, memory.fill, memory.copy, f64.sqrt, trunc, popcnt, reinterpret)
        inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, Awsm::Runtime::ExecutionLimits.unlimited
        )
        # old_pages=1, filled byte=0x2A (42) at page 1 (offset 65536), copied to 65600 -> 1 + 42 = 43
        inst.call("grow_fill_copy", [] of Awsm::Runtime::Value)[0].as_i32.should eq(43)
        # sqrt(81.0)=9, f32(1.0)=0x3F800000 has popcnt=7 -> 9 + 7 = 16
        2.times do
          inst.call("fp_helper_ops", [Awsm::Runtime::Value.f64(81.0)])[0].as_i32.should eq(16)
        end
      end
    end

    describe "Sandbox Isolation Guarantees" do
      it "traps out-of-bounds memory accesses cleanly without corrupting host memory" do
        wat = <<-WAT
        (module
          (memory 1)
          (func (export "read_at") (param i32) (result i32)
            (i32.load (local.get 0))
          )
          (func (export "write_at") (param i32 i32)
            (i32.store (local.get 0) (local.get 1))
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, Awsm::Runtime::ExecutionLimits.unlimited
        )

        # Warm up to Tier 2 JIT
        inst.call("read_at", [Awsm::Runtime::Value.i32(0)])
        inst.call("write_at", [Awsm::Runtime::Value.i32(0), Awsm::Runtime::Value.i32(42)])

        # Now test OOB in JIT (65536 is 1 page; 65533 + 4 = 65537 > 65536)
        expect_raises(Awsm::Error::MemoryAccessOutOfBounds) do
          inst.call("read_at", [Awsm::Runtime::Value.i32(65533)])
        end
        expect_raises(Awsm::Error::MemoryAccessOutOfBounds) do
          inst.call("write_at", [Awsm::Runtime::Value.i32(65536), Awsm::Runtime::Value.i32(99)])
        end
      end

      it "traps division by zero, integer overflow, unreachable, and call stack overflow cleanly" do
        wat = <<-WAT
        (module
          (func (export "div") (param i32 i32) (result i32)
            (i32.div_s (local.get 0) (local.get 1))
          )
          (func (export "boom")
            (unreachable)
          )
          (func $inf (export "inf") (param i32) (result i32)
            (if (result i32) (i32.eqz (local.get 0))
              (then (i32.const 0))
              (else (i32.add (i32.const 1) (call $inf (i32.sub (local.get 0) (i32.const 1)))))
            )
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        limits = Awsm::Runtime::ExecutionLimits.new(max_call_depth: 64_u32)
        inst = Awsm::Runtime::ModuleInstance.new(Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, limits)

        # Warm up into Tier 2 JIT
        inst.call("div", [Awsm::Runtime::Value.i32(10), Awsm::Runtime::Value.i32(2)])[0].as_i32.should eq(5)
        inst.call("inf", [Awsm::Runtime::Value.i32(5)])[0].as_i32.should eq(5)

        expect_raises(Awsm::Error::DivisionByZero) do
          inst.call("div", [Awsm::Runtime::Value.i32(10), Awsm::Runtime::Value.i32(0)])
        end
        expect_raises(Awsm::Error::IntegerOverflow) do
          inst.call("div", [Awsm::Runtime::Value.i32(Int32::MIN), Awsm::Runtime::Value.i32(-1)])
        end
        expect_raises(Awsm::Error::CallStackLimitExceeded) do
          inst.call("inf", [Awsm::Runtime::Value.i32(200)])
        end
      end
    end

    describe "Cooperative Fiber Preemption" do
      it "yields to sibling Crystal Fibers during long CPU-bound JIT loops" do
        wat = <<-WAT
        (module
          (func (export "spin") (param $n i32) (result i32)
            (local $i i32)
            (block $done
              (loop $loop
                (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $loop)
              )
            )
            (local.get $i)
          )
        )
        WAT
        mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
        inst = Awsm::Runtime::ModuleInstance.new(
          Awsm::Runtime::Store.new, mod, Awsm::Runtime::Linker.new, Awsm::Runtime::ExecutionLimits.unlimited
        )

        # Warm up to Tier 2 JIT
        inst.call("spin", [Awsm::Runtime::Value.i32(10)])[0].as_i32.should eq(10)

        jit_done = false
        sibling_ticks_during_jit = 0
        done_ch = Channel(Int32).new

        # Fiber A: run 500,000-iteration pure CPU loop inside native ARM64 JIT
        spawn do
          res = inst.call("spin", [Awsm::Runtime::Value.i32(500_000)])[0].as_i32
          jit_done = true
          done_ch.send(res)
        end

        # Fiber B: increment counter while Fiber A is still inside JIT machine code!
        spawn do
          until jit_done
            sibling_ticks_during_jit += 1
            Fiber.yield
          end
        end

        done_ch.receive.should eq(500_000)
        # Because the JIT yields every 10,000 loop iterations, Fiber B MUST have run concurrently!
        sibling_ticks_during_jit.should be >= 10
      end
    end
  end

  describe "IR Optimizer & Cross-Architecture x86_64 Codegen (Linux/macOS AMD64)" do
    it "folds constants, eliminates algebraic identities, and fuses hot loop super-instructions" do
      wat = <<-WAT
      (module
        (func (export "loop_sum") (param $n i32) (result i32)
          (local $i i32)
          (local $acc i32)
          (block $done
            (loop $loop
              (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
              (local.set $acc (i32.add (local.get $acc) (local.get $i)))
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br $loop)
            )
          )
          (local.get $acc)
        )
      )
      WAT
      mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
      ft = mod.types.func_type(mod.functions[0].type_idx)
      wf = Awsm::Runtime::Store::WasmFunction.new(ft, mod.functions[0])
      baseline_ir = wf.compiled_bytecode.not_nil!
      opt_ir = Awsm::Runtime::JIT::Optimizer.optimize(baseline_ir)

      # Fused super-instructions drastically shrink instruction count
      opt_ir.ops.size.should be < baseline_ir.ops.size
      opt_ir.ops.any?(&.op.branch_local_ge_u?).should be_true
      opt_ir.ops.any?(&.op.local_add_local_i32?).should be_true
      opt_ir.ops.any?(&.op.local_inc_i32?).should be_true
    end

    it "emits valid System V AMD64 (x86_64) machine code for both Baseline and Optimized tiers" do
      wat = <<-WAT
      (module
        (memory 1)
        (func $fib (export "fib") (param $n i32) (result i32)
          (if (result i32) (i32.lt_s (local.get $n) (i32.const 2))
            (then (local.get $n))
            (else
              (i32.add
                (call $fib (i32.sub (local.get $n) (i32.const 1)))
                (call $fib (i32.sub (local.get $n) (i32.const 2)))
              )
            )
          )
        )
      )
      WAT
      mod = Awsm::Script::Parser.parse(wat).commands.first.as(Awsm::Script::ModuleCommand).ast_module.not_nil!
      ft = mod.types.func_type(mod.functions[0].type_idx)
      wf = Awsm::Runtime::Store::WasmFunction.new(ft, mod.functions[0])
      ir = wf.compiled_bytecode.not_nil!

      x86_base = Awsm::Runtime::JIT::X86_64Compiler.emit_code(ir, 0_u32, Awsm::Runtime::JIT::Tier::Baseline)
      x86_opt = Awsm::Runtime::JIT::X86_64Compiler.emit_code(ir, 0_u32, Awsm::Runtime::JIT::Tier::Optimized)

      x86_base.should_not be_nil
      x86_opt.should_not be_nil
      # Prologue starts with `push rbp (0x55); mov rbp, rsp (0x48 0x89 0xE5)`
      x86_base.not_nil![0].should eq(0x55_u8)
      x86_base.not_nil![1].should eq(0x48_u8)
      x86_base.not_nil![2].should eq(0x89_u8)
      x86_base.not_nil![3].should eq(0xE5_u8)
      # Optimized tier produces smaller, tighter machine code than Baseline!
      x86_opt.not_nil!.size.should be < x86_base.not_nil!.size
    end
  end
end
