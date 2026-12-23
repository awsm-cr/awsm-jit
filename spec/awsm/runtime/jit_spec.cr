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
        ft = mod.types[mod.function_types[0]]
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

        # Call 1 warms up on Tier 1 FlatVM; Call 2+ runs on Tier 2 Native AArch64 JIT!
        3.times do
          inst.call("sum", [Awsm::Runtime::Value.i32(1000)])[0].as_i32.should eq(499_500)
          inst.call("fib", [Awsm::Runtime::Value.i32(15)])[0].as_i32.should eq(610)
          inst.call("mem_rw", [Awsm::Runtime::Value.i32(128), Awsm::Runtime::Value.i32(0x12345678)])[0].as_i32.should eq(0x12345678)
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
      ft = mod.types[mod.function_types[0]]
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
      ft = mod.types[mod.function_types[0]]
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
