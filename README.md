# awsm-jit

[![CI](https://github.com/awsm-cr/awsm-jit/actions/workflows/ci.yml/badge.svg)](https://github.com/awsm-cr/awsm-jit/actions/workflows/ci.yml)

V8-style **2-tier sandboxed, Fiber-cooperative WebAssembly JIT compiler** in pure Crystal targeting **AArch64 (macOS & Linux)** and **x86_64 (Linux & macOS)**, built on [`awsm-asm`](https://github.com/awsm-cr/awsm-asm).

`awsm-jit` compiles core WebAssembly functions to native machine code while strictly preserving WebAssembly's memory-safety sandbox and Crystal's cooperative Fiber scheduling — with **zero C bindings, zero signal handlers, and zero `setjmp`/`longjmp`**.

## Architecture & Capabilities

- **Host-Architecture-Agnostic Engine (`Awsm::Runtime::JIT::Engine`)**:
  - Automatically dispatches compilation to `AArch64Compiler` on `aarch64` or `X86_64Compiler` on `x86_64`
  - Shared 64-byte C-ABI `JitContext` layout (`X0` on AArch64, `RDI` on x86_64) invoked directly on the active Crystal Fiber stack
- **2-Tier Compilation (`Tier::Baseline` → `Tier::Optimized`)**:
  - **`Tier::Baseline`**: Fast single-pass native lowering for low startup latency
  - **`Tier::Optimized`**: Runs `JIT::Optimizer` (constant folding, algebraic identity elimination, fused loop/branch super-instructions like `LocalIncI32`, `LocalAddLocalI32`, `BranchLocalGeU`) + **hardware register allocation** for hot locals `0..3` (`X27/X28/X14/X15` on AArch64; `R8..R11` on x86_64)
- **Strict Sandbox Guarantees**:
  - W^X executable memory (`ExecutableBuffer`)
  - Explicit unsigned bounds check on every linear memory load/store
  - Explicit division-by-zero & `INT_MIN / -1` overflow checks
  - Explicit call-depth protection (never overflows the Fiber host stack)
  - Direct self-tail-calls (`return_call`) execute in O(1) stack space
  - Traps write a `TrapCode` into `JitContext` and return cleanly to Crystal, where they are raised as typed `Awsm::Error` exceptions
- **Cooperative Fiber Preemption**:
  - Fuel counter decremented on loop back-edges, recursive calls, and tail calls; when fuel reaches `0`, native code invokes `COOPERATIVE_YIELD_FN` (`Fiber.yield`) with dynamic 16-byte stack alignment so CPU-bound Wasm loops never starve sibling Crystal Fibers

## Installation

Add `awsm-jit` to your `shard.yml`:

```yaml
dependencies:
  awsm-jit:
    github: awsm-cr/awsm-jit
```

Run `shards install`.

## Usage

```crystal
require "awsm-jit"

puts "Host architecture: #{Awsm::Runtime::JIT::Engine.architecture}"
puts "JIT supported:     #{Awsm::Runtime::JIT::Engine.supported?}"

# Compile a flat bytecode IR function at Tier::Optimized
ir = Awsm::Runtime::BytecodeCompiler.compile(func_type, func_body, locals)
if ir && (jit_fn = Awsm::Runtime::JIT::Engine.compile(ir, 0_u32, Awsm::Runtime::JIT::Tier::Optimized))
  results = Awsm::Runtime::JIT::Engine.run(
    jit_fn,
    [Awsm::Runtime::Value.i32(1000)]
  )
  puts results[0].as_i32
end
```

## Development & Testing

```bash
crystal spec
crystal spec -Dmt
crystal tool format --check
```

## License

MIT — see [LICENSE](LICENSE).
