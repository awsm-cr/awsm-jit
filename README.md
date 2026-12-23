# awsm-jit

[![CI](https://github.com/awsm-cr/awsm-jit/actions/workflows/ci.yml/badge.svg)](https://github.com/awsm-cr/awsm-jit/actions/workflows/ci.yml)

V8-style 2-tier (`Tier::Baseline` → `Tier::Optimized`) sandboxed, Fiber-cooperative WebAssembly JIT compiler for **AArch64** (macOS/Linux) and **x86_64** (Linux/macOS), built on [`awsm-asm`](https://github.com/awsm-cr/awsm-asm).

- **W^X memory isolation** & explicit unsigned bounds checks on every linear memory access
- **Zero signal handlers / zero `longjmp`**: traps return typed error codes cleanly to Crystal
- **Cooperative Fiber preemption**: fuel-based `Fiber.yield` on loop back-edges and calls
- **Tier 2 optimizer**: constant folding, algebraic simplification, fused super-instructions, and hardware register allocation for hot locals

Part of the [`awsm-cr`](https://github.com/awsm-cr) ecosystem.

## Installation

```yaml
dependencies:
  awsm-jit:
    github: awsm-cr/awsm-jit
```

## Usage

```crystal
require "awsm-jit"

puts "Host JIT architecture: #{Awsm::Runtime::JIT::Engine.architecture}"
puts "Supported: #{Awsm::Runtime::JIT::Engine.supported?}"
```

## License

MIT — see [LICENSE](LICENSE).
