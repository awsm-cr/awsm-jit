# awsm-jit

[![CI](https://github.com/awsm-cr/awsm-jit/actions/workflows/ci.yml/badge.svg)](https://github.com/awsm-cr/awsm-jit/actions/workflows/ci.yml)

Compiles WebAssembly 3.0 to machine code for AArch64 and x86-64, in pure Crystal.

This is the compiler behind [`awsm-runtime`](https://github.com/awsm-cr/awsm-runtime), which provides what compiled code needs to run. Use that shard, or [`awsm`](https://github.com/awsm-cr/awsm), to run WebAssembly. Use this one to look at or store machine code.

- Compiles **every instruction** of WebAssembly 3.0, including SIMD, garbage collection, exceptions, tail calls, multiple memories and 64-bit addresses. There is no interpreter to fall back to.
- Compiles the atomic instructions of the threads proposal to sequentially consistent machine instructions. On AArch64 these are exclusive loads and stores, which every processor has.
- Compiles the unfinished proposal shared-everything-threads the same way. Its atomic instructions are sequentially consistent whatever order they ask for, and those of the proposal for acquire-release atomics likewise.
- Has two tiers: baseline code, which is quick to generate, so that programs start at once, and code with register allocation for functions that turn out to be used a lot, which another thread generates while the program goes on. A loop that is running continues in the better code.
- Counts instructions only if asked to. Otherwise no code for it is generated.
- Lets other fibers run during long computations.
- Counts the work of compiling for an `Awsm::WorkLimit`, which can also stop it. Functions that would take quadratic time to allocate registers for do without them.
- Leaves most bounds checks of memories to the processor, and turns the signals `SEGV` and `BUS` that come from them into traps. [See below](#signals). No C.
- Keeps processors that run ahead of a check from using what it rejects. `-Dawsm_no_speculation_guards` turns that off. See [what this covers](https://github.com/awsm-cr/awsm/blob/main/SECURITY.md#side-channels).

CI runs the [official testsuite](https://github.com/awsm-cr/awsm/tree/main/conformance) with every change, on both architectures and with each tier.

On x86-64 it needs a processor with SSE 4.1 and POPCNT, which all have had since about 2009.

## Installation

Add this to your `shard.yml` and run `shards install`:

```yaml
dependencies:
  awsm-jit:
    github: awsm-cr/awsm-jit
    version: ~> 0.1.0
```

## Usage

```crystal
require "awsm-jit"
require "awsm-validator"
require "awsm-wat"

mod = Awsm::Text::Parser.parse(%[(module (func (param i32) (result i32) (i32.add (local.get 0) (i32.const 1))))])
info = Awsm::JIT::ModuleInfo.new(mod, Awsm::Validation::Validator.validate(mod))

function = Awsm::JIT::Lowering.lower(info, 0_u32, metered: false)
code = Awsm::JIT::CodeGen.generate(Awsm::JIT::Architecture::AArch64, info, function, optimize: true)
puts code.code.hexstring
```

Any host can generate code for either architecture. [ARCHITECTURE.md](ARCHITECTURE.md) explains the design.

## Signals

The first module that is compiled installs a handler for `SEGV` and `BUS` in the whole process. It deals with faults that generated code causes in its own memory, and passes all others to the handler that was there before, so Crystal still reports invalid memory accesses. On macOS it no longer reports that the stack of the main thread overflowed: the process ends without a message.

If your program or a library handles these signals too, install that handler first, or have it pass on what it does not know. Otherwise compile with `-Dawsm_explicit_bounds_checks`: then code compares every address with the size of the memory, which makes it somewhat slower, and no signal is touched. A debugger may stop at these signals. Tell it to pass them on.

## License

MIT, see [LICENSE](LICENSE).
