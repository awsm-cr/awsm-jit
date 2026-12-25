# Architecture

```
validated AST ─ Lowering ─▶ IR ─ CodeGen (AArch64 or X86_64) ─▶ machine code ─ ModuleCode ─▶ executable memory
```

There is no interpreter. Everything the generated code cannot do inline is a call to a typed helper that `awsm-runtime` provides.

## Tiers

The IR is the same for both tiers; they differ in where values live.

- **Baseline** keeps every value in its stack slot. Compiling is a single pass.
- **Optimized** runs `Allocation` first, which gives values machine registers, weighted by loop depth.

`Tier::Automatic` optimizes functions with loops when they are first called, since they may never return, and others after 1000 calls. Functions compile when they are first called. Constant expressions are functions too.

## Frames

The height of the operand stack is static in WebAssembly, so each local and operand has a fixed 8-byte slot in a frame on a separate value stack. A `v128` takes two slots. Callers write arguments at the end of their own frame, which is where the frame of the callee begins; results come back in the same place (`Layout`).

Each call checks that the frame of the callee fits. Frames have a minimum size, so any recursion exhausts the value stack, and the value stack is sized so that it is exhausted before the native stack.

## Registers

| Role | AArch64 | x86-64 |
| --- | --- | --- |
| context | x19 | r15 |
| instance | x20 | r14 |
| frame | x21 | r13 |
| base of memory 0 | x22 | r12 |
| size of memory 0 | x23 | in the context |
| quantum | x28 | in the context |

No other register survives a call. `Allocation#across` lists, for each call, exactly the registers whose values are needed afterwards; only those are saved.

## Data shared with the runtime

`Abi` describes it. An `Abi::Context` belongs to one call from the host. An `Abi::Instance` belongs to a module instance and is followed by its functions, globals and pointers to its memories and tables. Imported entities are pointers to the cell of the instance that defines them, so nothing is ever copied back and forth.

Generated code refers to neither instances nor absolute addresses. All instances of a module share it, and it can be stored and loaded elsewhere. `ABI_VERSION` identifies its assumptions.

References are single words: zero is null, odd words are `i31`, words that end in binary `10` are host references, and others are pointers. Value stacks, tables, globals and objects are visible to Crystal's garbage collector, which therefore also collects WebAssembly's objects.

## Shared memories

Other threads can grow a shared memory at any time, so the known size of memory 0 may be out of date. It is only ever too small, because memories neither shrink nor move. Code therefore accepts an address below it as usual, and one above it only is out of bounds if it also is above the current size, which deferred code loads. The runtime makes pages accessible before it publishes the new size.

Atomic instructions check alignment, then bounds, and are sequentially consistent: `ldar`, `stlr` and loops of `ldaxr` and `stlxr` on AArch64, plain loads and locked instructions on x86-64. No pass removes or reorders them.

## Shared objects

Code for the shared-everything-threads proposal reads and writes globals, tables, structs and arrays that several threads use with the same instructions as shared memories, sequentially consistent whatever the ordering asked for. A new shared object is written completely before a barrier (`dmb ishst` on AArch64, nothing on x86-64) and only then becomes reachable. Vectors in mutable shared globals do not fit a register and go through helpers, which lock. `publish` is a barrier (`dmb ish`) that also orders the reads before it. Waiting and notifying call the runtime.

Every thread has a block with its values of the thread-local globals of a store, which the context refers to. The code compares the place of a global with the size of the block and turns the address into zero, without a branch, if the block is too small. Only then it calls a helper, which enlarges it. Modules that do not use the proposal get the same code as without it.

## Speculative execution

A processor may run past a check before it knows the outcome. What it could reach then must be harmless.

**Memories with 32-bit addresses** need nothing but the bounds check for that. Whoever creates one reserves `RESERVED_MEMORY` bytes of address space from its base on, whatever its size and maximum are: 4 GiB for the address, and `RESERVED_OFFSETS` (32 MiB) for the offset and size of the access. All of it is the memory's own or inaccessible. Two things must stay true for this:

- The base comes from the register for the first memory, or from what the instance knows about the memory, never from anything a guess could change.
- The index is 32 bits wide in the instruction that computes the address (`uxtw` on `aarch64`), or in the one before it (`mov` of 32 bits on `x86_64`). Every 32-bit value in a register or slot has a high half of zeros, but the address does not rely on it, because a processor may also guess that a slot has the value it had before.

The bounds check still decides what the program does. No signal is ever handled.

**Everything else** that a check protects is made harmless without a branch, with `csel` or `cmov` right after the jump to the trap, while the flags are the same:

- **Memories with 64-bit addresses, and accesses that end more than `RESERVED_OFFSETS` after their address.** The address becomes 0 if the memory always has at least offset and size of the access. Otherwise the sum of base, address and offset does. If later accesses can do without a check thanks to this one, it is the register with the address that is cleared, and its slot no longer counts as a copy. Otherwise it is a scratch register, so that computing the next address need not wait for the check.
- **Tables and arrays.** The address of the element becomes 0. The size of a null array is read before it is known to be null, from an address where nothing is mapped.
- **References** whose type a cast, a `catch` or an indirect call has compared (`IR::Op::Guard`). Subtyping looks at a fixed place in the list of ancestors, which has at least `MIN_ANCESTORS` entries, so that only deep types need a check of the depth, and a guard after it.
- **`br_table`** clears nothing: it replaces a high index by that of the default.

Barriers follow returns and indirect jumps, where they are never executed.

`spec/speculation_spec.cr` decodes machine code and follows every value from operands to addresses. It fails if an access or jump uses one that no guard cleared, or if a guard tests another condition than the branch before it. For memories with 32-bit addresses it follows which range each register can have, and accepts an access without a guard only if all of that range is reserved. New instructions that check something belong there. With `-Dawsm_no_speculation_guards` it expects to find what is missing.

## Traps, exceptions and yielding

Generated code checks addresses and operands explicitly and never relies on signals. A trap leaves all native frames at once by restoring the stack pointer that `Stub::Enter` saved.

`try_table` costs nothing until something is thrown. `CompiledFunction#handlers` and `#sites` tell the runtime which handler covers the instruction that made a call, and it walks the frames to find one.

Calls and loop iterations use up a quantum. When it is spent, the code calls back so that other fibers can run. With metering, every instruction uses it up, and the same check also enforces the limit. Without metering no counting code is generated.

## Trust

Lowering relies on the types that validation computed. `ModuleInfo` can only be created from `ResolvedTypes`, which the validator returns.
