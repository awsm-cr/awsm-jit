# JIT architecture

Validated AST → `Lowering` → register-machine IR (`Ir::Function`) → `CodeGen` (AArch64 or x86-64) → native code.
There is no interpreter. Rare operations call typed Crystal helpers from native code.

## Frames
Wasm stack heights are static, so every local and operand-stack position has a fixed 8-byte slot in a frame on a
bounds-checked value stack (not the fiber's native stack). `v128` takes two slots aligned to two. Branches copy
results to the target's slots; nothing is pushed or popped at run time. Dead code is never lowered.

Calls: the caller writes arguments at the end of its own frame, which is slot 0 onward of the callee's frame. Results
come back in the same place, laid out by the same rule (`Layout.of(types)`). The callee checks once, on entry, that
its whole frame fits the value stack and that the native stack has headroom.

## Registers
| Role | AArch64 | x86-64 |
|---|---|---|
| execution context `ExecContext*` | x19 | r15 |
| instance context `InstanceContext*` | x20 | r14 |
| frame base | x21 | r13 |
| memory 0 base / size | x22 / x23 | r12 / loaded |

`Tier::Baseline` keeps values in their slots between operations. `Tier::Optimized` additionally gives the most used
virtual registers (weighted by loop depth) a machine register for the whole function; they are written back before
anything that can call, throw or yield, and reloaded after.

## Contexts
`ExecContext` is one activation of native code by the host: stack limits, fuel, gas, pending trap or exception,
innermost exception handler. `InstanceContext` belongs to a module instance for life: pointers to function objects,
global cells, memory cells and table cells. Imported entities point at the exporting instance's cells, so there is
nothing to synchronise and cross-instance calls simply switch the instance register.

## References
A reference is one word: 0 is null, an odd value is an `i31`, anything else is a pointer to a `HeapObject`
(function, struct, array, exception, host value). Value stacks, tables, globals and objects are GC-scanned memory, so
unreachable Wasm GC objects are collected by Crystal's GC.

## Traps, exceptions, yielding
A trap stores its code and wasm offset, then restores the native stack pointer saved on entry; no per-call checks.
`try_table` links a handler record in its frame; `throw` jumps to the innermost one, whose landing pad matches
clauses or rethrows. Helpers never let a Crystal exception cross native frames: they return a status.
Loop back-edges and function entries burn fuel and yield the fiber when it runs out. With gas metering on, each
straight-line segment is charged as it is entered.

## Trust
Lowering assumes a validated module; `ModuleInstance` validates unless told the module already was.
