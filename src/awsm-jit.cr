require "awsm-ast"
require "awsm-asm"
require "./awsm/jit/module_code"
require "./awsm/jit/aarch64_vector"
require "./awsm/jit/aarch64_atomic"
require "./awsm/jit/x86_64_vector"
require "./awsm/jit/x86_64_atomic"

# WebAssembly in pure Crystal, made of the shards at https://github.com/awsm-cr.
module Awsm
  # Compiles WebAssembly functions to machine code. See `JIT::ModuleCode`.
  module JIT
  end
end
