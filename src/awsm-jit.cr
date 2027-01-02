require "awsm-ast"
require "awsm-asm"
require "./awsm/jit/module_code"
require "./awsm/jit/aarch64_vector"
require "./awsm/jit/aarch64_atomic"
require "./awsm/jit/x86_64_vector"
require "./awsm/jit/x86_64_atomic"

# WebAssembly in pure Crystal, made of the shards at https://github.com/awsm-cr.
module Awsm
  # Compiles WebAssembly functions to native machine code for AArch64 and
  # x86-64. See `JIT::ModuleCode` for the main entry point.
  #
  # ```
  # info = Awsm::JIT::ModuleInfo.new(ast_module, resolved_types)
  # code = Awsm::JIT::ModuleCode.new(info)
  # entry = code.compile(0)
  # ```
  module JIT
  end
end
