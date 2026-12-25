require "spec"

# `crystal spec -Dmt` spreads the fibers of the specs over several threads.
{% if flag?(:mt) %}
  Fiber::ExecutionContext.default.resize(4)
{% end %}

require "awsm-wat"
require "awsm-validator"
require "../src/awsm-jit"

def module_info(source : String) : Awsm::JIT::ModuleInfo
  mod = Awsm::Text::Parser.parse(source)
  Awsm::JIT::ModuleInfo.new(mod, Awsm::Validation::Validator.validate(mod, shared_everything: true))
end

def generate(architecture, info, index = 0, metered = false, optimize = true) : Awsm::JIT::CompiledFunction
  Awsm::JIT::CodeGen.generate(architecture, info, Awsm::JIT::Lowering.lower(info, index.to_u32, metered), optimize)
end

# Whether *needle*, in 32-bit words, is part of *code*.
def includes?(code : Bytes, needle : Bytes) : Bool
  (0..code.size - needle.size).any? { |at| code[at, needle.size] == needle }
end
