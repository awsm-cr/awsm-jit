module Awsm::JIT
  # The parts of a module that compilation needs.
  class ModuleInfo
    getter types : Types::ResolvedTypes
    # Type index of each function, imports first.
    getter functions : Array(UInt32)
    getter tables : Array(Types::TableType)
    getter memories : Array(Types::MemType)
    getter globals : Array(Types::GlobalType)
    getter tags : Array(Types::TagType)
    # Number of imported functions.
    getter import_count : Int32
    # Where an instance keeps what generated code uses.
    getter layout : InstanceLayout { InstanceLayout.new(self) }

    @struct_layouts : Array(StructLayout?)

    # The module itself.
    getter module : AST::Module

    # *mod* must be valid.
    def initialize(@module : AST::Module, @types : Types::ResolvedTypes)
      spaces = AST::IndexSpaces.new(@module)
      @functions = spaces.functions
      @tables = spaces.tables
      @memories = spaces.memories
      @globals = spaces.globals
      @tags = spaces.tags
      @import_count = @module.import_func_count.to_i32
      @struct_layouts = @types.section.map { |type| type.struct_type?.try { |struct_type| StructLayout.new(struct_type) } }
    end

    # Body of a function that is not imported.
    def body(index : UInt32) : AST::Function
      @module.functions[index - @import_count]
    end

    # Signature of the type at *index*.
    def func_type(index : UInt32) : Types::FuncType
      @types.section.func_type(index)
    end

    # Signature of a function.
    def function_type(index : UInt32) : Types::FuncType
      func_type(@functions[index])
    end

    # Values carried by exceptions with a tag.
    def tag_params(index : UInt32) : Types::ResultType
      func_type(@tags[index].type_idx).params
    end

    # Where the fields of struct type *index* are.
    def struct_layout(index : UInt32) : StructLayout
      @struct_layouts[index] || raise Error::ValidationError.new("Type #{index} is not a struct type")
    end

    def element_storage(index : UInt32) : Storage
      Storage.of(@types.section.array_type(index).element.storage_type)
    end
  end
end
