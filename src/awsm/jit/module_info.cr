module Awsm::JIT
  # The parts of a module that compilation needs: resolved type metadata,
  # index spaces for functions, tables, memories, globals, and tags, and
  # precomputed struct and instance memory layouts.
  #
  # ```
  # info = Awsm::JIT::ModuleInfo.new(ast_module, resolved_types)
  # sig = info.function_type(0_u32)
  # layout = info.layout
  # ```
  class ModuleInfo
    # Resolved recursive type definitions for the module.
    getter types : Types::ResolvedTypes
    # Type index of each function, imports first.
    getter functions : Array(UInt32)
    # Table types in the module's table index space, imports first.
    getter tables : Array(Types::TableType)
    # Memory types in the module's memory index space, imports first.
    getter memories : Array(Types::MemType)
    # Global types in the module's global index space, imports first.
    getter globals : Array(Types::GlobalType)
    # Tag types in the module's tag index space, imports first.
    getter tags : Array(Types::TagType)
    # Number of imported functions.
    getter import_count : Int32
    # Where an instance keeps what generated code uses.
    getter layout : InstanceLayout { InstanceLayout.new(self) }

    @struct_layouts : Array(StructLayout?)

    # The module itself.
    getter module : AST::Module

    # Creates compilation metadata for *module* with its resolved *types*.
    # *module* must be valid.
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

    # Returns the body of a defined (non-imported) function at *index*.
    def body(index : UInt32) : AST::Function
      @module.functions[index - @import_count]
    end

    # Returns the function signature of the type at *index*.
    def func_type(index : UInt32) : Types::FuncType
      @types.section.func_type(index)
    end

    # Returns the signature of the function at *index* in the function index space.
    def function_type(index : UInt32) : Types::FuncType
      func_type(@functions[index])
    end

    # Returns the parameter types carried by exceptions with tag *index*.
    def tag_params(index : UInt32) : Types::ResultType
      func_type(@tags[index].type_idx).params
    end

    # Returns the field layout of struct type *index*, raising
    # `Error::ValidationError` if it is not a struct type.
    def struct_layout(index : UInt32) : StructLayout
      @struct_layouts[index] || raise Error::ValidationError.new("Type #{index} is not a struct type")
    end

    # Returns the in-memory `Storage` representation for elements of array type *index*.
    def element_storage(index : UInt32) : Storage
      Storage.of(@types.section.array_type(index).element.storage_type)
    end
  end
end
