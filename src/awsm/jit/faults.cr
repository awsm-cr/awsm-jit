require "c/signal"
require "sync/rw_lock"
require "./abi"

module Awsm::JIT
  # :nodoc:
  # Bounds checks that the processor does.
  #
  # Every memory with 32-bit addresses owns all that such an address can reach (see
  # `RESERVED_MEMORY`), and what does not belong to it yet is inaccessible. So
  # generated code uses addresses in the first memory without a look at its size,
  # and an access out of bounds makes the system send a signal. The handler here
  # recognizes where that comes from, and lets the code continue at `Stub::Fault`,
  # which raises the trap.
  #
  # Any other fault goes to the handler that was there before. The handler takes no
  # locks and allocates nothing.
  module Faults
    # Whether to do that. `-Dawsm_explicit_bounds_checks` turns it off, for programs
    # that need the signals `SEGV` and `BUS` for themselves.
    ENABLED = {{ (flag?(:darwin) || flag?(:linux)) && (flag?(:aarch64) || flag?(:x86_64)) && !flag?(:awsm_explicit_bounds_checks) }}

    # What the context of a signal has where, in words from the start of the
    # registers.
    {% if flag?(:aarch64) %}
      private PC      = 32
      private SCRATCH = 17
      private MEMORY  = 22
    {% elsif flag?(:darwin) %}
      private PC      = 16
      private SCRATCH = 11
      private MEMORY  = 12
    {% else %}
      private PC      = 16
      private SCRATCH =  3
      private MEMORY  =  4
    {% end %}

    # The garbage collector looks for references from the stack pointer of a stopped
    # thread on. While that is on the signal stack, it would miss all those on the
    # stack of the fiber. Linux stops threads with a signal, which waits until the
    # handler is done because it blocks them all. macOS stops them anywhere, so the
    # handler must stay on the stack of the fiber.
    private FLAGS = {{ flag?(:darwin) ? 0 : 1 }} * LibC::SA_ONSTACK | LibC::SA_SIGINFO

    # Address of `Stub::Fault`, or zero before `install`.
    @@stub = 0_u64
    @@lock = Sync::RWLock.new
    # What handled these signals before: `SEGV` first, then `BUS`.
    @@previous = Pointer(LibC::Sigaction).null

    # Starts to handle faults. Only the first call does something, and others return
    # after it is done.
    def self.install(stub : Void*) : Nil
      {% if flag?(:darwin) || flag?(:linux) %}
        return unless ENABLED
        @@lock.write { install_once(stub) if @@stub == 0 }
      {% end %}
    end

    private def self.install_once(stub : Void*) : Nil
      {% if flag?(:darwin) || flag?(:linux) %}
        @@stub = stub.address
        @@previous = LibC.malloc(sizeof(LibC::Sigaction) * 2).as(LibC::Sigaction*)
        action = LibC::Sigaction.new
        action.sa_flags = FLAGS
        action.sa_sigaction = LibC::SigactionHandlerT.new { |signal, info, context| Faults.handle(signal, info, context) }
        LibC.sigfillset(pointerof(action.@sa_mask))
        {LibC::SIGSEGV, LibC::SIGBUS}.each_with_index do |signal, i|
          LibC.sigaction(signal, nil, @@previous + i)
          raise RuntimeError.from_errno("sigaction") if LibC.sigaction(signal, pointerof(action), nil) != 0
        end
      {% end %}
    end

    protected def self.handle(signal : Int32, info : LibC::SiginfoT*, context : Void*) : Nil
      registers = registers(context)
      pc = registers[PC]
      if generated?(pc) && info.value.si_addr.address &- registers[MEMORY] < RESERVED_MEMORY
        registers[SCRATCH] = pc
        registers[PC] = @@stub
      else
        pass_on(signal, info, context)
      end
    end

    # Whether *pc* is in the code of a module, which begins with its owner.
    private def self.generated?(pc : UInt64) : Bool
      Asm::ExecutableRegion.include?(pc) && Pointer(UInt64).new(pc & ~(Asm::ExecutableRegion::SIZE - 1)).value != 0
    end

    private def self.registers(context : Void*) : UInt64*
      {% if flag?(:darwin) %}
        # After what describes the exception.
        ((context.as(UInt8*) + 48).as(UInt8**).value + 16).as(UInt64*)
      {% elsif flag?(:aarch64) %}
        (context.as(UInt8*) + 184).as(UInt64*)
      {% else %}
        (context.as(UInt8*) + 40).as(UInt64*)
      {% end %}
    end

    private def self.pass_on(signal : Int32, info : LibC::SiginfoT*, context : Void*) : Nil
      previous = @@previous + (signal == LibC::SIGSEGV ? 0 : 1)
      handler = previous.value.sa_sigaction.pointer
      if handler.address <= 1
        # The default: the instruction faults again, and ends the process.
        LibC.sigaction(signal, previous, nil)
      elsif previous.value.sa_flags & LibC::SA_SIGINFO != 0
        LibC::SigactionHandlerT.new(handler, Pointer(Void).null).call(signal, info, context)
      else
        Proc(Int32, Nil).new(handler, Pointer(Void).null).call(signal)
      end
    end
  end
end
