require "sync/mutex"
require "sync/condition_variable"

module Awsm::JIT
  # :nodoc:
  #
  # Optimizes functions on a thread of its own while programs go on with baseline
  # code. The process has one, which starts with the first candidate.
  module Optimizer
    # Whether there can be another thread.
    AVAILABLE = {{ !flag?(:without_mt) && !flag?(:preview_mt) || flag?(:execution_context) }}

    # A function that should be optimized, and the reference to it that wants to know.
    # That reference keeps the instance alive.
    private record Candidate, code : ModuleCode, index : Int32, function : Abi::Function*

    # Candidates by priority, the oldest of each first.
    @@queues : Array(Deque(Candidate)) = Array.new(32) { Deque(Candidate).new }
    @@mutex = Sync::Mutex.new
    @@waiting : Sync::ConditionVariable = Sync::ConditionVariable.new(@@mutex)
    @@started = false

    # Adds a candidate. A function can be added again with a higher *priority*, which
    # is below 32.
    def self.add(code : ModuleCode, index : Int32, function : Abi::Function*, priority : Int32) : Nil
      @@mutex.synchronize do
        @@queues[priority].push(Candidate.new(code, index, function))
        start unless @@started
      end
      @@waiting.signal
    end

    # Starts the isolated background optimizer thread if multithreading is available.
    private def self.start : Nil
      {% if AVAILABLE %}
        Fiber::ExecutionContext::Isolated.new("awsm-optimizer") { loop { work(take) } }
        @@started = true
      {% end %}
    end

    # Waits for the most important candidate.
    private def self.take : Candidate
      @@mutex.synchronize do
        loop do
          @@queues.reverse_each { |queue| queue.shift?.try { |candidate| return candidate } }
          @@waiting.wait
        end
      end
    end

    # This is also reached for functions that were optimized since they were added.
    private def self.work(candidate : Candidate) : Nil
      code = candidate.code.optimize(candidate.index)
      FunctionReference.set_code(candidate.function, code)
      # A loop that is running goes on with the new code at its next iteration. The
      # thread that counts may overwrite this, and then finds out a little later.
      FunctionReference.set_countdown(candidate.function, 0)
    rescue
      # The baseline code keeps working.
      candidate.code.give_up(candidate.index)
    end
  end
end
