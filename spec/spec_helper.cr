require "spec"
require "file_utils"

ENV["AWSM_LOG_SILENT"] = "1"
FileUtils.mkdir_p("spec/fixtures")

require "awsm-jit"
require "awsm-wast"
require "awsm-runtime"
