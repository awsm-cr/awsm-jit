require "spec"

# Compiles and runs the example in the README, as a reader would.
describe "README.md" do
  it "has an example that works" do
    root = File.expand_path("..", __DIR__)
    snippet = File.read(File.join(root, "README.md")).match!(/^```crystal\n(.*?)^```/m)[1]
    path = File.tempname("readme", ".cr")
    File.write(path, snippet)
    output, error = IO::Memory.new, IO::Memory.new
    paths = {File.join(root, "lib"), File.join(root, "src"), ENV["CRYSTAL_PATH"]? || `crystal env CRYSTAL_PATH`.strip}
    begin
      Process.run("crystal", ["run", "--no-color", path], env: {"CRYSTAL_PATH" => paths.join(':')}, output: output, error: error)
      error.to_s.should be_empty
      output.to_s.should match(/\A([0-9a-f]{8})+\n\z/)
    ensure
      File.delete(path)
    end
  end
end
