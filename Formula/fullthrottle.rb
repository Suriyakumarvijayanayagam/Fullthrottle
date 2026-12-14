# Homebrew formula. Put it in a tap repo named homebrew-fullthrottle (Formula/fullthrottle.rb), then:
#   brew install Suriyakumarvijayanayagam/fullthrottle/fullthrottle
# After tagging a release, fill in sha256 with:
#   curl -L <url> | shasum -a 256
class Fullthrottle < Formula
  desc "Get full capacity from small local LLMs: doctor, smart-thinking proxy, safe server setup"
  homepage "https://github.com/Suriyakumarvijayanayagam/Fullthrottle"
  url "https://github.com/Suriyakumarvijayanayagam/Fullthrottle/archive/refs/tags/v0.8.1.tar.gz"
  sha256 "REPLACE_WITH_SHA256_OF_THE_TAG_TARBALL"
  license "MIT"
  head "https://github.com/Suriyakumarvijayanayagam/Fullthrottle.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "rust")
  end

  def caveats
    <<~EOS
      FullThrottle talks to a local model server. For MLX, install mlx-lm in a Python venv
      (pip install mlx-lm), then run:
        fullthrottle doctor
        fullthrottle serve --model mlx-community/Qwen3.5-4B-4bit --run
      Ollama works as is: fullthrottle proxy --upstream http://127.0.0.1:11434/v1
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/fullthrottle --version")
  end
end
