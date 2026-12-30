class Blindghost < Formula
  desc "Local secret & PII proxy for Claude Code, Codex CLI, and Antigravity CLI"
  homepage "https://blindghost.vectorcrux.com"
  version "0.1.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/OWNER/blindghost/releases/download/v#{version}/blindghost-aarch64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_SHA256_ARM64_MACOS"
    else
      url "https://github.com/OWNER/blindghost/releases/download/v#{version}/blindghost-x86_64-apple-darwin.tar.gz"
      sha256 "REPLACE_WITH_SHA256_X86_64_MACOS"
    end
  end

  on_linux do
    url "https://github.com/OWNER/blindghost/releases/download/v#{version}/blindghost-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "REPLACE_WITH_SHA256_X86_64_LINUX"
  end

  def install
    bin.install "blindghost"
  end

  test do
    assert_match "blindghost", shell_output("#{bin}/blindghost --version")
  end
end
