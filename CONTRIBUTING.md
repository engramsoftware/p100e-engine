# Contributing to p100e

Contributions, bug reports, and pull requests are welcome.

## Development Setup

1. Run `python p100e.py check` to verify CUDA Toolkit 12.9, CMake 3.24+, Ninja, and your C++ compiler.
2. Build with `python p100e.py setup` (add `--vision` to build the image encoder).
3. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/FLAGS.md](docs/FLAGS.md) for engine internals and CLI options.

## Guidelines

- Keep changes focused and verify that `p100e-server` and relevant unit tests build cleanly on your target GPU architecture (`sm_60`, `sm_75`, or `sm_86`).
- Do not commit model weights (`.gguf`), API keys (`keys.txt`), build directories, or local machine paths.
- For bug reports, include your GPU model(s), OS, CUDA version, model quantization, and the output of `python p100e.py start ... --dry-run`.
