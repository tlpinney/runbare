# runbare Qwen3-4B Apple Silicon Engine (`bare-shim-hvf`)

100% open-source bare-metal Apple Silicon (`Hypervisor.framework` + Metal + Apple AMX + ARM64 EL1 assembly) inference engine for **Qwen3-4B-Instruct-2507** (`Q4M3`/`Q8M3`, Q8 KV cache, EAGLE-3 speculative decoding, **87 ms** cold boot).

## Files

- `qwen3_turbo_vm.swift` — Apple `Hypervisor.framework` VMM host, Metal GPU kernels, EAGLE-3 speculative decoder, and loopback HTTP/SSE server.
- `amx_prefill.c` / `amx_prefill.h` — Zero-copy Apple AMX prefill GEMM kernels.
- `qwen3.s` — Bare-metal OS-less ARM64 EL1 assembly kernel (`qwen3.bin`).
- `entitlements.plist` — `com.apple.security.hypervisor` entitlement required by `Hypervisor.framework`.
- `macho2bin.py` — Extracts the flat raw binary (`qwen3.bin`) from the preloaded Mach-O object.

## Build & Install (macOS Apple Silicon)

Requires Xcode Command Line Tools (`swiftc`, `clang`, `codesign`) and Python 3:

```bash
cd engines/qwen3_hvf
make
make install
```

`make` builds `build/bare-shim-hvf` and `build/qwen3.bin`. `make install` installs the ad-hoc signed `bare-shim-hvf` into `~/.local/libexec/runbare/bare-shim-hvf` where `bared` automatically discovers it.
