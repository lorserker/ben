# Cardbot v4 Native C++ Inference Library (`libcardbot`)

Self-contained C++20 inference runtime for Cardbot v4 (`models/cardbot/cardbot_v4_*.bin`), loaded
by `src/cardbot/native.py` via `ctypes` (Python-version independent, zero external dependencies).

License: Apache-2.0 (compatible with BEN's GPL-3.0). The generic framework headers under
`cardbot/` originate from [frigoow/cardbot-framework](https://github.com/frigoow/cardbot-framework).

## Requirements

- CMake >= 3.16
- A C++20 compiler (GCC >= 11, Clang >= 14, Apple Clang / Xcode 14+, or MSVC 2022)
- No third-party libraries (only standard C++20 + system threads)

## Build Steps

Prebuilt libraries are placed under `bin/cardbot/<platform>-<arch>/`:

| Platform | Target path |
|---|---|
| Linux x86-64 | `bin/cardbot/linux-x64/libcardbot.so` |
| Linux ARM64 | `bin/cardbot/linux-arm64/libcardbot.so` |
| macOS Apple Silicon | `bin/cardbot/macos-arm64/libcardbot.dylib` |
| macOS Intel | `bin/cardbot/macos-x64/libcardbot.dylib` |
| Windows x64 | `bin/cardbot/windows-x64/cardbot.dll` |

### Linux (x86-64 / ARM64)

Links `libstdc++` and `libgcc` statically by default (`-DCARDBOT_STATIC_RUNTIME=ON`) so the
resulting `.so` only depends on `libc` / `libm` and runs on Ubuntu 22.04+, Debian 12+, etc.:

```bash
cmake -S src/cardbot/cpp -B build_cardbot -DCMAKE_BUILD_TYPE=Release
cmake --build build_cardbot -j
# Copy build_cardbot/libcardbot.so -> bin/cardbot/linux-x64/ (or linux-arm64/)
```

To build for a non-AVX2 x86-64 CPU (scalar fallback):

```bash
cmake -S src/cardbot/cpp -B build_cardbot -DCMAKE_BUILD_TYPE=Release -DCARDBOT_PORTABLE_X64=OFF
cmake --build build_cardbot -j
```

### macOS (Apple Silicon and Intel)

```bash
# Apple Silicon (arm64)
cmake -S src/cardbot/cpp -B build_cardbot_arm64 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0
cmake --build build_cardbot_arm64 -j
# Copy build_cardbot_arm64/libcardbot.dylib -> bin/cardbot/macos-arm64/

# Intel Mac (x86_64 — can be cross-compiled on Apple Silicon)
cmake -S src/cardbot/cpp -B build_cardbot_x64 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0
cmake --build build_cardbot_x64 -j
# Copy build_cardbot_x64/libcardbot.dylib -> bin/cardbot/macos-x64/
```

### Windows (x64, MSVC)

Links the MSVC CRT statically (`/MT`):

```powershell
cmake -S src/cardbot/cpp -B build_cardbot -A x64
cmake --build build_cardbot --config Release -j
# Copy build_cardbot/Release/cardbot.dll -> bin/cardbot/windows-x64/
```

## Smoke Test

```bash
python3 -c '
import ctypes
lib = ctypes.CDLL("bin/cardbot/linux-x64/libcardbot.so")
lib.cb_abi_version.restype = ctypes.c_int32
assert lib.cb_abi_version() == 1
print("ABI OK:", lib.cb_abi_version())
'
```
