# Sourced, not run: puts the pinned wasm-pack on $PATH when none is installed.
# Needs $TOOLS (the download cache).
WASM_PACK_VERSION=0.14.0

if ! command -v wasm-pack >/dev/null 2>&1; then
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) wasm_pack_target="x86_64-unknown-linux-musl" ;;
    Linux-aarch64) wasm_pack_target="aarch64-unknown-linux-musl" ;;
    Darwin-arm64) wasm_pack_target="aarch64-apple-darwin" ;;
    Darwin-x86_64) wasm_pack_target="x86_64-apple-darwin" ;;
    *) echo "no wasm-pack release for $(uname -s)-$(uname -m); cargo install wasm-pack" >&2; exit 1 ;;
  esac
  wasm_pack_name="wasm-pack-v$WASM_PACK_VERSION-$wasm_pack_target"
  if [[ ! -x "$TOOLS/$wasm_pack_name/wasm-pack" ]]; then
    echo "==> Downloading $wasm_pack_name"
    mkdir -p "$TOOLS"
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 "https://github.com/wasm-bindgen/wasm-pack/releases/download/v$WASM_PACK_VERSION/$wasm_pack_name.tar.gz" \
      | tar -xz -C "$TOOLS"
  fi
  export PATH="$TOOLS/$wasm_pack_name:$PATH"
fi
