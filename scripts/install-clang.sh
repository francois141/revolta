#!/bin/sh
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
prefix="$root/target/llvm"
clang="$prefix/bin/clang"
version=21.1.8

supports_ptx() {
    ptx=$("$1" -x cuda --cuda-device-only --cuda-gpu-arch=sm_90 \
        -nocudainc -nocudalib -Xclang -target-feature -Xclang +ptx86 \
        -S /dev/null -o - 2>/dev/null) || return 1
    printf '%s\n' "$ptx" | grep -q '^\.version 8\.6$' &&
        printf '%s\n' "$ptx" | grep -q '^\.target sm_90$'
}

find_clang() {
    set -- clang-21 clang
    if command -v brew >/dev/null; then
        for formula in llvm@21 llvm; do
            location=$(brew --prefix "$formula" 2>/dev/null) || continue
            set -- "$@" "$location/bin/clang"
        done
    fi

    for candidate in "$@"; do
        path=$(command -v "$candidate") || continue
        supports_ptx "$path" || continue
        case "$path" in
            /*) printf '%s\n' "$path" ;;
            *) printf '%s\n' "$PWD/$path" ;;
        esac
        return
    done
    return 1
}

verify_archive() {
    if command -v sha256sum >/dev/null; then
        sha256sum -c -
    elif command -v shasum >/dev/null; then
        shasum -a 256 -c -
    else
        echo "Install sha256sum or shasum to verify the LLVM archive." >&2
        return 1
    fi
}

download_clang() {
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)
            platform=macOS-ARM64
            sha256=b95bdd32a33a81ee4d40363aaeb26728a26783fcef26a4d80f65457433ea4669 ;;
        Linux-x86_64)
            platform=Linux-X64
            sha256=b3b7f2801d15d50736acea3c73982994d025b01c2f035b91ae3b49d1b575732b ;;
        Linux-aarch64|Linux-arm64)
            platform=Linux-ARM64
            sha256=65ce0b329514e5643407db2d02a5bd34bf33d159055dafa82825c8385bd01993 ;;
        *)
            echo "No LLVM $version download for this platform. Set REVOLTA_CLANG to a Clang with PTX 8.6 support." >&2
            exit 1 ;;
    esac

    bundle="LLVM-$version-$platform"
    compiler="$prefix/$bundle/bin/clang"
    if supports_ptx "$compiler"; then
        return
    fi

    stage=$(mktemp -d "$prefix/.install.XXXXXX")
    trap 'rm -rf "$stage"' EXIT
    url="https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/$bundle.tar.xz"
    echo "Downloading $bundle from LLVM..." >&2
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$url" -o "$stage/llvm.tar.xz"
    if ! printf '%s  %s\n' "$sha256" "$stage/llvm.tar.xz" | verify_archive >&2; then
        echo "LLVM archive failed SHA-256 verification." >&2
        exit 1
    fi

    mkdir "$stage/$bundle"
    tar -xf "$stage/llvm.tar.xz" -C "$stage/$bundle" --strip-components=1
    if ! supports_ptx "$stage/$bundle/bin/clang"; then
        echo "Downloaded Clang cannot generate PTX 8.6 for sm_90." >&2
        exit 1
    fi
    mv "$stage/$bundle" "$prefix/"
}

if [ -n "${REVOLTA_CLANG:-}" ]; then
    if ! supports_ptx "$REVOLTA_CLANG"; then
        echo "REVOLTA_CLANG=$REVOLTA_CLANG cannot generate PTX 8.6 for sm_90." >&2
        exit 1
    fi
    printf '%s\n' "$REVOLTA_CLANG"
    exit 0
fi

if ! supports_ptx "$clang"; then
    mkdir -p "$prefix/bin"
    compiler=$(find_clang) || download_clang
    if [ -e "$clang" ] && [ ! -L "$clang" ]; then
        clang=$compiler
    else
        ln -sf "$compiler" "$clang"
    fi
fi

printf '%s\n' "$clang"
