#!/usr/bin/env bash
#! Builds the diffrenderer command line tool for Linux in the glibc 2.28 container of build_portable_linux.sh and for Windows with llvm-mingw.
set -euo pipefail

out=$(realpath -m "${1:?usage: build_diffrenderer_release.sh <output folder>}")
repo=$(cd "$(dirname "$0")/.." && pwd)
linux="$repo/build-linux-portable-diffrenderer"
windows="$repo/build-windows-diffrenderer"
image=noorray-portable-linux
engine=$(command -v podman || command -v docker)
sdk=$(readlink -f "${VULKAN_SDK:?VULKAN_SDK must point to the Vulkan SDK with slangc}")
options=(-DNOORRAY_BUILD_RECONSTRUCTION=ON -DNOORRAY_BUILD_APP=OFF -DNOORRAY_BUILD_PYTHON=OFF -DNOORRAY_OPENDLSS_RR=OFF)

if [[ -n $(git -C "$repo" status --porcelain --untracked-files=no) ]]; then
    echo "VERSION names the commit of the build, so commit the changes first" >&2
    exit 1
fi

"$engine" build --quiet -t "$image" -f "$repo/tools/portable_linux.Containerfile" "$repo/tools" > /dev/null
mkdir -p "$linux"
#! The slangc of the Vulkan SDK needs a newer glibc than the container has, so it runs on the libraries of the host through the loader of the host.
cat > "$linux/slangc" <<SCRIPT
#!/bin/sh
exec /host/lib64/ld-linux-x86-64.so.2 --library-path "$sdk/lib:/host/lib64" "$sdk/bin/slangc" "\$@"
SCRIPT
chmod +x "$linux/slangc"
"$engine" run --rm --security-opt label=disable --userns=keep-id \
    -v "$repo:$repo" -v "$sdk:$sdk:ro" -v /usr/lib64:/host/lib64:ro -e "VULKAN_SDK=$sdk" -w "$repo" "$image" \
    bash -c "cmake --preset linux-portable-release -B $linux ${options[*]} -DNOORRHI_SLANGC=$linux/slangc > /dev/null && cmake --build $linux --target DiffRenderer.Cli"
cmake --preset windows-release -B "$windows" "${options[@]}" > /dev/null
cmake --build "$windows" --target DiffRenderer.Cli

linux_binary="$linux/src/DiffRenderer.Cli/diffrenderer"
windows_binary="$windows/src/DiffRenderer.Cli/diffrenderer.exe"
#! Every Linux has glibc and zlib and every Windows from 10 on has the Universal CRT; the tool loads the Vulkan loader at run time.
foreign=$({ llvm-objdump -p "$linux_binary" | awk '$1 == "NEEDED" {print $2}'; llvm-objdump -p "$windows_binary" | sed -n 's/.*DLL Name: //p'; } |
    grep -v -i -x -E '(libc|libm|libdl|libpthread|librt|libz)\.so\.[0-9]+|ld-linux-x86-64\.so\.2|kernel32\.dll|api-ms-win-crt-[a-z]+-l1-1-0\.dll' || true)
if [[ -n $foreign ]]; then
    echo "the tool needs libraries that the release does not carry:" $foreign >&2
    exit 1
fi
rm -rf "$out/linux" "$out/windows"
mkdir -p "$out/linux" "$out/windows"
llvm-strip --strip-all -o "$out/linux/diffrenderer" "$linux_binary"
llvm-strip --strip-all -o "$out/windows/diffrenderer.exe" "$windows_binary"
git -C "$repo" rev-parse HEAD > "$out/VERSION"
