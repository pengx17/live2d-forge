#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
rev=$(sed -n 's/^pion_rev = "\([a-f0-9]*\)"/\1/p' toolchain.toml)
[[ "$rev" =~ ^[0-9a-f]{40}$ ]]
dest=${1:-"$HOME/.cache/pion-toolchain"}
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT

git init -q "$work/src"
git -C "$work/src" fetch --depth=1 https://github.com/AFK-surf/pion.git "$rev"
git -C "$work/src" -c core.autocrlf=false checkout -q --detach FETCH_HEAD

(cd "$work/src" && sh scripts/build-release.sh)
mkdir -p "$dest/bin" "$dest/lib"
cp "$work/src/out/pionc_release.exe" "$dest/bin/pionc.exe"
cp "$work/src/out/qbe.exe" "$dest/bin/"
cp "$work/src/out/libpionrt.a" "$work/src/out/libpionrt_simd.a" "$dest/lib/"
