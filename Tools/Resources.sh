#!/bin/bash
# The app, Xcode and offline tests use one shader library and one model.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$1"
cache="$2"
mkdir -p "$out" "$cache"
xcrun -sdk macosx metal -std=metal4.0 -O3 -frecord-sources -c Shaders/Ocean.metal -o "$cache/Ocean.air"
xcrun -sdk macosx metallib "$cache/Ocean.air" -o "$out/Ocean.metallib"
xcrun coremlcompiler compile Tools/Crest.mlpackage "$out" >/dev/null
