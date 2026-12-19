#!/bin/bash
# Stand-alone offline tools. Keep all generated assets out of the source.
set -euo pipefail
cd "$(dirname "$0")/.."
b="${OCEAN_BUILD:-$PWD/.build}"
r="$b/Resources"
mkdir -p "$b" "$r"
for file in Assets/*.coast Assets/*.jpg; do
  target="$r/$(basename "$file")"
  if [[ "$file" -nt "$target" ]]; then cp -p "$file" "$target"; fi
done
case "${1:-probe}" in
  probe|film|score|pace) Tools/Resources.sh "$r" "$b";;
esac
flags=(-std=c++20 -O3 -arch arm64 -mmacosx-version-min=26.0 -fobjc-arc
       -framework AppKit -framework Metal -framework MetalFX -framework MetalKit
       -framework QuartzCore -framework ImageIO -framework CoreML)
engine=(Source/Engine.mm Source/Camera.mm Source/Forecaster.mm)
case "${1:-probe}" in
  compare) xcrun -sdk macosx clang++ "${flags[@]}" -framework AVFoundation -framework CoreMedia \
      -framework CoreVideo -framework Vision Tools/Compare.mm -o "$b/compare";;
  inspect) xcrun -sdk macosx clang++ "${flags[@]}" -framework AVFoundation -framework CoreMedia \
      -framework CoreVideo -framework AudioToolbox Tools/Inspect.mm -o "$b/inspect";;
  pace) xcrun -sdk macosx clang++ "${flags[@]}" -DOCEAN_VERIFY Tools/Pace.mm "${engine[@]}" -o "$b/pace";;
  probe) xcrun -sdk macosx clang++ "${flags[@]}" -DOCEAN_VERIFY Tools/Probe.mm "${engine[@]}" -o "$b/probe";;
  film)  xcrun -sdk macosx clang++ "${flags[@]}" -framework AVFoundation -framework CoreMedia \
      -framework CoreVideo -framework AudioToolbox -framework CoreText Tools/Film.mm "${engine[@]}" -o "$b/film";;
  score) xcrun -sdk macosx clang++ "${flags[@]}" Tools/Score.mm Source/Forecaster.mm -o "$b/score";;
  *) echo "Usage: Tools/probe.sh [probe|film|score|inspect|compare|pace]" >&2; exit 1 ;;
esac
