#!/bin/bash
# Native Apple silicon build. The shoreline and the trained weights ship with the source.
set -euo pipefail
cd "$(dirname "$0")"
d="${OCEAN_BUILD:-$PWD/.build}"
app="${1:-$d/Ocean.app}"
dest="$app/Contents"
mkdir -p "$d" "$dest/MacOS" "$dest/Resources"
rsrc="$dest/Resources"
cp Info.plist "$dest/Info.plist"
cp Assets/*.jpg Assets/*.coast "$rsrc"
if [[ -e Assets/Ocean.icns ]]; then cp Assets/Ocean.icns "$rsrc"; fi
Tools/Resources.sh "$rsrc" "$d"
xcrun -sdk macosx clang++ -std=c++20 -O3 -arch arm64 -fobjc-arc -mmacosx-version-min=26.0 \
  -framework Metal -framework MetalKit -framework MetalFX -framework AppKit \
  -framework QuartzCore -framework ImageIO -framework CoreML -framework AVFoundation \
  -framework UniformTypeIdentifiers -framework AudioToolbox Source/*.mm -o "$dest/MacOS/Ocean"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --strict "$app"
printf '\n%s\n' "$app"
