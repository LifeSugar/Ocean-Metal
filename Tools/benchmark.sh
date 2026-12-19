#!/bin/bash
# Run after Tools/probe.sh. Avoid simultaneous GPU work for comparable times.
set -euo pipefail
cd "$(dirname "$0")/.."
p="${OCEAN_BUILD:-$PWD/.build}/probe"
w="${WIDTH:-3024}"
h="${HEIGHT:-1964}"
scale=$(awk -v w="$w" -v h="$h" 'BEGIN {s=sqrt(2180000/(w*h)); print s<0.49 ? 0.49 : (s>0.82 ? 0.82 : s)}')
run() {
    printf '\nCAM %s   %sx%s   %s\n' "$i" "$w" "$h" "$*"
    "$p" -w "$w" -h "$h" -i "$i" -t 4.53 --no-save --warm 15 --report 300 "$@"
}
for i in ${CAMERAS:-0 2 6 7}; do
    run -p 78 --fps 60 -n 301
    run -p 104 --fps 60 --aa 4 -n 301
    run -p 58 --fps 120 -s "$scale" -n 601
done
