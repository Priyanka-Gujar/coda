#!/usr/bin/env bash
# Zip the audio the WLK streaming suite needs, for another machine.
#
# Git tracks the reference transcripts but not the recordings, so these go
# separately. The zip keeps the paths under benchmarks/lang_support/, so it is
# unpacked there:
#
#     unzip wlk_bench_audio.zip -d benchmarks/lang_support
#
# Run from anywhere: benchmarks/lang_support/pack_wlk_data.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

ZIP=wlk_bench_audio.zip
# The recordings each language in wlk_suite_runs.txt reads; Bengali uses only
# recording set 1
AUDIO=(data/pt_br/audio data/bn/audio/set1 data/ts/audio data/zu/audio
       data/st/audio)

for dir in "${AUDIO[@]}"; do
    [ -d "$dir" ] || { echo "Missing $dir" >&2; exit 1; }
done
if [ -e "$ZIP" ]; then
    echo "$ZIP already exists; move it away first." >&2
    exit 1
fi
# -X leaves out macOS extended attributes, and Finder's .DS_Store files
zip -r -X -q "$ZIP" "${AUDIO[@]}" -x '*.DS_Store'
echo "Wrote $(pwd)/$ZIP ($(du -h "$ZIP" | cut -f1)):"
unzip -l "$ZIP" | tail -1
