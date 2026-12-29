#!/usr/bin/env bash
# Only publish the website, illustrations, sample CSV, recordings and paper.
set -euo pipefail
out=${1:-_site}
mkdir "$out"
mkdir -p "$out/assets/terminal"
cp website/{index.html,app.js,style.css,mark.svg} "$out/"
cp examples/replay_updates.csv "$out/"
cp docs/assets/*.svg docs/assets/architecture.png "$out/assets/"
cp docs/assets/terminal/*.gif "$out/assets/terminal/"
