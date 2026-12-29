#!/usr/bin/env bash
# Only publish the website, illustrations, recordings and paper.
set -euo pipefail
out=${1:-_site}
mkdir "$out"
mkdir -p "$out/assets/terminal"
cp website/{index.html,app.js,style.css,mark.svg} "$out/"
cp docs/assets/*.svg docs/assets/architecture.png "$out/assets/"
cp docs/assets/terminal/*.gif "$out/assets/terminal/"
cp arxiv_repro/paper/main.pdf "$out/report.pdf"
