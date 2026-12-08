#!/usr/bin/env sh
# Build report.pdf from the Markdown: pandoc -> standalone HTML (images embedded) -> headless Chromium print.
# Needs pandoc and a Chromium-based browser; set BROWSER to its path if it is not msedge/chrome on PATH.
set -eu
cd "$(dirname "$0")"
SRC="${1:-report}"   # sh build_pdf.sh [report|khoa_luan]
pandoc "$SRC.md" -f markdown -t html5 --standalone --embed-resources --css style.css \
  --metadata lang=vi -o "$SRC.html"
B="${BROWSER:-}"
if [ -z "$B" ]; then
  for c in msedge chrome google-chrome chromium "/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe" "/c/Program Files/Google/Chrome/Application/chrome.exe"; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then B="$c"; break; fi
  done
fi
[ -n "$B" ] || { echo "no Chromium browser found; set BROWSER" >&2; exit 1; }
HTML_URL="file:///$(cd "$(dirname "$SRC.html")" && pwd -W 2>/dev/null || pwd)/$SRC.html"
OUT="$(pwd -W 2>/dev/null || pwd)/$SRC.pdf"
"$B" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$OUT" "$HTML_URL"
echo "wrote $SRC.pdf"
