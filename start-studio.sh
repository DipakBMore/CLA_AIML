#!/usr/bin/env sh
# Opens the ML Learning Studio through a small local web server (needs Python 3).
cd "$(dirname "$0")"
echo "Open http://localhost:8000/index.html in your browser. Press Ctrl+C to stop."
python3 -m http.server 8000
