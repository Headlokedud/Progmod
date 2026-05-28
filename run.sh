#!/usr/bin/env bash
# Install dependencies, build bundled market data, and launch the dashboard.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m pip install -r requirements.txt
python3 -c "from tradetester.data import build_bundled; print('markets:', build_bundled())"
exec python3 -m streamlit run tradetester/app.py
