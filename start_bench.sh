#!/usr/bin/env bash
# One-click start of the virtual lab bench (Linux / macOS). First run installs everything.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First start: creating a private Python environment (a few minutes)..."
  python3 -m venv .venv || { echo "Python 3.9 or newer is required (python3 -m venv failed)."; exit 1; }
fi
. .venv/bin/activate
python -m pip install -q --disable-pip-version-check -r requirements.txt \
  || { echo "Package install failed: check your internet connection."; exit 1; }
python check_setup.py || echo "(the self-check found problems; the bench may still start)"
exec python -m streamlit run bench.py "$@"
