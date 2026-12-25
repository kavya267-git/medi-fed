#!/usr/bin/env bash
# MediFed: one-command setup of a local demo on macOS or Linux.
#
#   bash scripts/team-setup.sh
#
# Checks Git, Python 3.12+ and Node.js 20.19+/22.12+, creates .venv, installs the pinned Python packages
# (CPU-only PyTorch on Linux) and the web app's packages, and copies backend/.env.example and
# frontend/.env.example to .env files ONLY if those files do not exist yet. It never overwrites an existing .env
# and needs no secrets: the local demo uses the built-in demo accounts. Run it again after `git pull`.
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\033[36m==> %s\033[0m\n' "$1"; }
fail() { printf '\n\033[31mSETUP STOPPED: %s\033[0m\n' "$1" >&2; exit 1; }

say "Checking Git, Python and Node.js"
command -v git >/dev/null || fail "Git is not installed. macOS: xcode-select --install (or brew install git). Ubuntu/Debian: sudo apt install git."

PYTHON=""
for candidate in python3.13 python3.12 python3 python; do
  if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
    PYTHON="$candidate"; break
  fi
done
[ -n "$PYTHON" ] || fail "Python 3.12 or newer was not found (3.13 is recommended). macOS: brew install python@3.13 (or the installer from https://www.python.org/downloads/). Ubuntu: sudo apt install python3.13 python3.13-venv (or use pyenv)."
echo "    $("$PYTHON" --version)"

command -v node >/dev/null || fail "Node.js is not installed. macOS: brew install node@22. Linux: https://nodejs.org (or nvm install 22)."
node -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit(a>=23||(a===22&&b>=12)||(a===20&&b>=19)?0:1)' \
  || fail "Node.js $(node --version) is too old: the web app needs 20.19+ or 22.12+."
echo "    Node.js $(node --version), npm $(npm --version)"

if [ ! -x .venv/bin/python ]; then
  say "Creating the Python environment (.venv)"
  "$PYTHON" -m venv .venv || fail "Could not create .venv. On Ubuntu/Debian install the venv module: sudo apt install python3.13-venv"
fi
.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
  || fail ".venv uses a Python older than 3.12. Delete the .venv folder and run this again."

say "Installing the Python packages (the first time downloads PyTorch)"
.venv/bin/python -m pip install --quiet --upgrade pip
if [ "$(uname -s)" = "Linux" ]; then
  # CPU-only PyTorch: a much smaller download than the default CUDA build.
  .venv/bin/python -m pip install --quiet -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu \
    || fail "pip could not install backend/requirements.txt. Read the lines above, then run this script again."
else
  .venv/bin/python -m pip install --quiet -r backend/requirements.txt \
    || fail "pip could not install backend/requirements.txt. Read the lines above, then run this script again."
fi
# Prophet and statsmodels: without them the situation report's forecast is not available.
.venv/bin/python -m pip install --quiet -r backend/requirements-optional.txt \
  || fail "pip could not install backend/requirements-optional.txt (the forecasting packages). Read the lines above, then run this script again."

say "Installing the web app's packages"
(cd frontend && npm install --legacy-peer-deps --no-audit --no-fund) || fail "npm install failed. Read the lines above, then run this script again."

for pair in "backend/.env.example:backend/.env" "frontend/.env.example:frontend/.env"; do
  src="${pair%%:*}"; dst="${pair##*:}"
  if [ -e "$dst" ]; then echo "    $dst already exists: left as it is."
  else cp "$src" "$dst"; echo "    Created $dst from $src."; fi
done

say "Done. Start the demo with:  bash scripts/team-start.sh"
