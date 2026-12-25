#!/usr/bin/env bash
# MediFed: start the local demo (API + web app) on macOS or Linux. Run scripts/team-setup.sh once first.
#
#   bash scripts/team-start.sh
#
# The API runs on http://localhost:8000 and the web app on http://localhost:5173. Press Ctrl+C to stop both.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -x .venv/bin/python ] || { echo "No .venv here. Run: bash scripts/team-setup.sh" >&2; exit 1; }
[ -e backend/.env ] && [ -e frontend/.env ] || { echo "backend/.env or frontend/.env is missing. Run: bash scripts/team-setup.sh" >&2; exit 1; }
[ -d frontend/node_modules ] || { echo "The web app's packages are missing. Run: bash scripts/team-setup.sh" >&2; exit 1; }

for port in 8000 5173; do
  if (command -v lsof >/dev/null && lsof -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1); then
    echo "Port $port is already in use (another MediFed still running?). Stop it first, or see docs/TEAM_SETUP.md, 'Common problems'." >&2
    exit 1
  fi
done
# On a computer where Tailscale Funnel publishes port 8000 to the internet, the demo (with its well-known password)
# would be public, so refuse to start while Funnel points at that port.
if command -v tailscale >/dev/null 2>&1 && tailscale funnel status 2>/dev/null | grep -Eq '(127\.0\.0\.1|localhost):8000([^0-9]|$)'; then
  echo "Tailscale Funnel publishes port 8000 of this computer to the internet, so the demo would be public. Turn Funnel off first: tailscale funnel --https=443 off" >&2
  exit 1
fi

.venv/bin/python run.py &
api=$!
(cd frontend && npm run dev) &
web=$!
trap 'kill $api $web 2>/dev/null; wait 2>/dev/null; echo; echo "Stopped."' INT TERM EXIT

echo "Waiting for the API (the first start generates the simulated data and takes a minute or two)..."
for _ in $(seq 1 180); do
  if curl -fs http://localhost:8000/api/health >/dev/null 2>&1; then break; fi
  kill -0 $api 2>/dev/null || { echo "The API stopped while starting; read the lines above." >&2; exit 1; }
  sleep 1
done
curl -fs http://localhost:8000/api/health >/dev/null 2>&1 || { echo "The API did not start within 3 minutes; read the lines above." >&2; exit 1; }
echo
echo "MediFed is running: open http://localhost:5173 and sign in as admin@fl-healthcare.demo"
echo "with the password shown on the sign-in page (demo-password, unless DEMO_PASSWORD was changed)."
echo "Press Ctrl+C to stop."
wait
