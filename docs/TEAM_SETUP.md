# Team setup: run MediFed on your own laptop

This gets the whole system running on your laptop as a **local demo**: the API, the dashboard and four
simulated hospitals, all on your machine. It needs none of anyone else's passwords or keys. All data is
simulated; never put real patient data into MediFed.

Windows comes first; macOS and Linux are in section 2.

## 1. Windows

### 1.1 Install the tools (once)

| Tool | Version | How |
| --- | --- | --- |
| Git | any recent | https://git-scm.com/download/win, or `winget install Git.Git` |
| Python | **3.13** (3.12 also works; 3.11 and older do not) | https://www.python.org/downloads/ and tick **"Add python.exe to PATH"**, or `winget install Python.Python.3.13` |
| Node.js | **22 LTS** (22.12 or newer; 20.19+ also works) | https://nodejs.org, or `winget install OpenJS.NodeJS.LTS` |

Close and reopen PowerShell after installing, then check:

```powershell
git --version
py -3.13 --version      # or: python --version
node --version          # v22.12.0 or newer
```

### 1.2 Get the code

```powershell
cd $HOME\Documents
git clone https://github.com/kavya267-git/medi-fed.git
cd medi-fed
git switch hospital-onboarding
```

### 1.3 Set up (one command)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\team-setup.ps1
```

It checks the versions above, creates `.venv`, installs the Python packages (pinned to the versions the
results were produced with; the first run downloads PyTorch, about 200 MB), the forecasting packages (Prophet
and statsmodels, which the situation report's forecast needs) and the web app's packages, and
creates `backend\.env` and `frontend\.env` from their `.env.example` files. **It never overwrites an existing
`.env`.** It stops with a plain message if something is missing.

### 1.4 Start

```powershell
powershell -ExecutionPolicy Bypass -File scripts\team-start.ps1
```

Two windows open ("MediFed API" and "MediFed web app") and your browser opens http://localhost:5173. The first
start takes a minute or two: it generates the simulated hospitals' data and the first model versions.

Sign in as `admin@fl-healthcare.demo` with the password shown on the sign-in page (`demo-password` on a local
demo). Open **Federated Learning** and press **Start new round**. To stop, close the two windows.

### 1.5 The same by hand (if you prefer, or if a script fails)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r backend\requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r backend\requirements-optional.txt   # Prophet and statsmodels, for the situation report's forecast
copy backend\.env.example backend\.env        # only if backend\.env does not exist yet
python run.py                                 # API on http://localhost:8000
```

In a second PowerShell window:

```powershell
cd frontend
npm install --legacy-peer-deps
copy .env.example .env                        # only if .env does not exist yet
npm run dev                                   # web app on http://localhost:5173
```

## 2. macOS and Linux

Install the tools:

- **macOS** (with Homebrew, https://brew.sh): `brew install git python@3.13 node@22`
- **Ubuntu/Debian:** `sudo apt install git python3.13 python3.13-venv` (on older releases use pyenv or the
  deadsnakes PPA for Python 3.13), and Node.js 22 from https://nodejs.org or `nvm install 22`.

Then:

```bash
git clone https://github.com/kavya267-git/medi-fed.git
cd medi-fed
git switch hospital-onboarding
bash scripts/team-setup.sh      # same checks and steps as on Windows; never overwrites a .env
bash scripts/team-start.sh      # API + web app; Ctrl+C stops both
```

Open http://localhost:5173 and sign in as on Windows. By hand: the commands in 1.5 with
`source .venv/bin/activate` and `cp` instead of `copy` (on macOS leave out the `--extra-index-url` part).

## 3. Common problems

| What you see | What to do |
| --- | --- |
| `python` opens the Microsoft Store, or "Python was not found" | Install Python from python.org with "Add python.exe to PATH" ticked. Turn off the `python.exe` and `python3.exe` aliases in Settings → Apps → Advanced app settings → App execution aliases. Use `py -3.13`. |
| "running scripts is disabled on this system" | Start the scripts exactly as shown (`powershell -ExecutionPolicy Bypass -File ...`), or once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| `No matching distribution found for numpy==2.5.4` (or another pinned package) | Your Python is older than 3.12. Install 3.13, delete the `.venv` folder and run the setup again. |
| pip stops half-way (timeout, connection reset) | Run the setup script again; it continues where it stopped. |
| `npm ERR! ERESOLVE` | Use `npm install --legacy-peer-deps` (the setup script does). |
| "Port 8000 (or 5173) is already in use" | Another MediFed is still running: close its windows. To find it: `Get-NetTCPConnection -LocalPort 8000` (Windows) or `lsof -i :8000` (macOS/Linux). |
| "Tailscale Funnel publishes port 8000 … would be public" | Only on a computer that publishes the live system (normally the owner's laptop). Run the local demo elsewhere, or first stop the live system and Funnel: `scripts\live-stop.ps1`, or `tailscale funnel --https=443 off`. |
| The web app says it cannot reach the API, or "Network Error" | Is the API window still running? Is `VITE_API_BASE_URL=http://localhost:8000` in `frontend\.env`? After editing `frontend\.env`, stop and restart `npm run dev`. |
| "Invalid email or password" | On a local demo the password is `demo-password`, unless `DEMO_PASSWORD` in your `backend\.env` says otherwise. |
| Too many sign-in attempts (429) | Wait 15 minutes, or restart the API. |
| The first start is slow | It generates the simulated data and the first models once; later starts are fast. |
| The situation report says the forecast is not available | The forecast is computed in the background after the API starts and takes several minutes; until then the report says it is still being computed. If it stays unavailable, the forecasting packages are missing: run the setup script again (or `.venv\Scripts\python -m pip install -r backend\requirements-optional.txt`), then restart the API. |
| Something is broken after `git pull` | Run the setup script again (new packages), then start again. Your `.env` files are kept. |

To start again from a clean local database, stop MediFed and delete `backend\var\` (it is recreated on the next
start; it holds only your local, simulated data).

## 4. Updating, and working on your own branch

Get the latest code:

```powershell
git switch hospital-onboarding
git pull
powershell -ExecutionPolicy Bypass -File scripts\team-setup.ps1     # installs anything new; keeps your .env
```

**Never push to `hospital-onboarding` directly.** Work on your own branch and open a pull request:

```powershell
git switch hospital-onboarding
git pull
git switch -c yourname/what-you-change      # e.g. priya/fix-map-legend
# ...edit, then run the tests (the first time: .venv\Scripts\python -m pip install -r backend\requirements-dev.txt):
#    .venv\Scripts\python -m pytest     and     cd frontend; npm test
git add <the files you changed>
git commit -m "Say what changed and why"
git push -u origin yourname/what-you-change
```

On GitHub, open a pull request **into `hospital-onboarding`** and ask for a review. To bring your branch up to
date while you work: `git pull origin hospital-onboarding`. Never commit a `.env` file, passwords, tokens or
real patient data (`.env` files are already ignored by git).

Pushing a branch needs collaborator access to the repository: send your GitHub username to the project owner.

## 5. Joining the live system as a hospital

Only when the project owner asks you to. The live system runs on the owner's laptop and is reached through a
public `https://<machine>.<tailnet>.ts.net` address (Tailscale Funnel); its web app is on Vercel. You take part
as **one hospital** from your laptop, in one of two ways.

### 5.1 As one of the built-in hospitals (B, C or D), from your clone

You need the setup from section 1 or 2. The owner tells you which hospital you run and sends you, **privately**
(a direct message, not the group chat), the coordinator's address and that hospital's **node token**. Then:

```powershell
.venv\Scripts\python scripts\setup_hospital.py hospital_b --server https://<machine>.<tailnet>.ts.net --token <your token>
```

(macOS/Linux: `.venv/bin/python scripts/setup_hospital.py ...`.) It generates only that hospital's simulated
data, remembers the address and token in `data\nodes\hospital_b.json` (ignored by git) and starts the node,
which then sends a heartbeat every 10 seconds and takes part in rounds. Keep the window open during the demo;
close it to leave. Next time, `.venv\Scripts\python scripts\setup_hospital.py hospital_b` is enough.

### 5.2 As a new hospital, with the MediFed Hospital Agent (Windows, no clone needed)

1. Open the live web app's sign-in page and choose **Register your hospital**. Fill in the form (simulated
   numbers only) and wait until the owner approves it.
2. Sign in with the email and password you registered. On **My hospital**, press **Generate node token** and
   copy it. It is shown only once, and only to you; nobody needs to send it.
3. Download `MediFed-Hospital-Agent-Windows.zip` from the same page (or from
   https://github.com/kavya267-git/medi-fed/releases/latest), unzip it and run the agent. Windows SmartScreen
   may warn because the program is not signed: "More info" → "Run anyway". The bottom line of the window shows
   the agent's version: it must be **1.6.0 or newer** (older agents cannot train the current ECG model and score the X-ray model differently; if you
   get an older one, ask the owner, and use 5.1 meanwhile).
4. In the agent, type the coordinator's address and paste the token, press **Check token** (it shows your
   hospital's name), choose **Use sample data (SIMULATED)**, press **Check data**, then **Connect**.

### Rules

- **One hospital per laptop**, and each hospital runs on **one** laptop only. When you run Hospital B, the
  owner starts the live system without it (`scripts\live-start.ps1 -Hospitals hospital_a,hospital_c,hospital_d`).
- A node token is like a password: never post it in a group chat, a screenshot, a commit or an issue. If one
  leaks, tell the owner: a registered hospital's token is replaced from **My hospital** (the old one stops
  working at once); a built-in hospital's token changes only when the owner changes `NODE_TOKEN_SECRET`.
- Simulated data only. A teammate's local demo (sections 1-2) is separate from the live system and never needs
  a token.
