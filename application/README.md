# CrisisAlign application

You need Python 3.13 and Node.js with npm. Open two PowerShell terminals in the repository root before running the commands below.

If Python is missing, install it with `winget install --id Python.Python.3.13 --exact`, then reopen PowerShell. Check it with `py -3.13 --version`.

## Backend

```powershell
Set-Location application/backend
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

If your terminal is already in `application/backend`, skip the `Set-Location` line. The backend downloads the model bundle on first startup. If you already have the verified checkpoint, set `$env:CRISISALIGN_CHECKPOINT` to its full path before starting the backend.

## Frontend

```powershell
Set-Location application/frontend
npm ci
npm run dev
```

Open http://localhost:5173. Keep both terminals running.
