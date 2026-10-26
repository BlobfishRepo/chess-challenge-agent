# Chess Challenges local web application

The application uses the existing `ChessGame` and formal challenge DSL as its authoritative rules layer. The FastAPI service generates random-agent batches in a background worker and writes each batch atomically to `generated_games/batches/`. The React frontend provides the batch dashboard, replay, speculative analysis, and temporary board annotations.

## Windows setup

Python 3.10 or newer and Node.js 20 or newer are recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cd frontend
npm.cmd install
```

## Run locally

Open two PowerShell terminals at the repository root. Start the API in the first:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn chess_app.web.api:app --reload
```

Start Vite in the second:

```powershell
cd frontend
npm.cmd run dev
```

Open http://localhost:5173. Vite proxies `/api` to `http://127.0.0.1:8000`.

## Board controls

- Replay: use the navigation buttons, move list, Left/Right arrows, Home, or End.
- Analysis: select **Analyze from here**, then drag a piece. Legality is checked by the Python API and the saved game is never modified.
- Annotations: right-click a square for a circle; right-drag for an arrow. Shift, Ctrl, and Alt select alternate annotation colors. Position changes clear annotations.

## Tests and build

```powershell
python -m pytest -q
cd frontend
npm.cmd run typecheck
npm.cmd run build
```

The only selectable player is currently the existing full-random agent. Natural-language conversion and position evaluation intentionally report as unavailable; Stockfish and trained-model integration are not included.
