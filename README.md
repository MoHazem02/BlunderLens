# BlunderLens

BlunderLens is a local, dark-themed chess game reviewer built with Python, Streamlit, `python-chess`, Pandas, and Stockfish. Upload a `.pgn` file (including multi-game files), analyze a game move-by-move with Stockfish, review a summary of your mistakes, and inspect every inaccuracy, mistake, and blunder visually on an interactive chessboard.
<img width="1206" height="678" alt="image" src="https://github.com/user-attachments/assets/b7a62d76-72e2-41af-a151-bdd92fa7b89c" />

<img width="1100" height="321" alt="image" src="https://github.com/user-attachments/assets/a7f51c41-4942-459a-8ae7-95fa0af0e0d4" />

<img width="1701" height="870" alt="image" src="https://github.com/user-attachments/assets/e58451d7-f21b-4931-95f9-0ccb2b8f5d31" />

---

## Clear Separation of Responsibilities

To keep the system transparent and easy to reason about, BlunderLens divides work across three distinct layers:

1. **What Stockfish Is Responsible For**
   - Stockfish is an external local UCI chess engine.
   - For each move in the game, Stockfish independently searches the position twice at the configured depth:
     1. **Unrestricted search** to find the engine's best move and evaluation.
     2. **Restricted search (`root_moves=[played_move]`)** to evaluate the actual move played.
   - Stockfish provides all tactical search and position evaluations (`Cp` centipawns or `Mate` scores). BlunderLens does **not** include a custom chess engine, trained machine learning model, or autonomous AI coach.

2. **What the Classification Heuristics Do**
   - BlunderLens converts both Stockfish evaluations to the moving player's perspective via `python-chess` (`PovScore.pov(player_color)`).
   - For non-mate positions, centipawn loss is computed as:
     ```text
     centipawn_loss = max(0, best_move_eval_cp - played_move_eval_cp)
     ```
   - Moves are labeled using **approximate application heuristics** defined in one place (`CLASSIFICATION_THRESHOLDS` in `chess_analyzer.py`):
     - **Good:** `< 50 cp`
     - **Inaccuracy:** `50–99 cp`
     - **Mistake:** `100–199 cp`
     - **Blunder:** `>= 200 cp`
   - These thresholds are practical approximations for highlighting review candidates—they are **not** universal chess standards.
   - When a forced mate (`Mate`) is involved in either evaluation, BlunderLens avoids displaying misleading synthetic centipawn numbers and instead reports the mate swing directly (e.g., `Missed mate`, `Allowed mate`).

3. **What the Application Actually Implements**
   - **PGN Parsing & Validation (`chess_analyzer.py`):** Multi-game PGN parsing, metadata extraction (White, Black, Result, Date, Opening/ECO), upload size limits, and graceful error handling for malformed or empty files.
   - **Engine Lifecycle Management (`chess_analyzer.py`):** Stockfish discovery (`Sidebar input` -> `STOCKFISH_PATH` -> system `PATH`), live progress callbacks, and guaranteed process cleanup (`engine.quit()` in a `finally` block).
   - **Dashboard & Mistake Explorer (`app.py`):** Dark-themed Streamlit interface with session-state caching (so inspecting mistakes never re-runs Stockfish), summary cards, a sortable Pandas mistake table, and an SVG chessboard showing the played move (highlighted squares + red arrow) alongside Stockfish's best move (green arrow) plus a copyable FEN.

---

## Project Architecture

```text
BlunderLens2/
├── .streamlit/
│   └── config.toml          # Dark theme & upload limit configuration
├── tests/
│   └── test_chess_analyzer.py  # Unit tests for PGN parsing, heuristics, and engine logic
├── app.py                   # Streamlit UI, session-state caching, dashboard, Mistake Explorer
├── chess_analyzer.py        # PGN parsing, Stockfish discovery, UCI analysis, SVG rendering
├── requirements.txt         # Runtime & test dependencies
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Create and Activate a Virtual Environment (Recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Install Stockfish on Windows

BlunderLens requires a local Stockfish binary to run engine analysis (the rest of the UI starts cleanly and displays setup guidance even if Stockfish is not yet installed).

1. Download the Windows build from [https://stockfishchess.org/download/](https://stockfishchess.org/download/).
2. Extract the ZIP archive to a permanent folder, for example:
   `C:\Tools\stockfish\`
3. Make the binary discoverable using **any one** of these three options:
   - **Option A (Sidebar Input):** Paste the full executable path (e.g. `C:\Tools\stockfish\stockfish-windows-x86-64-avx2.exe`) into the **Stockfish Executable Path** box in the BlunderLens sidebar.
   - **Option B (`STOCKFISH_PATH` Environment Variable):**
     ```powershell
     $env:STOCKFISH_PATH = "C:\Tools\stockfish\stockfish-windows-x86-64-avx2.exe"
     ```
     (Or configure `STOCKFISH_PATH` permanently in Windows System Environment Variables.)
   - **Option C (System `PATH`):** Rename/copy the binary to `stockfish.exe`, add `C:\Tools\stockfish` to your Windows `PATH`, and open a new terminal.

---

## Usage

Start the Streamlit application from the project root:

```powershell
streamlit run app.py
```

Then in your browser:

1. Check the **Engine & Analysis** sidebar to confirm Stockfish is detected and adjust **Analysis Depth** (default: `10`) and **Max Plies to Analyze** (default: `60`).
2. Upload a `.pgn` file (or click **Load Sample PGN** to test immediately with a built-in 2-game PGN).
3. If the PGN contains multiple games, choose the game you want to review.
4. Click **Analyze Game with Stockfish** and follow the live ply progress bar.
5. Review the **Analysis Summary** cards and **Significant Mistakes** table.
6. Select any mistake from the table, dropdown, or **Prev / Next** buttons to inspect the board position before the move, compare the played move vs. Stockfish's best move, and copy the FEN.

---

## Running Tests

Run the unit test suite with `pytest`:

```powershell
python -m pytest -v
```
