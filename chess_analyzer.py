"""Core PGN parsing, Stockfish discovery, and chess mistake analysis logic."""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import chess
import chess.engine
import chess.pgn
import chess.svg

# ---------------------------------------------------------------------------
# Configuration & heuristic thresholds (easy to adjust in one location)
# ---------------------------------------------------------------------------

DEFAULT_DEPTH: int = 10
DEFAULT_MAX_PLIES: int = 60
MAX_PGN_UPLOAD_BYTES: int = 2 * 1024 * 1024  # 2 MB
MAX_PGN_GAMES: int = 100

# Approximate application heuristics (not universal chess standards).
CLASSIFICATION_THRESHOLDS: dict[str, int] = {
    "inaccuracy": 50,  # 50-99 cp
    "mistake": 100,    # 100-199 cp
    "blunder": 200,    # >= 200 cp
}

CLASSIFICATION_GOOD = "Good"
CLASSIFICATION_INACCURACY = "Inaccuracy"
CLASSIFICATION_MISTAKE = "Mistake"
CLASSIFICATION_BLUNDER = "Blunder"

MISTAKE_CLASSIFICATIONS = (
    CLASSIFICATION_INACCURACY,
    CLASSIFICATION_MISTAKE,
    CLASSIFICATION_BLUNDER,
)


class PGNParseError(ValueError):
    """Raised when an uploaded PGN payload cannot be parsed safely."""


class EngineNotFoundError(FileNotFoundError):
    """Raised when no usable Stockfish executable can be located."""


class EngineAnalysisError(RuntimeError):
    """Raised when Stockfish fails unexpectedly during position analysis."""


@dataclass(frozen=True)
class EngineDiscoveryResult:
    """Result of locating a Stockfish binary."""

    path: Optional[str]
    source: str  # e.g., "Sidebar input", "STOCKFISH_PATH", "System PATH", "Not found"
    error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return self.path is not None


@dataclass(frozen=True)
class GameMetadata:
    """Metadata and move count for a parsed PGN game."""

    index: int
    white: str
    black: str
    result: str
    date: str
    opening: str
    event: str
    total_plies: int
    parse_warnings: tuple[str, ...] = ()

    @property
    def selector_label(self) -> str:
        moves_word = "ply" if self.total_plies == 1 else "plies"
        return (
            f"Game {self.index + 1}: {self.white} vs {self.black} "
            f"({self.result}, {self.date}) — {self.total_plies} {moves_word}"
        )


@dataclass
class ParsedGame:
    """Container pairing extracted metadata with the python-chess Game."""

    metadata: GameMetadata
    game: chess.pgn.Game


@dataclass(frozen=True)
class MoveAnalysis:
    """Per-ply analysis result produced by comparing played vs. engine best move."""

    ply: int
    move_number: int
    player: str  # "White" or "Black"
    played_san: str
    best_san: str
    centipawn_loss: Optional[int]
    classification: str
    fen_before: str
    played_uci: str
    best_uci: str
    best_eval_str: str
    played_eval_str: str
    loss_display: str
    is_mate_involved: bool
    severity_rank: int = 0

    @property
    def move_label(self) -> str:
        prefix = f"{self.move_number}." if self.player == "White" else f"{self.move_number}..."
        return f"{prefix} {self.played_san}"

    @property
    def is_mistake(self) -> bool:
        return self.classification in MISTAKE_CLASSIFICATIONS


@dataclass(frozen=True)
class AnalysisSummary:
    """Aggregated statistics across all analyzed moves in a game."""

    moves_analyzed: int
    inaccuracies: int
    mistakes: int
    blunders: int
    biggest_centipawn_loss: int
    mate_mistakes: int = 0


@dataclass
class GameAnalysisResult:
    """Complete analysis payload cached per game and analysis settings."""

    metadata: GameMetadata
    depth: int
    max_plies: int
    moves: list[MoveAnalysis] = field(default_factory=list)
    summary: AnalysisSummary = field(
        default_factory=lambda: AnalysisSummary(0, 0, 0, 0, 0, 0)
    )

    @property
    def significant_mistakes(self) -> list[MoveAnalysis]:
        """Return inaccuracies, mistakes, and blunders sorted worst-first."""
        flagged = [m for m in self.moves if m.is_mistake]
        return sorted(
            flagged,
            key=lambda m: (
                m.severity_rank,
                m.centipawn_loss if m.centipawn_loss is not None else -1,
                -m.ply,
            ),
            reverse=True,
        )


# ---------------------------------------------------------------------------
# Stockfish discovery
# ---------------------------------------------------------------------------

def _validate_executable(candidate: str) -> Optional[str]:
    """Return a resolved executable path if candidate points to a runnable binary."""
    cleaned = candidate.strip().strip('"').strip("'")
    if not cleaned:
        return None

    expanded = os.path.expanduser(os.path.expandvars(cleaned))
    candidate_path = Path(expanded)
    if candidate_path.is_file():
        return str(candidate_path.resolve())

    # Allow bare command names like "stockfish" to resolve via PATH
    resolved = shutil.which(cleaned)
    if resolved:
        return resolved
    return None


def discover_stockfish(sidebar_path: Optional[str] = None) -> EngineDiscoveryResult:
    """Locate the Stockfish executable using sidebar input, env var, or PATH.

    Discovery priority:
    1. Explicit user-supplied path in the sidebar (if non-empty).
    2. ``STOCKFISH_PATH`` environment variable.
    3. System ``PATH`` lookup for common Stockfish binary names.
    """
    if sidebar_path and sidebar_path.strip():
        resolved = _validate_executable(sidebar_path)
        if resolved:
            return EngineDiscoveryResult(path=resolved, source="Sidebar configuration")
        return EngineDiscoveryResult(
            path=None,
            source="Sidebar configuration",
            error=f"No executable found at '{sidebar_path.strip()}'.",
        )

    env_path = os.environ.get("STOCKFISH_PATH", "").strip()
    if env_path:
        resolved = _validate_executable(env_path)
        if resolved:
            return EngineDiscoveryResult(path=resolved, source="STOCKFISH_PATH")
        return EngineDiscoveryResult(
            path=None,
            source="STOCKFISH_PATH",
            error=f"STOCKFISH_PATH is set to '{env_path}', but the file was not found.",
        )

    for binary_name in ("stockfish", "stockfish.exe", "stockfish-windows-x86-64-avx2.exe"):
        resolved = shutil.which(binary_name)
        if resolved:
            return EngineDiscoveryResult(path=resolved, source="System PATH")

    return EngineDiscoveryResult(
        path=None,
        source="Not found",
        error="Stockfish executable not found in STOCKFISH_PATH or system PATH.",
    )


# ---------------------------------------------------------------------------
# PGN parsing & validation
# ---------------------------------------------------------------------------

def _extract_opening(headers: chess.pgn.Headers) -> str:
    """Extract a readable opening label from PGN headers when available."""
    opening = headers.get("Opening", "").strip()
    eco = headers.get("ECO", "").strip()

    if opening and eco and eco not in opening:
        return f"{eco} — {opening}"
    if opening:
        return opening
    if eco:
        return eco
    return "Not specified"


def _clean_header(headers: chess.pgn.Headers, key: str, default: str = "Unknown") -> str:
    value = headers.get(key, "").strip()
    if not value or value == "?":
        return default
    return value


def decode_pgn_bytes(raw_bytes: bytes, max_bytes: int = MAX_PGN_UPLOAD_BYTES) -> str:
    """Validate upload size and decode PGN bytes into text."""
    if not raw_bytes:
        raise PGNParseError("The uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise PGNParseError(
            f"Uploaded file exceeds the {limit_mb:.1f} MB size limit."
        )

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            if text.strip():
                return text
        except UnicodeDecodeError:
            continue

    raise PGNParseError("Could not decode the uploaded file as text.")


def parse_pgn_games(pgn_text: str, max_games: int = MAX_PGN_GAMES) -> list[ParsedGame]:
    """Parse one or more PGN games from text using python-chess.

    Raises ``PGNParseError`` if no valid games are present or the input is
    clearly malformed.
    """
    if not pgn_text or not pgn_text.strip():
        raise PGNParseError("The PGN input is empty.")

    stream = io.StringIO(pgn_text)
    parsed_games: list[ParsedGame] = []

    while len(parsed_games) < max_games:
        game = chess.pgn.read_game(stream)
        if game is None:
            break

        mainline_moves = list(game.mainline_moves())
        default_header_values = {"", "?", "????.??.??", "*"}
        has_meaningful_headers = any(
            v.strip() not in default_header_values
            for v in game.headers.values()
        )

        # Skip stray non-PGN / empty blocks that have neither moves nor real headers.
        if not mainline_moves and not has_meaningful_headers:
            if game.errors and not parsed_games:
                raise PGNParseError(
                    f"Malformed PGN: {game.errors[0]}"
                )
            continue

        # If a game failed to parse any moves and recorded parser errors, surface it.
        if game.errors and not mainline_moves:
            raise PGNParseError(
                f"Malformed PGN in game {len(parsed_games) + 1}: {game.errors[0]}"
            )

        headers = game.headers
        metadata = GameMetadata(
            index=len(parsed_games),
            white=_clean_header(headers, "White", "Unknown White"),
            black=_clean_header(headers, "Black", "Unknown Black"),
            result=_clean_header(headers, "Result", "*"),
            date=_clean_header(headers, "Date", "Unknown"),
            opening=_extract_opening(headers),
            event=_clean_header(headers, "Event", "Casual / Unspecified"),
            total_plies=len(mainline_moves),
            parse_warnings=tuple(str(err) for err in game.errors),
        )
        parsed_games.append(ParsedGame(metadata=metadata, game=game))

    if not parsed_games:
        raise PGNParseError(
            "No valid chess games were found in this file. Please upload a valid .pgn file."
        )

    return parsed_games


# ---------------------------------------------------------------------------
# Centipawn loss, mate handling, and classification helpers
# ---------------------------------------------------------------------------

def classify_centipawn_loss(
    centipawn_loss: int,
    thresholds: dict[str, int] = CLASSIFICATION_THRESHOLDS,
) -> str:
    """Classify a non-negative numeric centipawn loss using heuristic thresholds."""
    clamped = max(0, centipawn_loss)
    if clamped >= thresholds["blunder"]:
        return CLASSIFICATION_BLUNDER
    if clamped >= thresholds["mistake"]:
        return CLASSIFICATION_MISTAKE
    if clamped >= thresholds["inaccuracy"]:
        return CLASSIFICATION_INACCURACY
    return CLASSIFICATION_GOOD


def format_score(score: chess.engine.Score) -> str:
    """Format a player-perspective python-chess Score for display."""
    if score.is_mate():
        mate_in = score.mate()
        if score > chess.engine.Cp(0):
            return "Mate" if mate_in == 0 else f"+M{mate_in}"
        return "Mated" if mate_in == 0 else f"-M{abs(mate_in or 0)}"

    cp = score.score()
    if cp is None:
        return "0.00"
    pawns = cp / 100.0
    return f"{pawns:+.2f}"


def evaluate_move_quality(
    best_score: chess.engine.Score,
    played_score: chess.engine.Score,
    played_uci: str,
    best_uci: str,
    thresholds: dict[str, int] = CLASSIFICATION_THRESHOLDS,
) -> tuple[Optional[int], str, str, bool, int]:
    """Compute centipawn loss (when numeric), classification, display label, and sort rank.

    Returns:
        (centipawn_loss, classification, loss_display, is_mate_involved, severity_rank)

    When a forced mate is present in either evaluation, ``centipawn_loss`` is
    returned as ``None`` so the UI never displays a misleading numeric value.
    """
    is_mate = best_score.is_mate() or played_score.is_mate()

    # If the player played Stockfish's top move, search variance between the
    # unrestricted and root_moves calls must never flag the best move as an error.
    if played_uci == best_uci:
        return (None if is_mate else 0), CLASSIFICATION_GOOD, "0 cp", is_mate, 0

    if not is_mate:
        best_cp = best_score.score()
        played_cp = played_score.score()
        assert best_cp is not None and played_cp is not None

        centipawn_loss = max(0, best_cp - played_cp)
        classification = classify_centipawn_loss(centipawn_loss, thresholds)
        loss_display = f"{centipawn_loss} cp"
        return centipawn_loss, classification, loss_display, False, centipawn_loss

    # Forced-mate handling without synthetic centipawn values
    if played_uci == best_uci or played_score >= best_score:
        return None, CLASSIFICATION_GOOD, "0 cp", True, 0

    best_is_winning_mate = best_score.is_mate() and best_score > chess.engine.Cp(0)
    best_is_losing_mate = best_score.is_mate() and best_score < chess.engine.Cp(0)
    played_is_winning_mate = played_score.is_mate() and played_score > chess.engine.Cp(0)
    played_is_losing_mate = played_score.is_mate() and played_score < chess.engine.Cp(0)

    # Player had a forced mate
    if best_is_winning_mate:
        if played_is_winning_mate:
            # Slower mate, still winning by force
            return None, CLASSIFICATION_GOOD, "Slower mate", True, 0
        if played_is_losing_mate:
            return None, CLASSIFICATION_BLUNDER, "Allowed mate", True, 10_000
        played_cp = played_score.score() or 0
        if played_cp >= 300:
            return None, CLASSIFICATION_MISTAKE, "Missed mate", True, 5_000
        return None, CLASSIFICATION_BLUNDER, "Missed mate", True, 9_500

    # Best move avoided forced mate, but played move walked into forced mate
    if not best_is_losing_mate and played_is_losing_mate:
        return None, CLASSIFICATION_BLUNDER, "Allowed mate", True, 10_000

    # Position was already a forced mate against the player even with best play
    return None, CLASSIFICATION_GOOD, "Forced mate", True, 0


def summarize_analysis(moves: list[MoveAnalysis]) -> AnalysisSummary:
    """Aggregate summary metrics across analyzed moves."""
    inaccuracies = sum(1 for m in moves if m.classification == CLASSIFICATION_INACCURACY)
    mistakes = sum(1 for m in moves if m.classification == CLASSIFICATION_MISTAKE)
    blunders = sum(1 for m in moves if m.classification == CLASSIFICATION_BLUNDER)
    numeric_losses = [m.centipawn_loss for m in moves if m.centipawn_loss is not None]
    biggest_cp = max(numeric_losses, default=0)
    mate_mistakes = sum(1 for m in moves if m.is_mistake and m.centipawn_loss is None)

    return AnalysisSummary(
        moves_analyzed=len(moves),
        inaccuracies=inaccuracies,
        mistakes=mistakes,
        blunders=blunders,
        biggest_centipawn_loss=biggest_cp,
        mate_mistakes=mate_mistakes,
    )


# ---------------------------------------------------------------------------
# Stockfish game analysis
# ---------------------------------------------------------------------------

ProgressCallback = Callable[[int, int, str], None]

_EVENT_LOOP_POLICY_LOCK = threading.Lock()


def _open_uci_engine(engine_path: str) -> chess.engine.SimpleEngine:
    """Start a UCI engine, ensuring ProactorEventLoop on Windows.

    Tornado/Streamlit configures WindowsSelectorEventLoopPolicy on Windows,
    which raises NotImplementedError for asyncio subprocesses. Temporarily
    applying python-chess's Proactor EventLoopPolicy while spawning the engine
    thread allows subprocess creation without altering Tornado's running loop.
    """
    if sys.platform == "win32":
        with _EVENT_LOOP_POLICY_LOCK:
            previous_policy = asyncio.get_event_loop_policy()
            proactor_policy = chess.engine.EventLoopPolicy()
            if type(previous_policy) is not type(proactor_policy):
                asyncio.set_event_loop_policy(proactor_policy)
                try:
                    return chess.engine.SimpleEngine.popen_uci(engine_path)
                finally:
                    asyncio.set_event_loop_policy(previous_policy)
    return chess.engine.SimpleEngine.popen_uci(engine_path)


def analyze_game(
    game: chess.pgn.Game,
    metadata: GameMetadata,
    engine_path: str,
    depth: int = DEFAULT_DEPTH,
    max_plies: int = DEFAULT_MAX_PLIES,
    progress_callback: Optional[ProgressCallback] = None,
    thresholds: dict[str, int] = CLASSIFICATION_THRESHOLDS,
) -> GameAnalysisResult:
    """Analyze a PGN game move-by-move with Stockfish.

    Always closes the Stockfish process in a ``finally`` block even if an
    error occurs mid-analysis.
    """
    if depth < 1:
        raise ValueError("Analysis depth must be at least 1.")
    if max_plies < 1:
        raise ValueError("Max plies must be at least 1.")

    mainline = list(game.mainline_moves())
    if not mainline:
        return GameAnalysisResult(
            metadata=metadata,
            depth=depth,
            max_plies=max_plies,
            moves=[],
            summary=summarize_analysis([]),
        )

    plies_to_analyze = mainline[:max_plies]
    total_plies = len(plies_to_analyze)
    board = game.board()
    analyzed_moves: list[MoveAnalysis] = []

    engine: Optional[chess.engine.SimpleEngine] = None
    try:
        try:
            engine = _open_uci_engine(engine_path)
        except (OSError, NotImplementedError) as exc:
            raise EngineNotFoundError(
                f"Failed to start Stockfish at '{engine_path}': {exc}"
            ) from exc

        limit = chess.engine.Limit(depth=depth)

        for ply_idx, move in enumerate(plies_to_analyze, start=1):
            if not board.is_legal(move):
                raise EngineAnalysisError(
                    f"Illegal move {move.uci()} encountered at ply {ply_idx}."
                )

            player_color = board.turn
            player_name = "White" if player_color == chess.WHITE else "Black"
            move_number = (ply_idx + 1) // 2
            fen_before = board.fen()
            played_san = board.san(move)
            played_uci = move.uci()

            if progress_callback is not None:
                prefix = f"{move_number}." if player_color == chess.WHITE else f"{move_number}..."
                progress_callback(ply_idx, total_plies, f"{prefix} {played_san}")

            # Step 2 & 3: Unrestricted analysis to get engine's best move & eval
            best_info = engine.analyse(board, limit)
            pv = best_info.get("pv")
            best_pov = best_info.get("score")
            if not pv or best_pov is None:
                raise EngineAnalysisError(
                    f"Stockfish returned incomplete analysis at ply {ply_idx}."
                )

            best_move = pv[0]
            best_san = board.san(best_move)
            best_uci = best_move.uci()
            best_score = best_pov.pov(player_color)

            # Step 4: Restricted analysis using root_moves=[move]
            played_info = engine.analyse(board, limit, root_moves=[move])
            played_pov = played_info.get("score")
            if played_pov is None:
                raise EngineAnalysisError(
                    f"Stockfish returned no score for {played_san} at ply {ply_idx}."
                )
            played_score = played_pov.pov(player_color)

            # Step 5-7: Compare from the same player's perspective
            cp_loss, classification, loss_display, is_mate, severity = (
                evaluate_move_quality(
                    best_score=best_score,
                    played_score=played_score,
                    played_uci=played_uci,
                    best_uci=best_uci,
                    thresholds=thresholds,
                )
            )

            analyzed_moves.append(
                MoveAnalysis(
                    ply=ply_idx,
                    move_number=move_number,
                    player=player_name,
                    played_san=played_san,
                    best_san=best_san,
                    centipawn_loss=cp_loss,
                    classification=classification,
                    fen_before=fen_before,
                    played_uci=played_uci,
                    best_uci=best_uci,
                    best_eval_str=format_score(best_score),
                    played_eval_str=format_score(played_score),
                    loss_display=loss_display,
                    is_mate_involved=is_mate,
                    severity_rank=severity,
                )
            )

            board.push(move)

    except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
        raise EngineAnalysisError(f"Stockfish engine error: {exc}") from exc
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                try:
                    engine.close()
                except Exception:
                    pass

    return GameAnalysisResult(
        metadata=metadata,
        depth=depth,
        max_plies=max_plies,
        moves=analyzed_moves,
        summary=summarize_analysis(analyzed_moves),
    )


# ---------------------------------------------------------------------------
# SVG board rendering helper
# ---------------------------------------------------------------------------

def render_mistake_board_svg(
    move: MoveAnalysis,
    size: int = 440,
    orientation: Optional[chess.Color] = None,
) -> str:
    """Render an SVG board before the move, highlighting played & best moves."""
    board = chess.Board(move.fen_before)
    played_move = chess.Move.from_uci(move.played_uci)
    best_move = chess.Move.from_uci(move.best_uci)

    if orientation is None:
        orientation = chess.WHITE if move.player == "White" else chess.BLACK

    # Highlight origin & target squares of the actual move played
    fill: dict[chess.Square, str] = {
        played_move.from_square: "#e67e2266",
        played_move.to_square: "#e74c3c88",
    }

    arrows: list[chess.svg.Arrow] = [
        chess.svg.Arrow(
            best_move.from_square,
            best_move.to_square,
            color="#2ecc71cc",
        )
    ]

    # If the played move differs from best move, also draw a subtle red/orange arrow
    if played_move != best_move:
        arrows.insert(
            0,
            chess.svg.Arrow(
                played_move.from_square,
                played_move.to_square,
                color="#e74c3caa",
            ),
        )

    return chess.svg.board(
        board=board,
        orientation=orientation,
        fill=fill,
        arrows=arrows,
        size=size,
        coordinates=True,
        colors={
            "square light": "#d9e1e8",
            "square dark": "#6e859c",
            "margin": "#161b22",
            "inner border": "#30363d",
            "outer border": "#30363d",
            "coord": "#9aa7b8",
        },
    )
