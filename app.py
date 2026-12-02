"""BlunderLens — Personal Chess Game Reviewer powered by Stockfish & Streamlit."""

from __future__ import annotations

import base64
import hashlib
import html
from typing import Optional

import chess
import pandas as pd
import streamlit as st

from chess_analyzer import (
    CLASSIFICATION_BLUNDER,
    CLASSIFICATION_INACCURACY,
    CLASSIFICATION_MISTAKE,
    CLASSIFICATION_THRESHOLDS,
    DEFAULT_DEPTH,
    DEFAULT_MAX_PLIES,
    MAX_PGN_UPLOAD_BYTES,
    EngineAnalysisError,
    EngineDiscoveryResult,
    EngineNotFoundError,
    GameAnalysisResult,
    MoveAnalysis,
    PGNParseError,
    analyze_game,
    decode_pgn_bytes,
    discover_stockfish,
    parse_pgn_games,
    render_mistake_board_svg,
)

# Sample multi-game PGN for quick testing without an external file
SAMPLE_PGN = """[Event "BlunderLens Sample — Tactical Skirmish"]
[Site "Local Demo"]
[Date "2024.05.12"]
[Round "1"]
[White "Club Player A"]
[Black "Club Player B"]
[Result "1-0"]
[ECO "C50"]
[Opening "Italian Game"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. d3 Nf6 5. O-O d6 6. c3 O-O 7. Bb3 a6
8. Nbd2 Ba7 9. Re1 Ng4 10. Re2 Kh8 11. h3 Nxf2 12. Rxf2 Bxf2+ 13. Kxf2 f5
14. Kg1 fxe4 15. Nxe4 d5 16. Neg5 h6 17. Qe1 hxg5 18. Nxg5 Qf6 19. Qh4+ Qh6
20. Nf7+ Rxf7 21. Bxh6 gxh6 22. Qxh6+ Kg8 23. Bxd5 Nd8 24. Qg6+ Kf8
25. Bxf7 Nxf7 26. Rf1 Ke7 27. Rxf7+ Kd8 28. Qg8# 1-0

[Event "BlunderLens Sample — Fool's Mate"]
[Site "Local Demo"]
[Date "2024.05.12"]
[Round "2"]
[White "Beginner White"]
[Black "Opportunist Black"]
[Result "0-1"]
[ECO "A00"]
[Opening "Barnes Opening"]

1. f3 e5 2. g4 Qh4# 0-1
"""

BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    CLASSIFICATION_INACCURACY: ("#38bdf8", "#0c2d48", "Inaccuracy"),
    CLASSIFICATION_MISTAKE: ("#f59e0b", "#3b2307", "Mistake"),
    CLASSIFICATION_BLUNDER: ("#f87171", "#450a0a", "Blunder"),
}


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .bl-header {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #161b22 0%, #1c2430 100%);
            border: 1px solid #30363d;
            margin-bottom: 1.25rem;
        }
        .bl-title {
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f0f6fc;
            margin: 0;
        }
        .bl-subtitle {
            color: #9aa7b8;
            font-size: 0.96rem;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        .bl-card {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            height: 100%;
        }
        .bl-card-label {
            color: #8b949e;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }
        .bl-card-value {
            color: #f0f6fc;
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .bl-card-sub {
            color: #8b949e;
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }
        .bl-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .bl-move-box {
            background-color: #0d1117;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.65rem;
        }
        .bl-legend {
            display: flex;
            gap: 1.2rem;
            flex-wrap: wrap;
            font-size: 0.83rem;
            color: #9aa7b8;
            margin-top: 0.5rem;
        }
        .bl-dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 6px;
            vertical-align: middle;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _classification_badge_html(classification: str) -> str:
    fg, bg, label = BADGE_STYLES.get(
        classification, ("#9aa7b8", "#21262d", classification)
    )
    return (
        f'<span class="bl-badge" style="color:{fg}; background:{bg}; '
        f'border:1px solid {fg}55;">{label}</span>'
    )


def _render_svg_board(svg_markup: str) -> None:
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    st.markdown(
        f'<div style="display:flex; justify-content:center;">'
        f'<img src="data:image/svg+xml;base64,{encoded}" '
        f'style="width:100%; max-width:440px; border-radius:8px; '
        f'border:1px solid #30363d;" alt="Chessboard position" />'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_windows_stockfish_instructions() -> None:
    st.warning(
        "Stockfish was not detected. You can still upload and inspect PGN games, "
        "or configure Stockfish below to enable engine analysis."
    )
    with st.expander("How to install Stockfish on Windows", expanded=True):
        st.markdown(
            """
            1. Download the official Windows binary from [stockfishchess.org/download](https://stockfishchess.org/download/).
            2. Extract the ZIP archive (e.g., to `C:\\Tools\\stockfish\\`).
            3. Either:
               - Paste the full path to `stockfish-windows-x86-64-avx2.exe` (or `stockfish.exe`) into the **Stockfish Executable Path** field in the sidebar, **or**
               - Set the `STOCKFISH_PATH` environment variable to that executable path, **or**
               - Add the extracted folder to your Windows `PATH` (and rename/alias the binary to `stockfish.exe`), then restart the terminal and Streamlit.
            """
        )


def _init_session_state() -> None:
    if "analysis_cache" not in st.session_state:
        st.session_state.analysis_cache = {}
    if "pgn_source_text" not in st.session_state:
        st.session_state.pgn_source_text = None
    if "pgn_source_name" not in st.session_state:
        st.session_state.pgn_source_name = None
    if "active_cache_key" not in st.session_state:
        st.session_state.active_cache_key = None


def _build_mistakes_dataframe(mistakes: list[MoveAnalysis]) -> pd.DataFrame:
    rows = []
    for m in mistakes:
        rows.append(
            {
                "Move": m.move_label,
                "Player": m.player,
                "Played": m.played_san,
                "Best Move": m.best_san,
                "Loss": m.loss_display,
                "Played Eval": m.played_eval_str,
                "Best Eval": m.best_eval_str,
                "Classification": m.classification,
            }
        )
    return pd.DataFrame(rows)


def _render_sidebar() -> tuple[EngineDiscoveryResult, int, int]:
    with st.sidebar:
        st.header("Engine & Analysis")

        sidebar_engine_path = st.text_input(
            "Stockfish Executable Path (optional)",
            value="",
            placeholder=r"e.g. C:\Tools\stockfish\stockfish.exe",
            help=(
                "Optional override. Leave blank to auto-detect via "
                "STOCKFISH_PATH or system PATH."
            ),
        )

        discovery = discover_stockfish(sidebar_engine_path)
        if discovery.is_available:
            st.success(f"Stockfish ready ({discovery.source})")
            st.caption(f"`{discovery.path}`")
        else:
            st.error("Stockfish not found")
            if discovery.error:
                st.caption(discovery.error)

        st.divider()

        depth = st.slider(
            "Analysis Depth",
            min_value=4,
            max_value=20,
            value=DEFAULT_DEPTH,
            step=1,
            help="Higher depth improves accuracy but increases analysis time.",
        )

        max_plies = st.slider(
            "Max Plies to Analyze",
            min_value=10,
            max_value=200,
            value=DEFAULT_MAX_PLIES,
            step=10,
            help="1 full move = 2 plies (White + Black). Default is 60 plies.",
        )

        st.divider()
        st.subheader("Heuristic Thresholds")
        inacc = CLASSIFICATION_THRESHOLDS["inaccuracy"]
        mist = CLASSIFICATION_THRESHOLDS["mistake"]
        blun = CLASSIFICATION_THRESHOLDS["blunder"]
        st.markdown(
            f"""
            - **Good:** `< {inacc} cp`
            - **Inaccuracy:** `{inacc}–{mist - 1} cp`
            - **Mistake:** `{mist}–{blun - 1} cp`
            - **Blunder:** `>= {blun} cp`
            """
        )
        st.caption(
            "Approximate application heuristics; forced mates are classified "
            "separately without synthetic centipawn values."
        )

    return discovery, depth, max_plies


def _render_summary_cards(result: GameAnalysisResult) -> None:
    summary = result.summary
    cols = st.columns(5)
    cards = [
        ("Moves Analyzed", str(summary.moves_analyzed), f"Depth {result.depth}"),
        ("Inaccuracies", str(summary.inaccuracies), f"{CLASSIFICATION_THRESHOLDS['inaccuracy']}–{CLASSIFICATION_THRESHOLDS['mistake'] - 1} cp"),
        ("Mistakes", str(summary.mistakes), f"{CLASSIFICATION_THRESHOLDS['mistake']}–{CLASSIFICATION_THRESHOLDS['blunder'] - 1} cp"),
        ("Blunders", str(summary.blunders), f">= {CLASSIFICATION_THRESHOLDS['blunder']} cp / mate"),
        (
            "Biggest CP Loss",
            f"{summary.biggest_centipawn_loss} cp",
            (
                f"+ {summary.mate_mistakes} forced-mate swing(s)"
                if summary.mate_mistakes > 0
                else "Single worst numeric move"
            ),
        ),
    ]
    for col, (label, value, sub) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="bl-card">
                    <div class="bl-card-label">{label}</div>
                    <div class="bl-card-value">{value}</div>
                    <div class="bl-card-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_mistake_explorer(mistakes: list[MoveAnalysis], cache_key: str) -> None:
    st.subheader("Mistake Explorer")

    total = len(mistakes)
    select_key = f"explorer_select_{cache_key}"
    if select_key not in st.session_state or st.session_state[select_key] >= total:
        st.session_state[select_key] = 0

    options = list(range(total))

    def _format_option(idx: int) -> str:
        m = mistakes[idx]
        return f"#{idx + 1} — {m.move_label} ({m.player}) · {m.classification} · {m.loss_display}"

    def _go_prev() -> None:
        st.session_state[select_key] = max(0, st.session_state[select_key] - 1)

    def _go_next() -> None:
        st.session_state[select_key] = min(total - 1, st.session_state[select_key] + 1)

    nav_col1, nav_col2, nav_col3 = st.columns([6, 1, 1])
    with nav_col1:
        selected_idx = st.selectbox(
            "Select a mistake to inspect",
            options=options,
            format_func=_format_option,
            key=select_key,
        )

    with nav_col2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        st.button(
            "Prev",
            use_container_width=True,
            disabled=selected_idx == 0,
            on_click=_go_prev,
        )

    with nav_col3:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        st.button(
            "Next",
            use_container_width=True,
            disabled=selected_idx >= total - 1,
            on_click=_go_next,
        )

    mistake = mistakes[selected_idx]

    board_col, detail_col = st.columns([1.15, 1], gap="large")

    with board_col:
        default_orientation = "White" if mistake.player == "White" else "Black"
        flip_board = st.checkbox(
            f"Flip board (currently {default_orientation}'s perspective)",
            value=False,
            key=f"flip_{cache_key}_{mistake.ply}",
        )
        orientation = (
            (chess.BLACK if mistake.player == "White" else chess.WHITE)
            if flip_board
            else (chess.WHITE if mistake.player == "White" else chess.BLACK)
        )
        svg = render_mistake_board_svg(mistake, size=440, orientation=orientation)
        _render_svg_board(svg)
        st.markdown(
            """
            <div class="bl-legend">
                <span><span class="bl-dot" style="background:#e74c3c;"></span>Actual move played (highlight &amp; red arrow)</span>
                <span><span class="bl-dot" style="background:#2ecc71;"></span>Stockfish best move (green arrow)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with detail_col:
        badge_html = _classification_badge_html(mistake.classification)
        st.markdown(
            f"### {mistake.move_label} &nbsp; {badge_html}",
            unsafe_allow_html=True,
        )
        st.caption(f"Ply {mistake.ply} · {mistake.player} to move")

        st.markdown(
            f"""
            <div class="bl-move-box">
                <div class="bl-card-label">Played Move</div>
                <div style="font-size:1.2rem; font-weight:700; color:#f87171;">
                    {mistake.played_san}
                    <span style="font-size:0.9rem; font-weight:500; color:#9aa7b8;">
                        (UCI: {mistake.played_uci} · Eval: {mistake.played_eval_str})
                    </span>
                </div>
            </div>
            <div class="bl-move-box">
                <div class="bl-card-label">Stockfish Best Move</div>
                <div style="font-size:1.2rem; font-weight:700; color:#4ade80;">
                    {mistake.best_san}
                    <span style="font-size:0.9rem; font-weight:500; color:#9aa7b8;">
                        (UCI: {mistake.best_uci} · Eval: {mistake.best_eval_str})
                    </span>
                </div>
            </div>
            <div class="bl-move-box">
                <div class="bl-card-label">Evaluation Impact</div>
                <div style="font-size:1.15rem; font-weight:700; color:#f0f6fc;">
                    {mistake.loss_display}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Position FEN (before move)**")
        st.code(mistake.fen_before, language=None)


def main() -> None:
    st.set_page_config(
        page_title="BlunderLens — Chess Game Reviewer",
        page_icon="♟️",
        layout="wide",
    )
    _init_session_state()
    _inject_custom_css()

    st.markdown(
        """
        <div class="bl-header">
            <h1 class="bl-title">BlunderLens</h1>
            <p class="bl-subtitle">
                Upload a PGN chess game, evaluate every move with Stockfish, and inspect your biggest mistakes on the board.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    discovery, depth, max_plies = _render_sidebar()

    if not discovery.is_available:
        _render_windows_stockfish_instructions()

    # --- PGN Upload / Sample Area ---
    st.subheader("1. Upload PGN Game")
    upload_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")

    with upload_col:
        uploaded_file = st.file_uploader(
            "Choose a .pgn file (max 2 MB, single or multi-game)",
            type=["pgn"],
            help="Standard PGN files from Chess.com, Lichess, or desktop chess software.",
        )

    with sample_col:
        use_sample = st.button(
            "Load Sample PGN",
            use_container_width=True,
            help="Load a built-in 2-game sample PGN to try BlunderLens immediately.",
        )

    if use_sample:
        st.session_state.pgn_source_text = SAMPLE_PGN
        st.session_state.pgn_source_name = "sample_games.pgn"

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        try:
            decoded = decode_pgn_bytes(raw_bytes, max_bytes=MAX_PGN_UPLOAD_BYTES)
            st.session_state.pgn_source_text = decoded
            st.session_state.pgn_source_name = uploaded_file.name
        except PGNParseError as exc:
            st.error(str(exc))
            return

    pgn_text: Optional[str] = st.session_state.pgn_source_text
    if not pgn_text:
        st.info("Upload a `.pgn` file above or click **Load Sample PGN** to get started.")
        return

    try:
        parsed_games = parse_pgn_games(pgn_text)
    except PGNParseError as exc:
        st.error(str(exc))
        return

    st.caption(
        f"Loaded `{st.session_state.pgn_source_name}` — {len(parsed_games)} game(s) found."
    )

    # --- Game Selection & Metadata ---
    if len(parsed_games) > 1:
        selected_game_idx = st.selectbox(
            "Select game to review",
            options=list(range(len(parsed_games))),
            format_func=lambda idx: parsed_games[idx].metadata.selector_label,
        )
    else:
        selected_game_idx = 0

    selected_game = parsed_games[selected_game_idx]
    meta = selected_game.metadata

    st.subheader("2. Game Metadata")
    meta_cols = st.columns(5)
    meta_items = [
        ("White", meta.white),
        ("Black", meta.black),
        ("Result", meta.result),
        ("Date", meta.date),
        ("Opening", meta.opening),
    ]
    for col, (label, val) in zip(meta_cols, meta_items):
        with col:
            safe_val = html.escape(val)
            st.markdown(
                f"""
                <div class="bl-card">
                    <div class="bl-card-label">{label}</div>
                    <div style="font-size:1.0rem; font-weight:600; color:#f0f6fc;">{safe_val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if meta.parse_warnings:
        st.warning(
            "PGN parser reported minor formatting warning(s): "
            + "; ".join(meta.parse_warnings[:3])
        )

    if meta.total_plies == 0:
        st.info("This game contains 0 moves. Select another game or upload a PGN with moves.")
        return

    # --- Run Analysis (with session-state caching) ---
    pgn_hash = hashlib.sha256(pgn_text.encode("utf-8")).hexdigest()[:16]
    cache_key = f"{pgn_hash}:{meta.index}:{depth}:{max_plies}:{discovery.path or ''}"

    analyze_col, status_col = st.columns([1.2, 2.8], vertical_alignment="center")
    with analyze_col:
        run_clicked = st.button(
            "Analyze Game with Stockfish",
            type="primary",
            use_container_width=True,
            disabled=not discovery.is_available,
        )
    with status_col:
        plies_planned = min(meta.total_plies, max_plies)
        if cache_key in st.session_state.analysis_cache:
            st.caption(
                f"Cached analysis ready ({plies_planned} plies at depth {depth}). "
                "Explore mistakes below without re-running Stockfish."
            )
        elif discovery.is_available:
            st.caption(
                f"Ready to analyze {plies_planned} of {meta.total_plies} plies at depth {depth}."
            )
        else:
            st.caption("Configure a valid Stockfish executable to run analysis.")

    if run_clicked:
        if not discovery.is_available or discovery.path is None:
            st.error("Stockfish executable is not configured.")
            return

        progress_bar = st.progress(0.0, text="Starting Stockfish...")
        try:
            def _on_progress(current_ply: int, total_plies: int, move_label: str) -> None:
                fraction = min(1.0, current_ply / max(1, total_plies))
                progress_bar.progress(
                    fraction,
                    text=f"Analyzing ply {current_ply}/{total_plies}: {move_label}",
                )

            result = analyze_game(
                game=selected_game.game,
                metadata=meta,
                engine_path=discovery.path,
                depth=depth,
                max_plies=max_plies,
                progress_callback=_on_progress,
            )
            progress_bar.empty()
            st.session_state.analysis_cache[cache_key] = result
            st.session_state.active_cache_key = cache_key
            st.session_state[f"explorer_select_{cache_key}"] = 0
        except (EngineNotFoundError, EngineAnalysisError, ValueError) as exc:
            progress_bar.empty()
            st.error(f"Analysis failed: {exc}")
            return

    cached_result: Optional[GameAnalysisResult] = st.session_state.analysis_cache.get(
        cache_key
    )
    if cached_result is None:
        return

    # --- Analysis Dashboard ---
    st.divider()
    st.subheader("3. Analysis Summary")
    _render_summary_cards(cached_result)

    mistakes = cached_result.significant_mistakes
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    st.subheader("4. Significant Mistakes")

    if not mistakes:
        st.success(
            "No inaccuracies, mistakes, or blunders were identified within the analyzed plies!"
        )
        with st.expander("View all analyzed moves"):
            all_df = _build_mistakes_dataframe(cached_result.moves)
            st.dataframe(all_df, use_container_width=True, hide_index=True)
        return

    mistakes_df = _build_mistakes_dataframe(mistakes)
    table_event = st.dataframe(
        mistakes_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"mistakes_table_{cache_key}",
    )

    # Sync row click from the mistake table to the Mistake Explorer
    selected_rows = table_event.selection.rows if table_event and table_event.selection else []
    if selected_rows:
        clicked_idx = selected_rows[0]
        last_clicked_key = f"last_table_click_{cache_key}"
        if st.session_state.get(last_clicked_key) != clicked_idx:
            st.session_state[last_clicked_key] = clicked_idx
            st.session_state[f"explorer_select_{cache_key}"] = clicked_idx

    st.divider()
    _render_mistake_explorer(mistakes, cache_key=cache_key)


if __name__ == "__main__":
    main()
