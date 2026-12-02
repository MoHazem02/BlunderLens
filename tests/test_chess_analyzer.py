"""Unit tests for BlunderLens PGN parsing, classification, and analysis helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import chess
import chess.engine
import pytest

from chess_analyzer import (
    CLASSIFICATION_BLUNDER,
    CLASSIFICATION_GOOD,
    CLASSIFICATION_INACCURACY,
    CLASSIFICATION_MISTAKE,
    EngineAnalysisError,
    GameMetadata,
    MoveAnalysis,
    PGNParseError,
    analyze_game,
    classify_centipawn_loss,
    decode_pgn_bytes,
    discover_stockfish,
    evaluate_move_quality,
    format_score,
    parse_pgn_games,
    render_mistake_board_svg,
    summarize_analysis,
)

SINGLE_GAME_PGN = """[Event "Test Match"]
[Site "Local"]
[Date "2024.06.01"]
[Round "1"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[ECO "C50"]
[Opening "Italian Game"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 1-0
"""

MULTI_GAME_PGN = """[Event "Game One"]
[White "Player 1"]
[Black "Player 2"]
[Date "2024.01.01"]
[Result "1-0"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0

[Event "Game Two"]
[White "Player 3"]
[Black "Player 4"]
[Date "2024.01.02"]
[Result "0-1"]
[Opening "Fool's Mate"]

1. f3 e5 2. g4 Qh4# 0-1
"""


class TestClassificationThresholds:
    @pytest.mark.parametrize(
        ("loss", "expected"),
        [
            (-15, CLASSIFICATION_GOOD),
            (0, CLASSIFICATION_GOOD),
            (49, CLASSIFICATION_GOOD),
            (50, CLASSIFICATION_INACCURACY),
            (99, CLASSIFICATION_INACCURACY),
            (100, CLASSIFICATION_MISTAKE),
            (199, CLASSIFICATION_MISTAKE),
            (200, CLASSIFICATION_BLUNDER),
            (650, CLASSIFICATION_BLUNDER),
        ],
    )
    def test_classify_centipawn_loss_boundaries(self, loss: int, expected: str) -> None:
        assert classify_centipawn_loss(loss) == expected


class TestEvaluateMoveQuality:
    def test_numeric_centipawn_loss(self) -> None:
        cp_loss, label, display, is_mate, _ = evaluate_move_quality(
            best_score=chess.engine.Cp(130),
            played_score=chess.engine.Cp(40),
            played_uci="e2e3",
            best_uci="e2e4",
        )
        assert cp_loss == 90
        assert label == CLASSIFICATION_INACCURACY
        assert display == "90 cp"
        assert is_mate is False

    def test_negative_loss_clamped_to_zero(self) -> None:
        cp_loss, label, display, is_mate, _ = evaluate_move_quality(
            best_score=chess.engine.Cp(25),
            played_score=chess.engine.Cp(40),
            played_uci="g1f3",
            best_uci="e2e4",
        )
        assert cp_loss == 0
        assert label == CLASSIFICATION_GOOD
        assert display == "0 cp"
        assert is_mate is False

    def test_matching_best_uci_never_flagged_due_to_search_variance(self) -> None:
        cp_loss, label, display, is_mate, severity = evaluate_move_quality(
            best_score=chess.engine.Cp(650),
            played_score=chess.engine.Cp(520),
            played_uci="c2c1q",
            best_uci="c2c1q",
        )
        assert cp_loss == 0
        assert label == CLASSIFICATION_GOOD
        assert display == "0 cp"
        assert is_mate is False
        assert severity == 0

    def test_playing_best_mate_move_is_good(self) -> None:
        cp_loss, label, display, is_mate, _ = evaluate_move_quality(
            best_score=chess.engine.Mate(2),
            played_score=chess.engine.Mate(2),
            played_uci="d1h5",
            best_uci="d1h5",
        )
        assert cp_loss is None
        assert label == CLASSIFICATION_GOOD
        assert display == "0 cp"
        assert is_mate is True

    def test_missing_forced_mate_to_equal_position_is_blunder(self) -> None:
        cp_loss, label, display, is_mate, _ = evaluate_move_quality(
            best_score=chess.engine.Mate(3),
            played_score=chess.engine.Cp(20),
            played_uci="a2a3",
            best_uci="d1h5",
        )
        assert cp_loss is None
        assert label == CLASSIFICATION_BLUNDER
        assert display == "Missed mate"
        assert is_mate is True

    def test_missing_forced_mate_while_still_winning_is_mistake(self) -> None:
        cp_loss, label, display, is_mate, _ = evaluate_move_quality(
            best_score=chess.engine.Mate(2),
            played_score=chess.engine.Cp(520),
            played_uci="b1c3",
            best_uci="d1h5",
        )
        assert cp_loss is None
        assert label == CLASSIFICATION_MISTAKE
        assert display == "Missed mate"
        assert is_mate is True

    def test_allowing_forced_mate_is_blunder(self) -> None:
        cp_loss, label, display, is_mate, _ = evaluate_move_quality(
            best_score=chess.engine.Cp(-40),
            played_score=chess.engine.Mate(-1),
            played_uci="g2g4",
            best_uci="e2e4",
        )
        assert cp_loss is None
        assert label == CLASSIFICATION_BLUNDER
        assert display == "Allowed mate"
        assert is_mate is True

    def test_mate_given_score_handling(self) -> None:
        pov = chess.engine.PovScore(chess.engine.MateGiven, chess.WHITE)
        assert format_score(pov.pov(chess.WHITE)) == "Mate"
        assert format_score(pov.pov(chess.BLACK)) == "Mated"


class TestFormatScore:
    def test_format_centipawns_and_mates(self) -> None:
        assert format_score(chess.engine.Cp(145)) == "+1.45"
        assert format_score(chess.engine.Cp(-80)) == "-0.80"
        assert format_score(chess.engine.Mate(4)) == "+M4"
        assert format_score(chess.engine.Mate(-3)) == "-M3"


class TestPGNParsing:
    def test_parse_single_game_metadata(self) -> None:
        games = parse_pgn_games(SINGLE_GAME_PGN)
        assert len(games) == 1
        meta = games[0].metadata
        assert meta.white == "Alice"
        assert meta.black == "Bob"
        assert meta.result == "1-0"
        assert meta.date == "2024.06.01"
        assert meta.opening == "C50 — Italian Game"
        assert meta.total_plies == 5

    def test_parse_multi_game_pgn(self) -> None:
        games = parse_pgn_games(MULTI_GAME_PGN)
        assert len(games) == 2
        assert games[0].metadata.white == "Player 1"
        assert games[1].metadata.opening == "Fool's Mate"
        assert games[1].metadata.total_plies == 4

    def test_parse_empty_game_with_headers(self) -> None:
        pgn = '[Event "Empty"]\n[White "A"]\n[Black "B"]\n[Result "*"]\n\n*\n'
        games = parse_pgn_games(pgn)
        assert len(games) == 1
        assert games[0].metadata.total_plies == 0

    def test_reject_non_pgn_text(self) -> None:
        with pytest.raises(PGNParseError):
            parse_pgn_games("This is definitely not a PGN chess file.")

    def test_decode_pgn_bytes_validation(self) -> None:
        with pytest.raises(PGNParseError, match="empty"):
            decode_pgn_bytes(b"")
        with pytest.raises(PGNParseError, match="size limit"):
            decode_pgn_bytes(b"a" * 100, max_bytes=50)
        assert "Alice" in decode_pgn_bytes(SINGLE_GAME_PGN.encode("utf-8"))


class TestSummaryAndBoardRendering:
    def test_summary_and_mistake_sorting(self) -> None:
        m1 = MoveAnalysis(
            ply=1,
            move_number=1,
            player="White",
            played_san="e4",
            best_san="e4",
            centipawn_loss=0,
            classification=CLASSIFICATION_GOOD,
            fen_before=chess.STARTING_FEN,
            played_uci="e2e4",
            best_uci="e2e4",
            best_eval_str="+0.25",
            played_eval_str="+0.25",
            loss_display="0 cp",
            is_mate_involved=False,
            severity_rank=0,
        )
        m2 = MoveAnalysis(
            ply=4,
            move_number=2,
            player="Black",
            played_san="a6",
            best_san="Nc6",
            centipawn_loss=120,
            classification=CLASSIFICATION_MISTAKE,
            fen_before=chess.STARTING_FEN,
            played_uci="a7a6",
            best_uci="b8c6",
            best_eval_str="+0.10",
            played_eval_str="-1.10",
            loss_display="120 cp",
            is_mate_involved=False,
            severity_rank=120,
        )
        m3 = MoveAnalysis(
            ply=6,
            move_number=3,
            player="Black",
            played_san="g5",
            best_san="Nf6",
            centipawn_loss=310,
            classification=CLASSIFICATION_BLUNDER,
            fen_before=chess.STARTING_FEN,
            played_uci="g7g5",
            best_uci="g8f6",
            best_eval_str="+0.00",
            played_eval_str="-3.10",
            loss_display="310 cp",
            is_mate_involved=False,
            severity_rank=310,
        )

        summary = summarize_analysis([m1, m2, m3])
        assert summary.moves_analyzed == 3
        assert summary.inaccuracies == 0
        assert summary.mistakes == 1
        assert summary.blunders == 1
        assert summary.biggest_centipawn_loss == 310

        svg = render_mistake_board_svg(m3)
        assert "<svg" in svg
        assert "</svg>" in svg


class TestEngineDiscoveryAndAnalysis:
    def test_discover_stockfish_via_env_var(self, tmp_path, monkeypatch) -> None:
        fake_exe = tmp_path / "stockfish.exe"
        fake_exe.write_text("stub", encoding="utf-8")
        monkeypatch.setenv("STOCKFISH_PATH", str(fake_exe))

        result = discover_stockfish()
        assert result.is_available is True
        assert result.source == "STOCKFISH_PATH"
        assert result.path == str(fake_exe.resolve())

    def test_discover_stockfish_missing_sidebar_path(self) -> None:
        result = discover_stockfish(r"Z:\nonexistent\stockfish.exe")
        assert result.is_available is False
        assert result.source == "Sidebar configuration"

    def test_analyze_game_uses_pov_and_closes_engine(self) -> None:
        games = parse_pgn_games(SINGLE_GAME_PGN)
        parsed = games[0]

        mock_engine = MagicMock()
        # Two moves analyzed (max_plies=2): White 1. e4, Black 1... e5
        # For White (ply 1): best e2e4 (+30 cp White), played e2e4 (+30 cp White) -> loss 0
        # For Black (ply 2): best c7c5 (-20 cp White = +20 cp Black), played e7e5 (-140 cp White = +140 cp White -> -140 cp Black)
        # Wait: let's make White ahead by +140 cp after Black's mistake, so Black's PovScore is -140 cp vs -20 cp -> loss = 120 cp!
        mock_engine.analyse.side_effect = [
            # Ply 1 (White): unrestricted, then restricted
            {
                "pv": [chess.Move.from_uci("e2e4")],
                "score": chess.engine.PovScore(chess.engine.Cp(30), chess.WHITE),
            },
            {
                "score": chess.engine.PovScore(chess.engine.Cp(30), chess.WHITE),
            },
            # Ply 2 (Black): unrestricted (Black eval +20 -> White -20), then restricted (Black eval -100 -> White +100)
            {
                "pv": [chess.Move.from_uci("c7c5")],
                "score": chess.engine.PovScore(chess.engine.Cp(-20), chess.WHITE),
            },
            {
                "score": chess.engine.PovScore(chess.engine.Cp(100), chess.WHITE),
            },
        ]

        progress_updates: list[tuple[int, int, str]] = []

        with patch("chess.engine.SimpleEngine.popen_uci", return_value=mock_engine):
            result = analyze_game(
                game=parsed.game,
                metadata=parsed.metadata,
                engine_path="stockfish",
                depth=8,
                max_plies=2,
                progress_callback=lambda cur, tot, lbl: progress_updates.append((cur, tot, lbl)),
            )

        mock_engine.quit.assert_called_once()
        assert len(result.moves) == 2
        assert len(progress_updates) == 2

        # Verify Black's loss was evaluated from Black's perspective: (+20) - (-100) = 120 cp
        black_move = result.moves[1]
        assert black_move.player == "Black"
        assert black_move.centipawn_loss == 120
        assert black_move.classification == CLASSIFICATION_MISTAKE
        assert black_move.best_san == "c5"
        assert black_move.played_san == "e5"

    def test_analyze_game_quits_engine_on_failure(self) -> None:
        games = parse_pgn_games(SINGLE_GAME_PGN)
        parsed = games[0]

        mock_engine = MagicMock()
        mock_engine.analyse.side_effect = chess.engine.EngineTerminatedError("crashed")

        with patch("chess.engine.SimpleEngine.popen_uci", return_value=mock_engine):
            with pytest.raises(EngineAnalysisError):
                analyze_game(
                    game=parsed.game,
                    metadata=parsed.metadata,
                    engine_path="stockfish",
                    depth=8,
                    max_plies=5,
                )

        mock_engine.quit.assert_called_once()

    def test_analyze_empty_game_does_not_spawn_engine(self) -> None:
        pgn = '[Event "Empty"]\n[White "A"]\n[Black "B"]\n[Result "*"]\n\n*\n'
        parsed = parse_pgn_games(pgn)[0]

        with patch("chess.engine.SimpleEngine.popen_uci") as popen_mock:
            result = analyze_game(
                game=parsed.game,
                metadata=parsed.metadata,
                engine_path="stockfish",
            )

        popen_mock.assert_not_called()
        assert result.moves == []
        assert result.summary.moves_analyzed == 0

    def test_open_uci_engine_restores_selector_policy_on_windows(
        self, monkeypatch
    ) -> None:
        import asyncio
        import sys
        from chess_analyzer import _open_uci_engine

        if sys.platform != "win32":
            pytest.skip("Windows-specific event loop policy test")

        selector_policy = asyncio.WindowsSelectorEventLoopPolicy()
        monkeypatch.setattr(asyncio, "get_event_loop_policy", lambda: selector_policy)
        recorded_policies: list[type] = []

        def fake_set_policy(policy) -> None:
            recorded_policies.append(type(policy))

        monkeypatch.setattr(asyncio, "set_event_loop_policy", fake_set_policy)
        mock_engine = MagicMock()

        with patch("chess.engine.SimpleEngine.popen_uci", return_value=mock_engine):
            engine = _open_uci_engine("stockfish.exe")

        assert engine is mock_engine
        assert recorded_policies == [
            type(chess.engine.EventLoopPolicy()),
            asyncio.WindowsSelectorEventLoopPolicy,
        ]
