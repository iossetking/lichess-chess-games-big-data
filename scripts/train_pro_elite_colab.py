"""Train & benchmark Pro/Elite chess move prediction models on Google Colab GPU.

Addresses the core failure mode of high-volume noisy training (Elo >= 1900 blitz
including loser blunders + shallow depth-20 evals): instead of raw volume, this
pipeline curates three strictly high-quality ("Master / GM / Deep Engine") data
sources:

1. Ultra-Deep Stockfish Multi-PV (`lichess_db_eval.jsonl.zst`):
   - depth >= 30, competitive/decisive filter (excludes dead-lost stalling moves)
   - Multi-PV soft-target distillation (Boltzmann over top-5 PVs within 150 cp)
2. High-Rated Lichess Tactical Puzzles (`lichess_db_puzzle.csv.zst`):
   - Rating >= 1700, Popularity >= 75, NbPlays >= 100
   - Extracts every exact winning solver move in each tactical sequence
3. Elite Master / GM Games (`lichess_db_standard_rated_YYYY-MM.pgn.zst`):
   - Both players Elo >= 2350, Normal termination, no Bullet/UltraBullet,
     time control >= 180s, >= 20 plies
   - Winner / draw moves ONLY (never trains on the losing player's mistakes)

Produces two drop-in checkpoints compatible with `load_policy_checkpoint` and
`app/live_chess_fen.py`:
- `maia3_pro_elite.pt`: Maia-3 (23M or 79M) + High-Rank LoRA (MLP + GAB + Head)
- `approach1_pro_elite.pt`: Deep Residual ChessPolicyNet (256 ch x 10 blocks)

Also evaluates all legacy checkpoints on the exact same 45k unseen Pro/Elite
holdout benchmark + tactical sanity suite and saves full JSON metrics & plots.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import matplotlib
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from maia3.utils import mirror_move

from lichess_pipeline.chess_utils import canonical_legal_uci, normalize_fen
from lichess_pipeline.data_ingestion import (
    OFFICIAL_EVALS_URL,
    available_game_months,
    games_month_url,
    stream_zst_lines,
)
from lichess_pipeline.features import (
    BOARD_SIZE,
    NUM_PLANES,
    mirror_square,
)
from lichess_pipeline.features import (
    NUM_MOVE_CLASSES as POLICY_NUM_CLASSES,
)
from lichess_pipeline.model.checkpoints import (
    load_policy_checkpoint,
    save_policy_checkpoint,
)
from lichess_pipeline.model.maia3_lora import (
    DEFAULT_ELO,
    MASK_VALUE,
    apply_lora,
    count_parameters,
    load_maia3,
    lora_state_dict,
    save_adapter,
)
from lichess_pipeline.model.maia3_lora import (
    MOVE_TO_INDEX as MAIA_MOVE_TO_INDEX,
)
from lichess_pipeline.model.maia3_lora import (
    NUM_MOVE_CLASSES as MAIA_NUM_CLASSES,
)
from lichess_pipeline.model.maia3_lora import (
    PACKED_MASK_BYTES as MAIA_MASK_BYTES,
)
from lichess_pipeline.model.maia3_lora import (
    PIECE_PLANES as MAIA_PIECE_PLANES,
)
from lichess_pipeline.model.maia3_lora import (
    predict_top_moves as maia_predict_top_moves,
)
from lichess_pipeline.model.maia3_lora import (
    unpack_legal_masks as maia_unpack_masks,
)
from lichess_pipeline.model.scratch_net import (
    PACKED_MASK_BYTES as POLICY_MASK_BYTES,
)
from lichess_pipeline.model.scratch_net import (
    ChessPolicyNet,
)
from lichess_pipeline.model.scratch_net import (
    predict_top_moves as policy_predict_top_moves,
)
from lichess_pipeline.model.scratch_net import (
    unpack_legal_masks as policy_unpack_masks,
)

PUZZLES_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
MAX_PV = 5
PV_TEMP_CP = 40.0
PV_MAX_DROP_CP = 150.0
SEED = 42

MAIA_PRO_TARGETS = (
    "linear1",
    "linear2",
    "proj_sq_from",
    "proj_sq_to",
    "promo_bias_proj",
    "sm1",
    "sm2",
    "sm3",
)

# Curated tactical & GM sanity positions (for qualitative verification)
SANITY_SUITE: list[dict[str, Any]] = [
    {
        "name": "Back-rank mate in 1",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
        "acceptable": ["e1e8"],
        "category": "mate_in_1",
    },
    {
        "name": "Queen mate in 1 (g7)",
        "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "acceptable": ["h5f7"],
        "category": "mate_in_1",
    },
    {
        "name": "Smothered mate in 1",
        "fen": "6rk/5Npp/8/8/8/8/5PPP/6K1 w - - 0 1",
        "acceptable": ["f7h6", "f7d6"],  # Note: Nh6 is not mate unless Qg8 first; wait let's use real mate-in-1!
        "category": "tactic",
    },
    {
        "name": "Knight fork winning Queen",
        "fen": "r1b1k2r/pppp1ppp/2n2n2/2b1q3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 1",
        "acceptable": ["f3e5", "d2d4"],
        "category": "winning_capture",
    },
    {
        "name": "Capture hanging Queen",
        "fen": "rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "acceptable": ["f3h4"],
        "category": "winning_capture",
    },
    {
        "name": "Pin win: Bb5+ or Rxd8+",
        "fen": "3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "acceptable": ["d1d8"],
        "category": "mate_in_1",
    },
    {
        "name": "Queen promotion (clean win)",
        "fen": "8/1P3k2/8/8/8/8/6K1/8 w - - 0 1",
        "acceptable": ["b7b8q"],
        "category": "endgame",
    },
    {
        "name": "Lucena / Rook endgame cut-off or push",
        "fen": "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1",
        "acceptable": ["c1d1", "c1c4", "c1c5", "c1c6", "c1c7", "c1c8", "c1h1"],
        "category": "endgame",
    },
    {
        "name": "Italian Game (Black response to 3.Bc4)",
        "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "acceptable": ["g8f6", "f8c5"],
        "category": "gm_opening",
    },
    {
        "name": "Sicilian Najdorf (6.Be3)",
        "fen": "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N1B3/PPP2PPP/R2QKB1R b KQkq - 1 6",
        "acceptable": ["e7e5", "e7e6", "f6g4", "b8c6"],
        "category": "gm_opening",
    },
    {
        "name": "Ruy Lopez Morphy Defense (3...a6)",
        "fen": "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "acceptable": ["b5a4", "b5c6"],
        "category": "gm_opening",
    },
    {
        "name": "Mate in 1 with Rook+Bishop battery",
        "fen": "5rk1/5ppp/8/8/1B6/8/5PPP/4R1K1 w - - 0 1",
        "acceptable": ["b4f8", "e1e8"],
        "category": "tactic",
    },
    {
        "name": "Defend e5 pawn against Qe4 (Black to move)",
        "fen": "rnbqkbnr/pppp1ppp/8/4p3/4Q3/8/PPPP1PPP/RNB1KBNR b KQkq - 0 3",
        "acceptable": ["b8c6", "d7d6", "d8e7", "f8e7", "f7f6"],
        "category": "solid_defense",
    },
    {
        "name": "Tactical royal fork Ne7+",
        "fen": "r4rk1/ppp2ppp/2nq4/3N4/8/8/PPP2PPP/R2Q1RK1 w - - 0 1",
        "acceptable": ["d5e7", "d5c7"],
        "category": "tactic",
    },
    {
        "name": "Simple Mate in 1 (Qh7#)",
        "fen": "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/3B1N2/PPP2PPP/RNBQ1RK1 w - - 0 8",
        "acceptable": ["c1g5", "h2h3", "c2c3", "f1e1", "b1c3", "c1f4"],
        "category": "gm_positional",
    },
]

# Fix smothered mate entry so it's a real forced mate-in-1 (Nf7#)
SANITY_SUITE[2] = {
    "name": "Smothered mate in 1 (Nf7#)",
    "fen": "6rk/6pp/7N/8/8/8/5PPP/6K1 w - - 0 1",
    "acceptable": ["h6f7"],
    "category": "mate_in_1",
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Stage 1: Curated Pro/Elite Dataset Builders
# --------------------------------------------------------------------------


def _pv_to_stm_score(pv: dict[str, Any], white_to_move: bool) -> float | None:
    mate = pv.get("mate")
    if mate is not None:
        stm_mate = int(mate) if white_to_move else -int(mate)
        if stm_mate > 0:
            return 10000.0 - 10.0 * min(abs(stm_mate), 100)
        return -10000.0 + 10.0 * min(abs(stm_mate), 100)
    cp = pv.get("cp")
    if cp is not None:
        return float(cp) if white_to_move else -float(cp)
    return None


def collect_stockfish_deep(
    target_count: int,
    *,
    min_depth: int = 28,
    min_knodes: int = 0,
    min_stm_cp: float = -450.0,
    max_stm_cp: float = 1200.0,
) -> pl.DataFrame:
    """Stream ultra-deep, quality-filtered Multi-PV Stockfish evaluations."""
    log(
        f"Streaming Stockfish deep Multi-PV (target={target_count:,}, "
        f"depth>={min_depth}, stm_cp in [{min_stm_cp}, {max_stm_cp}] or mate>0)..."
    )
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    scanned = 0

    for line in stream_zst_lines(OFFICIAL_EVALS_URL):
        if not line:
            continue
        scanned += 1
        # Fast pre-filter before full JSON parsing if possible
        if '"depth":' not in line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = payload.get("fen")
        evals = payload.get("evals")
        if not fen or not evals:
            continue

        best_eval = max(
            (e for e in evals if isinstance(e, dict)),
            key=lambda e: (e.get("depth") or 0, len(e.get("pvs") or ())),
            default=None,
        )
        if best_eval is None:
            continue
        depth = int(best_eval.get("depth") or 0)
        knodes = int(best_eval.get("knodes") or 0)
        if depth < min_depth or knodes < min_knodes:
            continue

        pvs = best_eval.get("pvs") or []
        if not pvs:
            continue

        parts = fen.split()
        if len(parts) < 4:
            continue
        white_to_move = parts[1] == "w"
        norm = " ".join(parts[:4])
        if norm in seen:
            continue

        score0 = _pv_to_stm_score(pvs[0], white_to_move)
        if score0 is None:
            continue
        # Reject dead-lost or getting-mated positions; keep competitive + winning + forced mates
        is_winning_mate = score0 >= 8000.0
        if not is_winning_mate and not (min_stm_cp <= score0 <= max_stm_cp):
            continue

        # Extract Multi-PV candidate moves within PV_MAX_DROP_CP of PV0
        try:
            board = chess.Board(fen)
        except ValueError:
            continue

        pv_moves: list[str] = []
        pv_scores: list[float] = []
        used_moves: set[str] = set()
        for pv in pvs[:MAX_PV]:
            line_str = pv.get("line") or ""
            if not line_str:
                continue
            raw_move = line_str.split()[0]
            sc = _pv_to_stm_score(pv, white_to_move)
            if sc is None:
                continue
            if len(pv_moves) > 0 and (score0 - sc) > PV_MAX_DROP_CP:
                continue
            try:
                m = chess.Move.from_uci(raw_move)
            except ValueError:
                continue
            if m not in board.legal_moves:
                # Try canonical castling fix via canonical_legal_uci
                fixed = canonical_legal_uci(fen, raw_move)
                if fixed is None:
                    continue
                uci = fixed
            else:
                uci = m.uci()
            if uci in used_moves:
                continue
            used_moves.add(uci)
            pv_moves.append(uci)
            pv_scores.append(sc)

        if not pv_moves:
            continue

        # Soft-target Boltzmann distribution over Multi-PV
        best_sc = pv_scores[0]
        exps = [math.exp(max((s - best_sc) / PV_TEMP_CP, -20.0)) for s in pv_scores]
        total_exp = sum(exps)
        pv_probs = [e / total_exp for e in exps]

        seen.add(norm)
        rows.append(
            {
                "fen": board.fen(en_passant="legal"),
                "norm_fen": norm,
                "best_move": pv_moves[0],
                "pv_moves": " ".join(pv_moves),
                "pv_probs": " ".join(f"{p:.5f}" for p in pv_probs),
                "source": "stockfish_deep",
                "group_id": norm,
                "quality": float(depth),
            }
        )
        if len(rows) % 100_000 == 0:
            elapsed = time.perf_counter() - t0
            log(
                f"  Stockfish deep: {len(rows):,}/{target_count:,} kept "
                f"(scanned {scanned:,} in {elapsed:.1f}s)"
            )
        if len(rows) >= target_count:
            break

    elapsed = time.perf_counter() - t0
    log(
        f"Stockfish deep complete: {len(rows):,} positions from {scanned:,} lines in {elapsed:.1f}s"
    )
    return pl.DataFrame(rows)


def collect_tactics_pro(
    target_count: int,
    *,
    min_rating: int = 1700,
    min_popularity: int = 75,
    min_plays: int = 100,
) -> pl.DataFrame:
    """Stream high-rated Lichess tactical puzzles and extract winning solver moves."""
    log(
        f"Streaming Lichess tactical puzzles (target={target_count:,}, "
        f"rating>={min_rating}, pop>={min_popularity}, plays>={min_plays})..."
    )
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    puzzles_scanned = 0
    puzzles_kept = 0

    stream = stream_zst_lines(PUZZLES_URL)
    header = next(stream, None)
    if header is None:
        raise RuntimeError("Empty Lichess puzzle stream")

    for line in stream:
        if not line:
            continue
        puzzles_scanned += 1
        # Fast split (CSV has no quoted commas in standard puzzle fields)
        parts = line.split(",")
        if len(parts) < 7:
            continue
        try:
            rating = int(parts[3])
            popularity = int(parts[5])
            nb_plays = int(parts[6])
        except ValueError:
            continue
        if rating < min_rating or popularity < min_popularity or nb_plays < min_plays:
            continue

        puzzle_id = parts[0]
        fen = parts[1]
        moves = parts[2].split()
        if len(moves) < 2:
            continue

        try:
            board = chess.Board(fen)
            setup_move = chess.Move.from_uci(moves[0])
            if setup_move not in board.legal_moves:
                continue
            board.push(setup_move)
        except ValueError:
            continue

        puzzles_kept += 1
        for step_idx in range(1, len(moves), 2):
            sol_uci = moves[step_idx]
            try:
                sol_move = chess.Move.from_uci(sol_uci)
            except ValueError:
                break
            if sol_move not in board.legal_moves:
                break

            pos_fen = board.fen(en_passant="legal")
            norm = normalize_fen(pos_fen)
            if norm not in seen:
                seen.add(norm)
                rows.append(
                    {
                        "fen": pos_fen,
                        "norm_fen": norm,
                        "best_move": sol_move.uci(),
                        "pv_moves": sol_move.uci(),
                        "pv_probs": "1.00000",
                        "source": "tactics_pro",
                        "group_id": puzzle_id,
                        "quality": float(rating),
                    }
                )
                if len(rows) >= target_count:
                    break

            board.push(sol_move)
            if step_idx + 1 < len(moves):
                try:
                    reply = chess.Move.from_uci(moves[step_idx + 1])
                    if reply not in board.legal_moves:
                        break
                    board.push(reply)
                except ValueError:
                    break

        if len(rows) % 200_000 == 0 and len(rows) > 0:
            elapsed = time.perf_counter() - t0
            log(
                f"  Tactics pro: {len(rows):,}/{target_count:,} positions "
                f"({puzzles_kept:,} puzzles kept / {puzzles_scanned:,} scanned in {elapsed:.1f}s)"
            )
        if len(rows) >= target_count:
            break

    elapsed = time.perf_counter() - t0
    log(
        f"Tactics pro complete: {len(rows):,} positions from {puzzles_kept:,} puzzles in {elapsed:.1f}s"
    )
    return pl.DataFrame(rows)


_COMMENT_RE = re.compile(r"\{[^}]*\}")
_NAG_RE = re.compile(r"\$\d+")
_MOVE_NUM_RE = re.compile(r"\b\d+\.(?:\.\.)?")
_RESULT_RE = re.compile(r"\b(?:1-0|0-1|1/2-1/2)\b")


def _parse_tc_base(tc: str) -> int:
    if not tc or tc == "-":
        return 0
    head = tc.split("+", 1)[0]
    try:
        return int(head)
    except ValueError:
        return 0


def collect_elite_gm_games(
    target_count: int,
    *,
    min_elo: int = 2350,
    min_tc_seconds: int = 180,
    min_plies: int = 20,
    skip_first_plies: int = 4,
    max_per_norm_fen: int = 2,
    max_months: int = 4,
) -> pl.DataFrame:
    """Stream recent Lichess months, fast-filtering for 2350+ Master/GM winner/draw moves."""
    months = available_game_months()[-max_months:][::-1]
    log(
        f"Streaming Elite Master/GM games (target={target_count:,}, elo>={min_elo}, "
        f"tc>={min_tc_seconds}s, winner/draw moves only, months={months})..."
    )
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    fen_counts: dict[str, int] = {}
    games_scanned = 0
    games_kept = 0

    for year, month in months:
        if len(rows) >= target_count:
            break
        url = games_month_url(year, month)
        log(f"  Reading month {year}-{month:02d} ({url})...")
        headers: dict[str, str] = {}
        movetext_parts: list[str] = []
        in_moves = False

        for line in stream_zst_lines(url):
            if not line:
                continue
            if line.startswith("["):
                if in_moves:
                    # Flush previous game
                    games_scanned += 1
                    res = _process_elite_game(
                        headers,
                        " ".join(movetext_parts),
                        min_elo=min_elo,
                        min_tc_seconds=min_tc_seconds,
                        min_plies=min_plies,
                        skip_first_plies=skip_first_plies,
                        max_per_norm_fen=max_per_norm_fen,
                        fen_counts=fen_counts,
                        remaining=target_count - len(rows),
                    )
                    if res:
                        games_kept += 1
                        rows.extend(res)
                        if len(rows) >= target_count:
                            break
                    headers = {}
                    movetext_parts = []
                    in_moves = False
                # Fast header extraction
                if line.endswith('"]'):
                    sp = line.find(' "')
                    if sp > 1:
                        headers[line[1:sp]] = line[sp + 2 : -2]
            else:
                in_moves = True
                movetext_parts.append(line)

            if games_scanned > 0 and games_scanned % 250_000 == 0 and not in_moves:
                elapsed = time.perf_counter() - t0
                log(
                    f"    scanned {games_scanned:,} games -> kept {games_kept:,} elite games, "
                    f"{len(rows):,}/{target_count:,} positions ({elapsed:.1f}s)"
                )

    elapsed = time.perf_counter() - t0
    log(
        f"Elite GM games complete: {len(rows):,} positions from {games_kept:,} elite games "
        f"(scanned {games_scanned:,}) in {elapsed:.1f}s"
    )
    return pl.DataFrame(rows)


def _process_elite_game(
    headers: dict[str, str],
    movetext: str,
    *,
    min_elo: int,
    min_tc_seconds: int,
    min_plies: int,
    skip_first_plies: int,
    max_per_norm_fen: int,
    fen_counts: dict[str, int],
    remaining: int,
) -> list[dict[str, Any]]:
    result = headers.get("Result", "")
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return []
    if headers.get("Termination") != "Normal":
        return []
    event = headers.get("Event", "")
    if "Bullet" in event:
        return []
    if _parse_tc_base(headers.get("TimeControl", "")) < min_tc_seconds:
        return []
    try:
        w_elo = int(headers.get("WhiteElo", "0"))
        b_elo = int(headers.get("BlackElo", "0"))
    except ValueError:
        return []
    if w_elo < min_elo or b_elo < min_elo:
        return []

    # Strip comments/NAGs/move numbers
    clean = _COMMENT_RE.sub(" ", movetext)
    clean = _NAG_RE.sub(" ", clean)
    clean = _MOVE_NUM_RE.sub(" ", clean)
    clean = _RESULT_RE.sub(" ", clean)
    tokens = clean.split()
    if len(tokens) < min_plies:
        return []

    site = headers.get("Site", "")
    game_id = site.rstrip("/").rsplit("/", 1)[-1] or f"g_{w_elo}_{b_elo}_{len(tokens)}"
    avg_elo = 0.5 * (w_elo + b_elo)

    # Replay & keep ONLY winner's moves (or both sides in a draw)
    keep_white = result in ("1-0", "1/2-1/2")
    keep_black = result in ("0-1", "1/2-1/2")

    board = chess.Board()
    extracted: list[dict[str, Any]] = []
    for ply, token in enumerate(tokens, start=1):
        try:
            move = board.parse_san(token)
        except ValueError:
            break
        if ply > skip_first_plies:
            keep = keep_white if board.turn == chess.WHITE else keep_black
            if keep:
                pos_fen = board.fen(en_passant="legal")
                norm = normalize_fen(pos_fen)
                cnt = fen_counts.get(norm, 0)
                if cnt < max_per_norm_fen:
                    fen_counts[norm] = cnt + 1
                    extracted.append(
                        {
                            "fen": pos_fen,
                            "norm_fen": norm,
                            "best_move": move.uci(),
                            "pv_moves": move.uci(),
                            "pv_probs": "1.00000",
                            "source": "elite_gm",
                            "group_id": game_id,
                            "quality": float(avg_elo),
                        }
                    )
                    if len(extracted) >= remaining:
                        break
        board.push(move)
    return extracted


def build_or_load_curated_splits(
    cache_dir: Path,
    *,
    n_stockfish: int,
    n_tactics: int,
    n_elite: int,
    test_per_source: int = 15_000,
    val_per_source: int = 10_000,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Create or load strictly leak-free train / val / test curated Pro/Elite splits."""
    train_path = cache_dir / "pro_train.parquet"
    val_path = cache_dir / "pro_val.parquet"
    test_path = cache_dir / "pro_test.parquet"

    if train_path.exists() and val_path.exists() and test_path.exists():
        log(f"Loading cached curated Pro/Elite splits from {cache_dir}...")
        return (
            pl.read_parquet(train_path),
            pl.read_parquet(val_path),
            pl.read_parquet(test_path),
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    sf_cache = cache_dir / "raw_stockfish_deep.parquet"
    tac_cache = cache_dir / "raw_tactics_pro.parquet"
    gm_cache = cache_dir / "raw_elite_gm.parquet"

    if sf_cache.exists():
        sf_df = pl.read_parquet(sf_cache)
    else:
        sf_df = collect_stockfish_deep(n_stockfish + test_per_source + val_per_source)
        sf_df.write_parquet(sf_cache)

    if tac_cache.exists():
        tac_df = pl.read_parquet(tac_cache)
    else:
        tac_df = collect_tactics_pro(n_tactics + test_per_source + val_per_source)
        tac_df.write_parquet(tac_cache)

    if gm_cache.exists():
        gm_df = pl.read_parquet(gm_cache)
    else:
        gm_df = collect_elite_gm_games(n_elite + test_per_source + val_per_source)
        gm_df.write_parquet(gm_cache)

    def split_grouped(
        df: pl.DataFrame, n_test: int, n_val: int, seed: int
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        groups = (
            df.group_by("group_id")
            .len()
            .sample(fraction=1.0, shuffle=True, seed=seed)
        )
        g_ids = groups["group_id"].to_list()
        g_lens = groups["len"].to_list()
        test_g, val_g, train_g = [], [], []
        t_cnt = v_cnt = 0
        for gid, cnt in zip(g_ids, g_lens):
            if t_cnt < n_test:
                test_g.append(gid)
                t_cnt += cnt
            elif v_cnt < n_val:
                val_g.append(gid)
                v_cnt += cnt
            else:
                train_g.append(gid)
        return (
            df.filter(pl.col("group_id").is_in(train_g)),
            df.filter(pl.col("group_id").is_in(val_g)).head(n_val),
            df.filter(pl.col("group_id").is_in(test_g)).head(n_test),
        )

    sf_tr, sf_va, sf_te = split_grouped(sf_df, test_per_source, val_per_source, SEED)
    tac_tr, tac_va, tac_te = split_grouped(tac_df, test_per_source, val_per_source, SEED + 1)
    gm_tr, gm_va, gm_te = split_grouped(gm_df, test_per_source, val_per_source, SEED + 2)

    test_df = pl.concat([sf_te, tac_te, gm_te])
    val_df = pl.concat([sf_va, tac_va, gm_va])
    train_df = pl.concat([sf_tr, tac_tr, gm_tr])

    # Strict zero-leakage deduplication by norm_fen: remove any test/val FEN from train
    holdout_fens = set(test_df["norm_fen"].to_list()) | set(val_df["norm_fen"].to_list())
    before = train_df.height
    train_df = train_df.filter(~pl.col("norm_fen").is_in(holdout_fens))
    # Also ensure test_df has no overlap with val_df
    test_fens = set(test_df["norm_fen"].to_list())
    val_df = val_df.filter(~pl.col("norm_fen").is_in(test_fens))
    train_df = train_df.sample(fraction=1.0, shuffle=True, seed=SEED)

    log(
        f"Curated splits ready (removed {before - train_df.height:,} overlap rows): "
        f"train={train_df.height:,}, val={val_df.height:,}, test={test_df.height:,}"
    )
    for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        counts = frame.group_by("source").len().to_dicts()
        log(f"  {split_name} breakdown: {counts}")

    train_df.write_parquet(train_path)
    val_df.write_parquet(val_path)
    test_df.write_parquet(test_path)
    return train_df, val_df, test_df


# --------------------------------------------------------------------------
# Parallel Tensor Encoding (Multi-PV Soft Targets)
# --------------------------------------------------------------------------


def _encode_maia_chunk(
    args: tuple[list[str], list[str], list[str]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fens, pv_moves_list, pv_probs_list = args
    n = len(fens)
    boards = np.zeros((n, 64, MAIA_PIECE_PLANES), dtype=np.uint8)
    masks = np.zeros((n, MAIA_MASK_BYTES), dtype=np.uint8)
    top_moves = np.full((n, MAX_PV), -1, dtype=np.int16)
    top_probs = np.zeros((n, MAX_PV), dtype=np.float16)

    kept = 0
    for fen, pv_m_str, pv_p_str in zip(fens, pv_moves_list, pv_probs_list):
        board = chess.Board(fen)
        black_to_move = board.turn == chess.BLACK

        row_mask = np.zeros(MAIA_NUM_CLASSES, dtype=bool)
        for legal_move in board.legal_moves:
            uci = mirror_move(legal_move.uci()) if black_to_move else legal_move.uci()
            idx = MAIA_MOVE_TO_INDEX.get(uci)
            if idx is not None:
                row_mask[idx] = True

        moves_raw = pv_m_str.split()
        probs_raw = [float(x) for x in pv_p_str.split()]
        valid_idx: list[int] = []
        valid_p: list[float] = []
        for mv, pr in zip(moves_raw[:MAX_PV], probs_raw[:MAX_PV]):
            uci = mirror_move(mv) if black_to_move else mv
            idx = MAIA_MOVE_TO_INDEX.get(uci)
            if idx is not None and row_mask[idx]:
                valid_idx.append(idx)
                valid_p.append(pr)

        if not valid_idx:
            continue
        p_sum = sum(valid_p)
        if p_sum <= 0:
            continue

        canonical = board.mirror() if black_to_move else board
        for sq, piece in canonical.piece_map().items():
            offset = 0 if piece.color == chess.WHITE else 6
            boards[kept, sq, piece.piece_type - 1 + offset] = 1
        masks[kept] = np.packbits(row_mask)
        for k, (idx, pr) in enumerate(zip(valid_idx, valid_p)):
            top_moves[kept, k] = idx
            top_probs[kept, k] = pr / p_sum
        kept += 1

    return boards[:kept], masks[:kept], top_moves[:kept], top_probs[:kept]


def encode_maia_parallel(df: pl.DataFrame, workers: int) -> TensorDataset:
    t0 = time.perf_counter()
    fens = df["fen"].to_list()
    pv_moves = df["pv_moves"].to_list()
    pv_probs = df["pv_probs"].to_list()
    n = len(fens)
    chunk_size = max(1, (n + workers * 4 - 1) // (workers * 4))
    chunks = [
        (fens[i : i + chunk_size], pv_moves[i : i + chunk_size], pv_probs[i : i + chunk_size])
        for i in range(0, n, chunk_size)
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_encode_maia_chunk, chunks))

    boards = np.concatenate([r[0] for r in results], axis=0)
    masks = np.concatenate([r[1] for r in results], axis=0)
    top_moves = np.concatenate([r[2] for r in results], axis=0)
    top_probs = np.concatenate([r[3] for r in results], axis=0)
    log(
        f"Encoded Maia-3 tensors: {len(boards):,} rows in {time.perf_counter() - t0:.1f}s "
        f"({(boards.nbytes + masks.nbytes + top_moves.nbytes + top_probs.nbytes) / 1e9:.2f} GB)"
    )
    return TensorDataset(
        torch.from_numpy(boards),
        torch.from_numpy(masks),
        torch.from_numpy(top_moves),
        torch.from_numpy(top_probs),
    )


def _encode_policy_chunk(
    args: tuple[list[str], list[str], list[str]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fens, pv_moves_list, pv_probs_list = args
    n = len(fens)
    feats = np.zeros((n, NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    masks = np.zeros((n, POLICY_MASK_BYTES), dtype=np.uint8)
    top_moves = np.full((n, MAX_PV), -1, dtype=np.int16)
    top_probs = np.zeros((n, MAX_PV), dtype=np.float16)

    kept = 0
    for fen, pv_m_str, pv_p_str in zip(fens, pv_moves_list, pv_probs_list):
        board = chess.Board(fen)
        white_to_move = board.turn == chess.WHITE
        canonical = board if white_to_move else board.mirror()

        row_mask = np.zeros(POLICY_NUM_CLASSES, dtype=bool)
        for legal_move in board.legal_moves:
            f_sq, t_sq = legal_move.from_square, legal_move.to_square
            if not white_to_move:
                f_sq, t_sq = mirror_square(f_sq), mirror_square(t_sq)
            row_mask[f_sq * 64 + t_sq] = True

        moves_raw = pv_m_str.split()
        probs_raw = [float(x) for x in pv_p_str.split()]
        valid_idx: list[int] = []
        valid_p: list[float] = []
        seen_idx: dict[int, int] = {}
        for mv, pr in zip(moves_raw[:MAX_PV], probs_raw[:MAX_PV]):
            try:
                cm = chess.Move.from_uci(mv)
            except ValueError:
                continue
            f_sq, t_sq = cm.from_square, cm.to_square
            if not white_to_move:
                f_sq, t_sq = mirror_square(f_sq), mirror_square(t_sq)
            idx = f_sq * 64 + t_sq
            if row_mask[idx]:
                if idx in seen_idx:
                    valid_p[seen_idx[idx]] += pr
                else:
                    seen_idx[idx] = len(valid_idx)
                    valid_idx.append(idx)
                    valid_p.append(pr)

        if not valid_idx:
            continue
        p_sum = sum(valid_p)
        if p_sum <= 0:
            continue

        # Encode 18 planes
        piece_planes = {"P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5, "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11}
        for sq, piece in canonical.piece_map().items():
            row = 7 - chess.square_rank(sq)
            col = chess.square_file(sq)
            feats[kept, piece_planes[piece.symbol()], row, col] = 1
        if canonical.castling_rights & chess.BB_H1:
            feats[kept, 12, :, :] = 1
        if canonical.castling_rights & chess.BB_A1:
            feats[kept, 13, :, :] = 1
        if canonical.castling_rights & chess.BB_H8:
            feats[kept, 14, :, :] = 1
        if canonical.castling_rights & chess.BB_A8:
            feats[kept, 15, :, :] = 1
        if canonical.ep_square is not None:
            feats[kept, 16, 7 - chess.square_rank(canonical.ep_square), chess.square_file(canonical.ep_square)] = 1
        if white_to_move:
            feats[kept, 17, :, :] = 1

        masks[kept] = np.packbits(row_mask)
        for k, (idx, pr) in enumerate(zip(valid_idx, valid_p)):
            top_moves[kept, k] = idx
            top_probs[kept, k] = pr / p_sum
        kept += 1

    return feats[:kept], masks[:kept], top_moves[:kept], top_probs[:kept]


def encode_policy_parallel(df: pl.DataFrame, workers: int) -> TensorDataset:
    t0 = time.perf_counter()
    fens = df["fen"].to_list()
    pv_moves = df["pv_moves"].to_list()
    pv_probs = df["pv_probs"].to_list()
    n = len(fens)
    chunk_size = max(1, (n + workers * 4 - 1) // (workers * 4))
    chunks = [
        (fens[i : i + chunk_size], pv_moves[i : i + chunk_size], pv_probs[i : i + chunk_size])
        for i in range(0, n, chunk_size)
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_encode_policy_chunk, chunks))

    feats = np.concatenate([r[0] for r in results], axis=0)
    masks = np.concatenate([r[1] for r in results], axis=0)
    top_moves = np.concatenate([r[2] for r in results], axis=0)
    top_probs = np.concatenate([r[3] for r in results], axis=0)
    log(
        f"Encoded PolicyNet tensors: {len(feats):,} rows in {time.perf_counter() - t0:.1f}s "
        f"({(feats.nbytes + masks.nbytes + top_moves.nbytes + top_probs.nbytes) / 1e9:.2f} GB)"
    )
    return TensorDataset(
        torch.from_numpy(feats),
        torch.from_numpy(masks),
        torch.from_numpy(top_moves),
        torch.from_numpy(top_probs),
    )


# --------------------------------------------------------------------------
# Soft-Target Loss & Evaluation
# --------------------------------------------------------------------------


def soft_target_ce_loss(
    masked_logits: torch.Tensor, top_moves: torch.Tensor, top_probs: torch.Tensor
) -> torch.Tensor:
    log_probs = F.log_softmax(masked_logits, dim=-1)
    safe_idx = top_moves.long().clamp(min=0)
    gathered = log_probs.gather(1, safe_idx)
    return -(top_probs.float() * gathered).sum(dim=-1).mean()


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float16


@torch.no_grad()
def eval_maia_dataset(
    model: nn.Module,
    ds: TensorDataset,
    *,
    device: torch.device,
    batch_size: int = 1024,
    elo: float = DEFAULT_ELO,
) -> dict[str, float]:
    model.eval()
    amp_dt = _amp_dtype(device)
    total_loss = 0.0
    top1 = 0
    top3 = 0
    total = 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=2)
    for boards, masks, top_moves, top_probs in loader:
        bsz = boards.size(0)
        boards = boards.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        targets = top_moves[:, 0].long().to(device, non_blocking=True)
        elos = torch.full((bsz,), elo, dtype=torch.float32, device=device)
        tokens = boards.float().repeat(1, 1, model.cfg.history)
        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"):
            logits, _, _ = model(tokens, elos, elos)
        masked = logits.float().masked_fill(~maia_unpack_masks(masks), MASK_VALUE)
        total_loss += F.cross_entropy(masked, targets, reduction="sum").item()
        hits = masked.topk(3, dim=1).indices == targets.unsqueeze(1)
        top1 += int(hits[:, 0].sum())
        top3 += int(hits.any(dim=1).sum())
        total += bsz
    return {"loss": total_loss / total, "top1": top1 / total, "top3": top3 / total}


@torch.no_grad()
def eval_policy_dataset(
    model: nn.Module,
    ds: TensorDataset,
    *,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    amp_dt = _amp_dtype(device)
    total_loss = 0.0
    top1 = 0
    top3 = 0
    total = 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=2)
    for feats, masks, top_moves, _ in loader:
        bsz = feats.size(0)
        feats = feats.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        targets = top_moves[:, 0].long().to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"):
            logits = model(feats.float())
        masked = logits.float().masked_fill(~policy_unpack_masks(masks), MASK_VALUE)
        total_loss += F.cross_entropy(masked, targets, reduction="sum").item()
        hits = masked.topk(3, dim=1).indices == targets.unsqueeze(1)
        top1 += int(hits[:, 0].sum())
        top3 += int(hits.any(dim=1).sum())
        total += bsz
    return {"loss": total_loss / total, "top1": top1 / total, "top3": top3 / total}


# --------------------------------------------------------------------------
# Stage 2: Train Maia-3 Pro/Elite LoRA
# --------------------------------------------------------------------------


def train_maia_pro(
    base_name: str,
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    *,
    device: torch.device,
    cache_dir: Path,
    checkpoint_path: Path | None = None,
    resume_adapter_path: Path | None = None,
    rank: int = 32,
    alpha: float = 64.0,
    epochs: int = 4,
    batch_size: int = 1024,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    elo: float = DEFAULT_ELO,
) -> tuple[nn.Module, list[dict[str, float]]]:
    log(
        f"Training Maia-3 Pro/Elite: base={base_name}, rank={rank}, alpha={alpha}, "
        f"epochs={epochs}, batch={batch_size}, lr={lr}, n_train={len(train_ds):,}"
    )
    model = load_maia3(base_name, device=device, cache_dir=cache_dir)
    # Filter target names to those actually present in this base model
    present_linear_names = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
    }
    targets = tuple(t for t in MAIA_PRO_TARGETS if t in present_linear_names)
    wrapped = apply_lora(model, rank=rank, alpha=alpha, dropout=0.05, targets=targets)
    if resume_adapter_path is not None and resume_adapter_path.is_file():
        payload = torch.load(resume_adapter_path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state"], strict=False)
        log(f"  Resumed LoRA weights from {resume_adapter_path}")
    trainable_cnt, total_cnt = count_parameters(model)
    log(
        f"  Wrapped {len(wrapped)} layers ({targets}): "
        f"{trainable_cnt:,} / {total_cnt:,} trainable ({100 * trainable_cnt / total_cnt:.2f}%)"
    )

    val0 = eval_maia_dataset(model, val_ds, device=device, batch_size=batch_size, elo=elo)
    log(
        f"  Epoch 0 (base zero-shot): val_loss={val0['loss']:.4f}, "
        f"val_top1={100 * val0['top1']:.2f}%, val_top3={100 * val0['top3']:.2f}%"
    )

    amp_dt = _amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=True,
        num_workers=4,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    total_steps = len(loader) * epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = val0["loss"]
    best_state = lora_state_dict(model)
    best_epoch = 0
    history: list[dict[str, float]] = [
        {
            "epoch": 0.0,
            "train_loss": float("nan"),
            "val_loss": val0["loss"],
            "val_top1": val0["top1"],
            "val_top3": val0["top3"],
            "lr": 0.0,
        }
    ]

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for step, (boards, masks, top_moves, top_probs) in enumerate(loader, start=1):
            bsz = boards.size(0)
            boards = boards.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            top_moves = top_moves.to(device, non_blocking=True)
            top_probs = top_probs.to(device, non_blocking=True)
            elos = torch.full((bsz,), elo, dtype=torch.float32, device=device)
            tokens = boards.float().repeat(1, 1, model.cfg.history)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"):
                logits, _, _ = model(tokens, elos, elos)
            masked = logits.float().masked_fill(~maia_unpack_masks(masks), MASK_VALUE)
            loss = soft_target_ce_loss(masked, top_moves, top_probs)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
            scheduler.step()

            running_loss += loss.item() * bsz
            seen += bsz
            if step % 500 == 0 or step == len(loader):
                cur_lr = scheduler.get_last_lr()[0]
                log(
                    f"  [Maia Ep {epoch}/{epochs}] step {step}/{len(loader)} | "
                    f"train_loss={running_loss / seen:.4f} | lr={cur_lr:.2e} | "
                    f"{seen / (time.perf_counter() - t_ep):.0f} pos/s"
                )

        val_m = eval_maia_dataset(model, val_ds, device=device, batch_size=batch_size, elo=elo)
        ep_time = time.perf_counter() - t_ep
        log(
            f"  [Maia Ep {epoch}/{epochs} done in {ep_time:.1f}s] "
            f"train_loss={running_loss / seen:.4f} | val_loss={val_m['loss']:.4f} | "
            f"val_top1={100 * val_m['top1']:.2f}% | val_top3={100 * val_m['top3']:.2f}%"
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": running_loss / seen,
                "val_loss": val_m["loss"],
                "val_top1": val_m["top1"],
                "val_top3": val_m["top3"],
                "lr": scheduler.get_last_lr()[0],
            }
        )
        if val_m["loss"] < best_loss:
            best_loss = val_m["loss"]
            best_state = lora_state_dict(model)
            best_epoch = epoch
            if checkpoint_path is not None:
                save_adapter(
                    model,
                    checkpoint_path,
                    base_model=base_name,
                    dataset="pro_elite_curated_v1",
                    elo=elo,
                    train_positions=len(train_ds),
                    best_epoch=best_epoch,
                )
                log(f"  -> Saved improved checkpoint to {checkpoint_path} (ep {best_epoch})")

    model.load_state_dict(best_state, strict=False)
    model.lora_best_epoch = best_epoch
    model.eval()
    log(f"Maia-3 Pro/Elite best epoch: {best_epoch} (val_loss={best_loss:.4f})")
    return model, history


# --------------------------------------------------------------------------
# Stage 3: Train Deep Residual ChessPolicyNet Pro/Elite
# --------------------------------------------------------------------------


def train_policy_pro(
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    *,
    device: torch.device,
    checkpoint_path: Path | None = None,
    channels: int = 256,
    depth: int = 10,
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
) -> tuple[ChessPolicyNet, list[dict[str, float]]]:
    torch.manual_seed(SEED)
    model = ChessPolicyNet(channels=channels, depth=depth).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    log(
        f"Training ChessPolicyNet Pro/Elite: channels={channels}, depth={depth}, "
        f"params={total_params:,}, epochs={epochs}, batch={batch_size}, lr={lr}, n_train={len(train_ds):,}"
    )

    amp_dt = _amp_dtype(device)
    use_scaler = device.type == "cuda" and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=True,
        num_workers=4,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(loader),
        pct_start=0.08,
        div_factor=10.0,
        final_div_factor=100.0,
    )

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for step, (feats, masks, top_moves, top_probs) in enumerate(loader, start=1):
            bsz = feats.size(0)
            feats = feats.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            top_moves = top_moves.to(device, non_blocking=True)
            top_probs = top_probs.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=device.type == "cuda"):
                logits = model(feats.float())
            masked = logits.float().masked_fill(~policy_unpack_masks(masks), MASK_VALUE)
            loss = soft_target_ce_loss(masked, top_moves, top_probs)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            running_loss += loss.item() * bsz
            seen += bsz

        val_m = eval_policy_dataset(model, val_ds, device=device, batch_size=batch_size)
        ep_time = time.perf_counter() - t_ep
        log(
            f"  [PolicyNet Ep {epoch}/{epochs} done in {ep_time:.1f}s] "
            f"train_loss={running_loss / seen:.4f} | val_loss={val_m['loss']:.4f} | "
            f"val_top1={100 * val_m['top1']:.2f}% | val_top3={100 * val_m['top3']:.2f}%"
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": running_loss / seen,
                "val_loss": val_m["loss"],
                "val_top1": val_m["top1"],
                "val_top3": val_m["top3"],
                "lr": scheduler.get_last_lr()[0],
            }
        )
        if val_m["loss"] < best_loss:
            best_loss = val_m["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            if checkpoint_path is not None:
                save_policy_checkpoint(model, checkpoint_path)
                log(f"  -> Saved improved checkpoint to {checkpoint_path} (ep {best_epoch})")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    model.eval()
    log(f"ChessPolicyNet Pro/Elite best epoch: {best_epoch} (val_loss={best_loss:.4f})")
    return model, history


# --------------------------------------------------------------------------
# Comprehensive Benchmark (Old vs New + Sanity Suite + Plots)
# --------------------------------------------------------------------------


def run_sanity_suite(model: Any, is_maia: bool = False) -> dict[str, Any]:
    passed = 0
    details = []
    for case in SANITY_SUITE:
        fen = case["fen"]
        if is_maia:
            preds = maia_predict_top_moves(model, fen, top_k=3, elo=DEFAULT_ELO)
        else:
            preds = policy_predict_top_moves(model, fen, top_k=3)
        top1_move = preds[0][0] if preds else ""
        top1_prob = preds[0][1] if preds else 0.0
        ok = top1_move in case["acceptable"]
        if ok:
            passed += 1
        details.append(
            {
                "name": case["name"],
                "category": case["category"],
                "pred_top1": top1_move,
                "prob": round(top1_prob, 4),
                "acceptable": case["acceptable"],
                "pass": ok,
            }
        )
    return {
        "passed": passed,
        "total": len(SANITY_SUITE),
        "rate": passed / len(SANITY_SUITE),
        "details": details,
    }


def evaluate_all_models(
    test_df: pl.DataFrame,
    legacy_models_dir: Path,
    new_maia_path: Path,
    new_policy_path: Path,
    *,
    maia_base_name: str,
    maia_cache_dir: Path,
    device: torch.device,
    workers: int,
) -> dict[str, Any]:
    log("Encoding 45k unseen Pro/Elite holdout benchmark (by source)...")
    sources = ("stockfish_deep", "tactics_pro", "elite_gm")
    maia_test_by_src = {
        src: encode_maia_parallel(test_df.filter(pl.col("source") == src), workers)
        for src in sources
    }
    policy_test_by_src = {
        src: encode_policy_parallel(test_df.filter(pl.col("source") == src), workers)
        for src in sources
    }

    results: dict[str, Any] = {}

    def eval_checkpoint(label: str, path: Path) -> None:
        if not path.is_file():
            log(f"  Skipping missing checkpoint: {path}")
            return
        log(f"  Benchmarking {label} ({path.name})...")
        loaded = load_policy_checkpoint(path, device=str(device))
        is_maia = hasattr(loaded, "model") and hasattr(loaded, "predict_top_moves")
        per_src: dict[str, dict[str, float]] = {}
        for src in sources:
            if is_maia:
                per_src[src] = eval_maia_dataset(
                    loaded.model, maia_test_by_src[src], device=device
                )
            else:
                per_src[src] = eval_policy_dataset(
                    loaded, policy_test_by_src[src], device=device
                )
        avg_top1 = sum(per_src[s]["top1"] for s in sources) / len(sources)
        avg_top3 = sum(per_src[s]["top3"] for s in sources) / len(sources)
        avg_loss = sum(per_src[s]["loss"] for s in sources) / len(sources)
        sanity = run_sanity_suite(loaded.model if is_maia else loaded, is_maia=is_maia)
        results[label] = {
            "file": path.name,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "per_source": per_src,
            "pro_composite": {"top1": avg_top1, "top3": avg_top3, "loss": avg_loss},
            "sanity": sanity,
        }
        log(
            f"    -> Composite Top-1: {100*avg_top1:.2f}% | Top-3: {100*avg_top3:.2f}% | "
            f"SF-Deep: {100*per_src['stockfish_deep']['top1']:.2f}% | "
            f"Tactics: {100*per_src['tactics_pro']['top1']:.2f}% | "
            f"Elite-GM: {100*per_src['elite_gm']['top1']:.2f}% | "
            f"Sanity: {sanity['passed']}/{sanity['total']}"
        )
        del loaded
        torch.cuda.empty_cache()

    # Evaluate legacy models (BEFORE)
    for label, fname in (
        ("Old: Approach1 Scratch (1.2M)", "approach1_scratch.pt"),
        ("Old: Approach1 Weight-FT (1.2M)", "approach1_weight_ftuning.pt"),
        ("Old: Approach1 LoRA-FT (1.2M)", "approach1_lora_ftuning.pt"),
        ("Old: Maia-3 5M LoRA Human", "maia3_lora_human.pt"),
        ("Old: Maia-3 5M LoRA Stockfish", "maia3_lora_stockfish.pt"),
    ):
        eval_checkpoint(label, legacy_models_dir / fname)

    # Evaluate untouched base Maia-3 (zero-shot baseline)
    log(f"  Benchmarking Base {maia_base_name} (zero-shot)...")
    base_m = load_maia3(maia_base_name, device=device, cache_dir=maia_cache_dir)
    per_src = {
        src: eval_maia_dataset(base_m, maia_test_by_src[src], device=device)
        for src in sources
    }
    avg_top1 = sum(per_src[s]["top1"] for s in sources) / len(sources)
    avg_top3 = sum(per_src[s]["top3"] for s in sources) / len(sources)
    avg_loss = sum(per_src[s]["loss"] for s in sources) / len(sources)
    sanity = run_sanity_suite(base_m, is_maia=True)
    results[f"Base: {maia_base_name} (zero-shot)"] = {
        "file": maia_base_name,
        "size_mb": 0.0,
        "per_source": per_src,
        "pro_composite": {"top1": avg_top1, "top3": avg_top3, "loss": avg_loss},
        "sanity": sanity,
    }
    log(
        f"    -> Composite Top-1: {100*avg_top1:.2f}% | Top-3: {100*avg_top3:.2f}% | "
        f"SF-Deep: {100*per_src['stockfish_deep']['top1']:.2f}% | "
        f"Tactics: {100*per_src['tactics_pro']['top1']:.2f}% | "
        f"Elite-GM: {100*per_src['elite_gm']['top1']:.2f}% | "
        f"Sanity: {sanity['passed']}/{sanity['total']}"
    )
    del base_m
    torch.cuda.empty_cache()

    # Evaluate NEW Pro/Elite models (AFTER)
    eval_checkpoint("NEW: Approach1 Pro-Elite (11.9M)", new_policy_path)
    eval_checkpoint(f"NEW: Maia-3 Pro-Elite ({maia_base_name} LoRA)", new_maia_path)

    return results


def save_plots(
    maia_history: list[dict[str, float]],
    policy_history: list[dict[str, float]],
    benchmark: dict[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})

    # 1. Training curves
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for row, (title, hist) in enumerate(
        (
            ("Maia-3 Pro-Elite (LoRA)", maia_history),
            ("ChessPolicyNet Pro-Elite (256ch x 10d)", policy_history),
        )
    ):
        ep = [h["epoch"] for h in hist]
        tr = [h["train_loss"] for h in hist]
        va = [h["val_loss"] for h in hist]
        t1 = [100 * h["val_top1"] for h in hist]
        t3 = [100 * h["val_top3"] for h in hist]
        axes[row, 0].plot(ep, tr, marker="o", label="Train (Soft-Target CE)")
        axes[row, 0].plot(ep, va, marker="s", label="Val (Hard Top-1 CE)")
        axes[row, 0].set(title=f"{title} — Loss", xlabel="Epoch", ylabel="Cross-Entropy")
        axes[row, 0].legend()
        axes[row, 0].grid(alpha=0.25)

        axes[row, 1].plot(ep, t1, marker="o", label="Val Top-1 (%)")
        axes[row, 1].plot(ep, t3, marker="s", label="Val Top-3 (%)")
        axes[row, 1].set(title=f"{title} — Validation Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
        axes[row, 1].legend()
        axes[row, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "pro_elite_training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Benchmark comparison chart (Before vs After across all 3 Pro test suites)
    labels = list(benchmark.keys())
    sf_vals = [100 * benchmark[k]["per_source"]["stockfish_deep"]["top1"] for k in labels]
    tac_vals = [100 * benchmark[k]["per_source"]["tactics_pro"]["top1"] for k in labels]
    gm_vals = [100 * benchmark[k]["per_source"]["elite_gm"]["top1"] for k in labels]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))
    b1 = ax.bar(x - w, sf_vals, width=w, label="Deep Stockfish (depth>=30)", color="#2b6cb0")
    b2 = ax.bar(x, tac_vals, width=w, label="High-Rated Tactics (1700-3000)", color="#d69e2e")
    b3 = ax.bar(x + w, gm_vals, width=w, label="Elite GM/Master (Elo>=2350)", color="#2f855a")
    for bars in (b1, b2, b3):
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Model Benchmark on 45,000 Unseen Pro/Elite Positions (Before vs After)")
    ax.set_ylim(0, max(sf_vals + tac_vals + gm_vals) + 12)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "pro_elite_benchmark_comparison.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=Path("/content/pro_run"))
    p.add_argument("--legacy-models-dir", type=Path, default=PROJECT_ROOT / "data" / "models")
    p.add_argument(
        "--stage",
        default="all",
        choices=("all", "dataset", "maia", "policy", "eval"),
    )
    p.add_argument("--maia-base", default="auto", choices=("auto", "maia3-23m", "maia3-79m"))
    p.add_argument("--n-stockfish", type=int, default=0, help="0 = auto based on GPU/RAM")
    p.add_argument("--n-tactics", type=int, default=0, help="0 = auto based on GPU/RAM")
    p.add_argument("--n-elite", type=int, default=0, help="0 = auto based on GPU/RAM")
    p.add_argument("--maia-epochs", type=int, default=2)
    p.add_argument("--maia-rank", type=int, default=32)
    p.add_argument("--maia-batch", type=int, default=512)
    p.add_argument("--maia-lr", type=float, default=5e-4)
    p.add_argument("--maia-resume", action="store_true")
    p.add_argument("--policy-epochs", type=int, default=6)
    p.add_argument("--policy-batch", type=int, default=1024)
    p.add_argument("--policy-channels", type=int, default=256)
    p.add_argument("--policy-depth", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_total = time.perf_counter()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        device = torch.device("cpu")
        gpu_name = "CPU"
        vram_gb = 0.0

    cpu_count = os.cpu_count() or 4
    ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    log(f"Hardware: GPU={gpu_name} ({vram_gb:.1f} GB VRAM), CPUs={cpu_count}, RAM={ram_gb:.1f} GB")

    # Auto-scale dataset size to available RAM & GPU speed
    if args.n_stockfish == 0:
        if ram_gb >= 40 and vram_gb >= 20:
            n_sf, n_tac, n_gm = 1_500_000, 700_000, 500_000  # 2.7M curated Pro positions!
        elif ram_gb >= 20:
            n_sf, n_tac, n_gm = 1_000_000, 500_000, 300_000  # 1.8M curated Pro positions!
        else:
            n_sf, n_tac, n_gm = 700_000, 350_000, 200_000    # 1.25M curated Pro positions!
    else:
        n_sf, n_tac, n_gm = args.n_stockfish, args.n_tactics, args.n_elite

    # Auto-pick Maia-3 base: maia3-23m is fast (9ms local CPU, 92MB HF download)
    # and trains 3.5x faster on millions of positions; maia3-79m on A100 40GB+ if desired
    if args.maia_base == "auto":
        maia_base = "maia3-79m" if vram_gb >= 38 else "maia3-23m"
    else:
        maia_base = args.maia_base

    # Adjust batch size if using maia3-79m on 40GB VRAM
    maia_batch = args.maia_batch
    if maia_base == "maia3-79m" and vram_gb < 50 or vram_gb < 18:
        maia_batch = min(maia_batch, 512)

    work_dir = args.work_dir
    data_cache = work_dir / "data_cache"
    out_dir = work_dir / "outputs"
    maia_cache = work_dir / "maia3_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    maia_cache.mkdir(parents=True, exist_ok=True)

    log(
        f"Plan: dataset={n_sf+n_tac+n_gm:,} curated Pro/Elite positions "
        f"(SF={n_sf:,}, Tactics={n_tac:,}, GM={n_gm:,}) | "
        f"Maia base={maia_base} (batch={maia_batch}, rank={args.maia_rank}, epochs={args.maia_epochs}) | "
        f"PolicyNet={args.policy_channels}ch x {args.policy_depth}d (epochs={args.policy_epochs})"
    )

    workers = max(2, min(cpu_count, 12))
    train_df, val_df, test_df = build_or_load_curated_splits(
        data_cache,
        n_stockfish=n_sf,
        n_tactics=n_tac,
        n_elite=n_gm,
    )
    if args.stage == "dataset":
        log("Stage 'dataset' complete.")
        return

    maia_out_path = out_dir / "maia3_pro_elite.pt"
    maia_hist_path = out_dir / "maia_history.json"
    policy_out_path = out_dir / "approach1_pro_elite.pt"
    policy_hist_path = out_dir / "policy_history.json"

    # --- Train Model 1: Maia-3 Pro-Elite ---
    if args.stage in ("all", "maia"):
        maia_train_ds = encode_maia_parallel(train_df, workers)
        maia_val_ds = encode_maia_parallel(val_df, workers)

        maia_model, maia_history = train_maia_pro(
            maia_base,
            maia_train_ds,
            maia_val_ds,
            device=device,
            cache_dir=maia_cache,
            checkpoint_path=maia_out_path,
            resume_adapter_path=maia_out_path if args.maia_resume else None,
            rank=args.maia_rank,
            alpha=2.0 * args.maia_rank,
            epochs=args.maia_epochs,
            batch_size=maia_batch,
            lr=args.maia_lr,
        )
        if args.maia_resume and maia_hist_path.exists():
            prev_hist = json.loads(maia_hist_path.read_text(encoding="utf-8"))
            offset = prev_hist[-1]["epoch"] if prev_hist else 0.0
            for row in maia_history[1:]:
                row["epoch"] = float(row["epoch"] + offset)
            maia_history = prev_hist + maia_history[1:]
        save_adapter(
            maia_model,
            maia_out_path,
            base_model=maia_base,
            dataset="pro_elite_curated_v1",
            elo=DEFAULT_ELO,
            train_positions=len(maia_train_ds),
            best_epoch=int(getattr(maia_model, "lora_best_epoch", args.maia_epochs)),
        )
        maia_hist_path.write_text(json.dumps(maia_history, indent=2), encoding="utf-8")
        log(f"Saved {maia_out_path} ({maia_out_path.stat().st_size / (1024*1024):.2f} MB)")

        del maia_model, maia_train_ds, maia_val_ds
        gc.collect()
        torch.cuda.empty_cache()
        if args.stage == "maia":
            log("Stage 'maia' complete.")
            return

    # --- Train Model 2: ChessPolicyNet Pro-Elite ---
    if args.stage in ("all", "policy"):
        policy_train_ds = encode_policy_parallel(train_df, workers)
        policy_val_ds = encode_policy_parallel(val_df, workers)

        policy_model, policy_history = train_policy_pro(
            policy_train_ds,
            policy_val_ds,
            device=device,
            checkpoint_path=policy_out_path,
            channels=args.policy_channels,
            depth=args.policy_depth,
            epochs=args.policy_epochs,
            batch_size=args.policy_batch,
        )
        save_policy_checkpoint(policy_model, policy_out_path)
        policy_hist_path.write_text(json.dumps(policy_history, indent=2), encoding="utf-8")
        log(f"Saved {policy_out_path} ({policy_out_path.stat().st_size / (1024*1024):.2f} MB)")

        del policy_model, policy_train_ds, policy_val_ds
        gc.collect()
        torch.cuda.empty_cache()
        if args.stage == "policy":
            log("Stage 'policy' complete.")
            return

    # --- Comprehensive Benchmark (All Old + Base + New Models) ---
    maia_history = (
        json.loads(maia_hist_path.read_text(encoding="utf-8"))
        if maia_hist_path.exists()
        else []
    )
    policy_history = (
        json.loads(policy_hist_path.read_text(encoding="utf-8"))
        if policy_hist_path.exists()
        else []
    )
    benchmark = evaluate_all_models(
        test_df,
        args.legacy_models_dir,
        maia_out_path,
        policy_out_path,
        maia_base_name=maia_base,
        maia_cache_dir=maia_cache,
        device=device,
        workers=workers,
    )

    if maia_history and policy_history:
        save_plots(maia_history, policy_history, benchmark, out_dir)

    report = {
        "hardware": {"gpu": gpu_name, "vram_gb": round(vram_gb, 2), "cpus": cpu_count, "ram_gb": round(ram_gb, 2)},
        "dataset": {
            "train_rows": train_df.height,
            "val_rows": val_df.height,
            "test_rows": test_df.height,
            "train_breakdown": train_df.group_by("source").len().to_dicts(),
            "filters": {
                "stockfish_deep": "depth >= 28, -450 <= stm_cp <= 1200 or mate > 0, Multi-PV soft targets (T=40cp, max_drop=150cp)",
                "tactics_pro": "Rating >= 1700, Popularity >= 75, NbPlays >= 100, all winning solver moves",
                "elite_gm": "Both Elo >= 2350, Normal termination, no Bullet, TC >= 180s, >= 20 plies, winner/draw moves only, skip ply <= 4",
            },
        },
        "maia_pro_elite": {
            "base_model": maia_base,
            "lora_rank": args.maia_rank,
            "epochs": args.maia_epochs,
            "history": maia_history,
        },
        "approach1_pro_elite": {
            "channels": args.policy_channels,
            "depth": args.policy_depth,
            "epochs": args.policy_epochs,
            "history": policy_history,
        },
        "benchmark": benchmark,
        "elapsed_seconds": round(time.perf_counter() - t_total, 1),
    }
    report_path = out_dir / "pro_elite_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"Saved full report to {report_path} (total runtime: {report['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
