"""
Train on historical edge rushers, score 2026 prospects.

Target: career NFL pressures per season (normalizes for career length).
Features: final-year college PFF stats + conference tier (Power 4 vs G5) + combine measurables.
Model: Gradient Boosting (less overfit than XGBoost on small N).

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\predict_2026.py
  .venv\\Scripts\\python.exe scripts\\predict_2026.py --top 50
  .venv\\Scripts\\python.exe scripts\\predict_2026.py --positions ED,DI,LB
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from nfl_predict.features import project_root
from nfl_predict.features import PRESSURES_FEATURE_COLUMNS, TRAINING_FEATURE_COLUMNS
from nfl_predict.modeling import (
    build_prospect_features,
    evaluate_regressor,
    fit_regressor,
    load_all_college_stats,
    load_all_historical_grades,
    load_big_boards,
    load_college_box_scores,
    load_combine_features,
    load_draft_grades,
    load_recruiting_ratings,
    load_team_sos,
    load_team_talent,
    load_training_pressures_per_game,
    load_training_draft_overall,
    save_model,
)

MIN_PASS_RUSH_SNAPS = 50
MIN_NFL_GAMES = 12  # ~3/4 season minimum
DEFAULT_POSITIONS = ("ED",)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--positions", type=str, default=",".join(DEFAULT_POSITIONS))
    args = parser.parse_args()
    positions = tuple(
        p.strip().upper() for p in args.positions.split(",") if p.strip()
    ) or DEFAULT_POSITIONS

    base = project_root()
    edge_path = base / "college_data" / "edge_rusher_dataset.csv"
    nfl_data_dir = base / "nfl_data"
    combine_path = base / "data" / "nflverse_combine.csv"
    grades_path = base / "nfl_data" / "draftgrades2026.csv"
    college_2026 = base / "college_data" / "pass_rush_summary2026.csv"
    out_csv = base / "output" / "predictions_2026_draft_and_games.csv"
    pressures_model_path = base / "models" / "nfl_pressures_per_season.joblib"
    draft_model_path = base / "models" / "draft_overall_from_pff.joblib"

    combine = load_combine_features(combine_path)
    print(f"Combine rows loaded: {len(combine)}")

    historical_grades = load_all_historical_grades(nfl_data_dir)
    print(f"Historical grades loaded: {len(historical_grades)} player-years")

    recruiting = load_recruiting_ratings(base / "data")
    print(f"Recruiting ratings loaded: {len(recruiting)} players")

    box_scores = load_college_box_scores(base / "data")
    print(f"College box scores loaded: {len(box_scores)} player-years")

    team_talent = load_team_talent(base / "data")
    print(f"Team talent loaded: {len(team_talent)} team-years")

    sos = load_team_sos(base / "data")
    print(f"SOS loaded: {len(sos)} team-years")

    big_boards = load_big_boards(base / "data")
    print(f"Big boards loaded: {len(big_boards)} player-years across {big_boards['draft_year'].nunique()} draft classes")

    college_stats = load_all_college_stats(base / "data")
    print(f"Multi-year college stats loaded: {len(college_stats)} player-seasons")

    draft_grades = None
    if grades_path.exists():
        draft_grades = load_draft_grades(grades_path)
        print(f"2026 draft grades loaded: {len(draft_grades)} players")

    # --- Pressures per game ---
    print("\n--- Pressures per game model ---")
    X_p, y_p = load_training_pressures_per_game(
        edge_path, nfl_data_dir, combine=combine, historical_grades=historical_grades,
        recruiting=recruiting, box_scores=box_scores, team_talent=team_talent, sos=sos,
        big_boards=big_boards, college_stats=college_stats, min_games=MIN_NFL_GAMES
    )
    print(f"Training rows: {len(X_p)} | mean: {y_p.mean():.3f} | std: {y_p.std():.3f}")
    pressures_cv = evaluate_regressor(X_p, y_p)
    print(
        f"CV MAE: {pressures_cv['cv_mae']:.3f} +/- {pressures_cv['cv_mae_std']:.3f} | "
        f"R\u00b2: {pressures_cv['cv_r2']:.3f}"
    )
    pressures_model = fit_regressor(X_p, y_p)
    save_model(pressures_model, pressures_model_path)

    # --- Draft overall ---
    print("\n--- Draft overall model ---")
    X_d, y_d = load_training_draft_overall(edge_path, combine=combine, historical_grades=historical_grades, recruiting=recruiting, box_scores=box_scores, team_talent=team_talent, sos=sos, big_boards=big_boards)
    print(f"Training rows: {len(X_d)}")
    draft_cv = evaluate_regressor(X_d, y_d)
    print(
        f"CV MAE: {draft_cv['cv_mae']:.1f} picks | R\u00b2: {draft_cv['cv_r2']:.3f}"
    )
    draft_model = fit_regressor(X_d, y_d)
    save_model(draft_model, draft_model_path)

    # --- Score 2026 prospects ---
    print("\n--- Scoring 2026 prospects ---")
    raw_2026 = pd.read_csv(college_2026)
    raw_2026["snap_counts_pass_rush"] = pd.to_numeric(
        raw_2026["snap_counts_pass_rush"], errors="coerce"
    )
    from nfl_predict.modeling import _norm_name as _nn
    raw_2026["player_norm"] = _nn(raw_2026["player"])

    # Include players from draft grades OR big board regardless of PFF position
    from nfl_predict.modeling import _norm_name_loose as _nml
    raw_2026["player_norm_loose"] = _nml(raw_2026["player"])
    graded_norms: set[str] = set(draft_grades["player_norm"]) if draft_grades is not None else set()
    board_2026 = big_boards[big_boards["draft_year"] == 2026] if big_boards is not None else pd.DataFrame()
    board_norms: set[str] = set(board_2026["player_norm"]) if len(board_2026) else set()

    eligible = raw_2026[
        (raw_2026["position"].isin(positions)
         | raw_2026["player_norm"].isin(graded_norms)
         | raw_2026["player_norm_loose"].isin(board_norms))
        & (raw_2026["snap_counts_pass_rush"] >= MIN_PASS_RUSH_SNAPS)
    ].copy().drop_duplicates(subset=["player_id"], keep="first").reset_index(drop=True)

    common = dict(combine=combine, draft_year=2026, draft_grades=draft_grades,
                  recruiting=recruiting, box_scores=box_scores, team_talent=team_talent,
                  sos=sos, big_boards=big_boards, college_stats=college_stats)
    X_pressures = build_prospect_features(eligible, **common, feature_cols=PRESSURES_FEATURE_COLUMNS)
    X_draft = build_prospect_features(eligible, **common, feature_cols=TRAINING_FEATURE_COLUMNS)

    pred_pressures = np.maximum(pressures_model.predict(X_pressures), 0)
    pred_overall = np.clip(np.round(draft_model.predict(X_draft)), 1, 259).astype(int)

    out = eligible[["player", "player_id", "position", "team_name", "snap_counts_pass_rush"]].copy()
    out["pred_pressures_per_game"] = np.round(pred_pressures, 3)
    out["pred_draft_overall"] = pred_overall

    # Join big board actual pick
    if big_boards is not None:
        from nfl_predict.modeling import _norm_name_loose as _nml
        bb = big_boards[big_boards["draft_year"] == 2026][["player_norm", "big_board_rank"]].copy()
        out["player_norm_loose"] = _nml(out["player"])
        out = out.merge(bb.rename(columns={"player_norm": "player_norm_loose"}), on="player_norm_loose", how="left")
        out = out.drop(columns=["player_norm_loose"])
    else:
        out["big_board_rank"] = np.nan

    out = out.sort_values("pred_pressures_per_game", ascending=False).reset_index(drop=True)
    out["rank_pressures"] = range(1, len(out) + 1)
    ord_sorted = out.sort_values("pred_draft_overall").reset_index(drop=True)
    ord_sorted["rank_draft"] = range(1, len(ord_sorted) + 1)
    out = out.merge(ord_sorted[["player_id", "rank_draft"]], on="player_id", how="left")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out)} rows -> {out_csv}")

    # Ranked output — only actual draft picks (rank <= 259), sorted by predicted NFL quality
    ranked_csv = out_csv.parent / "rankings_2026.csv"
    ranked = out[out["big_board_rank"].notna() & (out["big_board_rank"] <= 259)].copy()
    ranked = ranked.sort_values("pred_pressures_per_game", ascending=False).reset_index(drop=True)
    ranked.insert(0, "model_rank", range(1, len(ranked) + 1))
    ranked.to_csv(ranked_csv, index=False)
    print(f"Wrote {len(ranked)} ranked prospects -> {ranked_csv}")

    if args.top > 0:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", None)
        pd.set_option("display.max_colwidth", 25)
        print(f"\nTop {args.top} 2026 edge rushers by projected NFL quality (big board players only):\n")
        display = ranked[["model_rank", "player", "team_name", "pred_pressures_per_game", "big_board_rank"]].head(args.top)
        display = display.rename(columns={"big_board_rank": "consensus_board"})
        print(display.to_string(index=False))


if __name__ == "__main__":
    main()