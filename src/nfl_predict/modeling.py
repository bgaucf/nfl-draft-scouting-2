from __future__ import annotations

import glob
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline

from nfl_predict.features import (
    BOX_SCORE_FEATURES,
    COMBINE_FEATURE_COLUMNS,
    DATASET_BOX_SCORE_MAP,
    MULTI_YEAR_PFF_FEATURES,
    PASS_RUSH_TO_TRAINING,
    PFF_FEATURE_COLUMNS,
    POWER_CONFERENCES,
    PRESSURES_FEATURE_COLUMNS,
    SCOUTING_FEATURES,
    SOS_INTERACTION_FEATURES,
    TRAINING_FEATURE_COLUMNS,
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _norm_name(s: pd.Series) -> pd.Series:
    return s.str.lower().str.strip().str.replace(r"[^a-z ]", "", regex=True)


def _parse_height(ht: pd.Series) -> pd.Series:
    def to_inches(v):
        try:
            parts = str(v).split("-")
            return int(parts[0]) * 12 + int(parts[1])
        except Exception:
            return np.nan
    return ht.apply(to_inches)


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            out[c] = np.nan
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# ---------------------------------------------------------------------------
# Conference strength
# ---------------------------------------------------------------------------

def encode_conference(conference_series: pd.Series) -> pd.Series:
    """Return 1.0 if power conference, 0.0 otherwise."""
    return conference_series.isin(POWER_CONFERENCES).astype(float)


# ---------------------------------------------------------------------------
# Combine data
# ---------------------------------------------------------------------------

def load_draft_ages() -> pd.Series:
    """
    Load age-at-draft for all historical draftees from nflreadpy.
    Returns a Series indexed by normalized player name.
    Deduplicates on name (keeps first match).
    """
    try:
        import nflreadpy
        picks = nflreadpy.load_draft_picks().to_pandas()
    except Exception:
        return pd.Series(dtype=float)
    picks["player_norm"] = _norm_name(picks["pfr_player_name"])
    picks["age"] = pd.to_numeric(picks["age"], errors="coerce")
    picks = picks.drop_duplicates(subset=["player_norm"], keep="first")
    return picks.set_index("player_norm")["age"]


def load_combine_features(combine_path: Path) -> pd.DataFrame:
    """Load nflverse_combine.csv, parse height/weight/drills, return a join-ready DataFrame."""
    raw = pd.read_csv(combine_path)
    raw["player_norm"] = _norm_name(raw["player_name"])
    raw["draft_year"] = pd.to_numeric(raw["draft_year"], errors="coerce").fillna(
        pd.to_numeric(raw["season"], errors="coerce")
    )
    raw["combine_ht_in"] = _parse_height(raw["ht"])
    raw["combine_wt"] = pd.to_numeric(raw["wt"], errors="coerce")
    raw["combine_forty"] = pd.to_numeric(raw["forty"], errors="coerce")
    raw["combine_vertical"] = pd.to_numeric(raw["vertical"], errors="coerce")
    raw["combine_broad_jump"] = pd.to_numeric(raw["broad_jump"], errors="coerce")
    raw["combine_bench"] = pd.to_numeric(raw["bench"], errors="coerce")
    raw["combine_cone"] = pd.to_numeric(raw["cone"], errors="coerce")
    raw["combine_shuttle"] = pd.to_numeric(raw["shuttle"], errors="coerce")
    cols = ["player_norm", "draft_year", "combine_ht_in", "combine_wt",
            "combine_forty", "combine_vertical", "combine_broad_jump",
            "combine_bench", "combine_cone", "combine_shuttle"]
    return raw[cols].dropna(subset=["player_norm", "draft_year"])


def _join_combine(df: pd.DataFrame, combine: pd.DataFrame) -> pd.DataFrame:
    """Left-join combine onto df by (player_norm, draft_year_num). Deduplicates combine first."""
    combine_keyed = combine.rename(columns={"draft_year": "draft_year_num"})
    combine_keyed = combine_keyed.drop_duplicates(subset=["player_norm", "draft_year_num"], keep="first")
    return df.merge(combine_keyed, on=["player_norm", "draft_year_num"], how="left")


# ---------------------------------------------------------------------------
# NFL career aggregation
# ---------------------------------------------------------------------------

def aggregate_nfl_career_stats(nfl_data_dir: Path) -> pd.DataFrame:
    """
    Load all NFL PFF season files and return a DataFrame with:
      player_norm, career_pressures, nfl_seasons_played, career_games
    nfl_seasons_played counts seasons where the player had >= 10 pass rush snaps.
    career_games sums player_game_count across all seasons with >= 10 pass rush snaps.
    """
    frames = []
    for f in sorted(glob.glob(str(nfl_data_dir / "pass_rush_summary*.csv"))):
        season = int(Path(f).stem.replace("pass_rush_summary", ""))
        df = pd.read_csv(f)
        df["season"] = season
        df["player_norm"] = _norm_name(df["player"])
        df["total_pressures"] = pd.to_numeric(df["total_pressures"], errors="coerce").fillna(0)
        df["snap_counts_pass_rush"] = pd.to_numeric(df["snap_counts_pass_rush"], errors="coerce").fillna(0)
        df["player_game_count"] = pd.to_numeric(df["player_game_count"], errors="coerce").fillna(0)
        frames.append(
            df[df["position"].isin({"ED", "DI", "LB"})][
                ["player_norm", "season", "total_pressures", "snap_counts_pass_rush", "player_game_count"]
            ]
        )
    all_seasons = pd.concat(frames, ignore_index=True)
    active = all_seasons[all_seasons["snap_counts_pass_rush"] >= 10]
    seasons_played = (
        active.groupby("player_norm")["season"].nunique().rename("nfl_seasons_played")
    )
    career_pressures = (
        active.groupby("player_norm")["total_pressures"].sum().rename("career_pressures")
    )
    career_games = (
        active.groupby("player_norm")["player_game_count"].sum().rename("career_games")
    )
    return pd.concat([career_pressures, seasons_played, career_games], axis=1).reset_index()


# ---------------------------------------------------------------------------
# Model building — Gradient Boosting (avoids XGBoost overfitting on small N)
# ---------------------------------------------------------------------------

def build_regressor(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    min_samples_leaf=5,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_regressor(
    X: pd.DataFrame, y: pd.Series, random_state: int = 42
) -> dict[str, float]:
    pipe = build_regressor(random_state=random_state)
    cv_scores = cross_val_score(
        pipe, X, y, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1
    )
    preds = cross_val_predict(pipe, X, y, cv=5, n_jobs=-1)
    return {
        "cv_mae": float(-cv_scores.mean()),
        "cv_mae_std": float(cv_scores.std()),
        "cv_r2": float(r2_score(y, preds)),
    }


def fit_regressor(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> Pipeline:
    pipe = build_regressor(random_state=random_state)
    pipe.fit(X, y)
    return pipe


def save_model(pipe: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)


def load_model(path: Path) -> Pipeline:
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Training data loaders — use pre-validated pff_* from edge_rusher_dataset.csv
# ---------------------------------------------------------------------------

def _pff_mask(raw: pd.DataFrame) -> pd.Series:
    """Require all PFF single-season features to be present."""
    X = _coerce_numeric(raw, PFF_FEATURE_COLUMNS)
    return X[PFF_FEATURE_COLUMNS].notna().all(axis=1)


def _build_X(
    raw: pd.DataFrame,
    combine: pd.DataFrame | None,
    draft_year_col: str,
    draft_ages: pd.Series | None = None,
    historical_grades: pd.DataFrame | None = None,
    recruiting: pd.DataFrame | None = None,
    box_scores: pd.DataFrame | None = None,
    team_talent: pd.DataFrame | None = None,
    sos: pd.DataFrame | None = None,
    big_boards: pd.DataFrame | None = None,
    college_stats: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build feature matrix: pff_* columns + conference tier + scouting features + combine.
    Scouting features:
      - pre_draft_grade: from historical_grades lookup (preferred) falling back to preDraftGrade column
      - pre_draft_position_rank: from preDraftPositionRanking column in training dataset
      - draft_age: from draft_ages lookup
    """
    raw = raw.copy()
    raw["player_norm"] = _norm_name(raw["name"])
    raw["draft_year_num"] = pd.to_numeric(raw[draft_year_col], errors="coerce")

    # Conference tier
    if "collegeConference" in raw.columns:
        raw["is_power_conference"] = encode_conference(raw["collegeConference"])
    else:
        raw["is_power_conference"] = np.nan

    # Box score stats — use training dataset columns as primary, fill from cached CFBD stats
    for src, dst in DATASET_BOX_SCORE_MAP.items():
        raw[dst] = pd.to_numeric(raw.get(src, pd.Series(np.nan, index=raw.index)), errors="coerce")
    for col in ["sack_share_of_tackles", "hurries_per_sack", "hurries_per_tfl"]:
        if col not in raw.columns:
            raw[col] = np.nan
        else:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
    if box_scores is not None:
        bs = box_scores.rename(columns={"draft_year": "draft_year_num", "SACKS": "college_sacks",
            "TFL": "college_tfl", "QB_HUR": "college_qb_hur", "PD": "college_pd", "SOLO": "college_solo_tackles"})
        bs = bs[["player_norm", "draft_year_num"] + [c for c in
            ["college_sacks","college_tfl","college_qb_hur","college_pd","college_solo_tackles"] if c in bs.columns]]
        bs = bs.drop_duplicates(subset=["player_norm", "draft_year_num"], keep="first")
        raw = raw.merge(bs, on=["player_norm", "draft_year_num"], how="left", suffixes=("", "_bs"))
        for col in ["college_sacks","college_tfl","college_qb_hur","college_pd","college_solo_tackles"]:
            if col + "_bs" in raw.columns:
                raw[col] = raw[col].fillna(pd.to_numeric(raw[col + "_bs"], errors="coerce"))
                raw = raw.drop(columns=[col + "_bs"])

    # Scout grades — use CSV column as primary (best name coverage), fill gaps from historical grades file
    raw["pre_draft_grade"] = pd.to_numeric(
        raw.get("preDraftGrade", pd.Series(np.nan, index=raw.index)), errors="coerce"
    )
    if historical_grades is not None:
        grades_keyed = historical_grades.rename(columns={"draft_year": "draft_year_num"})
        raw = raw.merge(grades_keyed, on=["player_norm", "draft_year_num"], how="left")
        file_grade = pd.to_numeric(raw["draft_grade"], errors="coerce")
        raw["pre_draft_grade"] = raw["pre_draft_grade"].fillna(file_grade)
        raw = raw.drop(columns=["draft_grade"], errors="ignore")

    # Position rank among EDs in draft class (from preDraftPositionRanking in edge_rusher_dataset)
    raw["pre_draft_position_rank"] = pd.to_numeric(
        raw.get("preDraftPositionRanking", pd.Series(np.nan, index=raw.index)), errors="coerce"
    )
    # Overall consensus board rank across all positions (separate scale from position rank)
    raw["consensus_board_rank"] = np.nan
    if big_boards is not None:
        raw["player_norm_loose"] = _norm_name_loose(raw["name"])
        bb = big_boards.rename(columns={"draft_year": "draft_year_num", "big_board_rank": "bb_rank"})
        bb["player_norm_loose"] = bb["player_norm"]
        raw = raw.merge(bb[["player_norm_loose", "draft_year_num", "bb_rank"]], on=["player_norm_loose", "draft_year_num"], how="left")
        raw["consensus_board_rank"] = pd.to_numeric(raw["bb_rank"], errors="coerce")
        raw = raw.drop(columns=["player_norm_loose", "bb_rank"], errors="ignore")
    if draft_ages is not None:
        raw["draft_age"] = raw["player_norm"].map(draft_ages)
    elif "draft_age" not in raw.columns:
        raw["draft_age"] = np.nan

    # Recruiting ratings
    if recruiting is not None:
        raw = raw.merge(recruiting, on="player_norm", how="left")
    else:
        raw["recruiting_rating"] = np.nan
        raw["recruiting_stars"] = np.nan

    # Team talent composite + SOS
    if "collegeTeam" in raw.columns:
        raw["team_norm"] = raw["collegeTeam"].str.lower().str.strip()
        raw["college_year"] = raw["draft_year_num"] - 1
        if team_talent is not None:
            tt = team_talent.rename(columns={"year": "college_year", "talent": "team_talent"})
            raw = raw.merge(tt, on=["team_norm", "college_year"], how="left")
        else:
            raw["team_talent"] = np.nan
        if sos is not None:
            sos_keyed = sos.rename(columns={"year": "college_year"})
            raw = raw.merge(sos_keyed, on=["team_norm", "college_year"], how="left")
        else:
            raw["sos_talent"] = np.nan
    else:
        raw["team_talent"] = np.nan
        raw["sos_talent"] = np.nan

    # Height/weight from dataset directly (high coverage), all other combine cols from join
    raw["combine_ht_in"] = pd.to_numeric(raw.get("height", pd.Series(np.nan, index=raw.index)), errors="coerce")
    raw["combine_wt"] = pd.to_numeric(raw.get("weight", pd.Series(np.nan, index=raw.index)), errors="coerce")

    if combine is not None:
        raw_for_join = raw.drop(columns=COMBINE_FEATURE_COLUMNS, errors="ignore")
        combined_joined = _join_combine(raw_for_join, combine)
        for col in COMBINE_FEATURE_COLUMNS:
            if col in combined_joined.columns:
                if col in ("combine_ht_in", "combine_wt"):
                    raw[col] = raw[col].fillna(combined_joined[col])
                else:
                    raw[col] = combined_joined[col]

    # Competition-adjusted interaction features
    raw["grade_x_sos"] = pd.to_numeric(raw.get("pff_pass_rush_grade"), errors="coerce") * pd.to_numeric(raw.get("sos_talent"), errors="coerce")
    raw["pressures_x_sos"] = pd.to_numeric(raw.get("pff_total_pressures"), errors="coerce") * pd.to_numeric(raw.get("sos_talent"), errors="coerce")
    raw["winrate_x_sos"] = pd.to_numeric(raw.get("pff_pass_rush_win_rate"), errors="coerce") * pd.to_numeric(raw.get("sos_talent"), errors="coerce")


    cols = feature_cols if feature_cols is not None else TRAINING_FEATURE_COLUMNS
    return _coerce_numeric(raw, cols)[cols]


def load_training_career_pressures_per_season(
    edge_dataset_path: Path,
    nfl_data_dir: Path,
    combine: pd.DataFrame | None = None,
    historical_grades: pd.DataFrame | None = None,
    recruiting: pd.DataFrame | None = None,
    box_scores: pd.DataFrame | None = None,
    team_talent: pd.DataFrame | None = None,
    sos: pd.DataFrame | None = None,
    big_boards: pd.DataFrame | None = None,
    min_nfl_seasons: int = 2,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Target: career NFL pressures PER SEASON.
    This normalizes for career length — a great player who only had 3 seasons
    is comparable to a great player who had 8 seasons.

    Uses pre-validated pff_* columns from edge_rusher_dataset.csv as features
    (avoids noisy name-matching against college PFF files).
    """
    raw = pd.read_csv(edge_dataset_path)
    raw["player_norm"] = _norm_name(raw["name"])

    nfl_stats = aggregate_nfl_career_stats(nfl_data_dir)
    nfl_lookup = nfl_stats.set_index("player_norm")
    raw["career_pressures"] = raw["player_norm"].map(nfl_lookup["career_pressures"])
    raw["nfl_seasons_played"] = raw["player_norm"].map(nfl_lookup["nfl_seasons_played"])
    raw["pressures_per_season"] = raw["career_pressures"] / raw["nfl_seasons_played"]

    y = raw["pressures_per_season"]
    mask = (
        _pff_mask(raw)
        & y.notna()
        & (raw["nfl_seasons_played"] >= min_nfl_seasons)
    )

    draft_ages = load_draft_ages()
    X = _build_X(raw.loc[mask].reset_index(drop=True), combine, "draft_year", draft_ages, historical_grades, recruiting, box_scores, team_talent, sos, big_boards, feature_cols=PRESSURES_FEATURE_COLUMNS)
    y_out = y.loc[mask].reset_index(drop=True)
    assert len(X) == len(y_out), f"X/y length mismatch: {len(X)} vs {len(y_out)}"
    return X, y_out


def load_training_pressures_per_game(
    edge_dataset_path: Path,
    nfl_data_dir: Path,
    combine: pd.DataFrame | None = None,
    historical_grades: pd.DataFrame | None = None,
    recruiting: pd.DataFrame | None = None,
    box_scores: pd.DataFrame | None = None,
    team_talent: pd.DataFrame | None = None,
    sos: pd.DataFrame | None = None,
    big_boards: pd.DataFrame | None = None,
    college_stats: pd.DataFrame | None = None,
    min_games: int = 16,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Target: career NFL pressures PER GAME played.
    Requires min_games career games (with >= 10 pass rush snaps) to filter
    players with too small a sample.
    """
    raw = pd.read_csv(edge_dataset_path)
    raw["player_norm"] = _norm_name(raw["name"])

    nfl_stats = aggregate_nfl_career_stats(nfl_data_dir)
    nfl_lookup = nfl_stats.set_index("player_norm")
    raw["career_pressures"] = raw["player_norm"].map(nfl_lookup["career_pressures"])
    raw["career_games"] = raw["player_norm"].map(nfl_lookup["career_games"])
    raw["pressures_per_game"] = raw["career_pressures"] / raw["career_games"]

    y = raw["pressures_per_game"]
    mask = (
        _pff_mask(raw)
        & y.notna()
        & (raw["career_games"] >= min_games)
    )

    draft_ages = load_draft_ages()
    X = _build_X(raw.loc[mask].reset_index(drop=True), combine, "draft_year", draft_ages, historical_grades, recruiting, box_scores, team_talent, sos, big_boards, college_stats=college_stats, feature_cols=PRESSURES_FEATURE_COLUMNS)
    y_out = y.loc[mask].reset_index(drop=True)
    assert len(X) == len(y_out), f"X/y length mismatch: {len(X)} vs {len(y_out)}"
    return X, y_out


def load_training_draft_overall(
    edge_dataset_path: Path,
    combine: pd.DataFrame | None = None,
    historical_grades: pd.DataFrame | None = None,
    recruiting: pd.DataFrame | None = None,
    box_scores: pd.DataFrame | None = None,
    team_talent: pd.DataFrame | None = None,
    sos: pd.DataFrame | None = None,
    big_boards: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Draft pick overall: lower = earlier selection."""
    raw = pd.read_csv(edge_dataset_path)
    y = pd.to_numeric(raw["overall"], errors="coerce")
    mask = _pff_mask(raw) & y.notna()
    draft_ages = load_draft_ages()
    X = _build_X(raw.loc[mask].reset_index(drop=True), combine, "draft_year", draft_ages, historical_grades, recruiting, box_scores, team_talent, sos, big_boards)
    y_out = y.loc[mask].reset_index(drop=True)
    assert len(X) == len(y_out)
    return X, y_out


# ---------------------------------------------------------------------------
# 2026 prospect feature builder
# ---------------------------------------------------------------------------

def _norm_name_loose(s: pd.Series) -> pd.Series:
    """Normalize name dropping suffixes like Jr., Sr., II, III."""
    return (
        s.str.lower().str.strip()
        .str.replace(r"\s+(jr\.?|sr\.?|ii|iii|iv)$", "", regex=True)
        .str.replace(r"[^a-z ]", "", regex=True)
        .str.strip()
    )


def load_big_boards(data_dir: Path) -> pd.DataFrame:
    """
    Load all edge_bigboard{year}.csv files.
    Returns DataFrame with player_norm, draft_year, big_board_rank.
    Ranks <= 259 are actual draft picks; higher = UDFA.
    """
    frames = []
    for f in sorted(glob.glob(str(data_dir / "edge_bigboard*.csv"))):
        year = int(Path(f).stem.replace("edge_bigboard", ""))
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        df["player_norm"] = _norm_name_loose(df["Player Name"])
        raw_rank = pd.to_numeric(df["Rank/ID"], errors="coerce")
        # Values >999 are concatenated source-ID + rank (e.g. "5126" = prefix 5 + rank 126)
        df["big_board_rank"] = raw_rank.where(raw_rank <= 999, raw_rank % 1000)
        df["draft_year"] = year
        frames.append(df[["player_norm", "draft_year", "big_board_rank"]])
    if not frames:
        return pd.DataFrame(columns=["player_norm", "draft_year", "big_board_rank"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["player_norm", "draft_year"], keep="first")


def load_draft_grades(grades_path: Path) -> pd.DataFrame:
    """
    Load a CSV of scout draft grades (e.g. nfl_data/draftgrades2026.csv).
    Expected columns: Player, Grade (and optionally Position, College, Class).
    Returns a DataFrame with player_norm and draft_grade columns.
    """
    raw = pd.read_csv(grades_path)
    raw.columns = raw.columns.str.strip()
    raw["player_norm"] = _norm_name(raw["Player"])
    raw["draft_grade"] = pd.to_numeric(raw["Grade"], errors="coerce")
    return raw[["player_norm", "draft_grade"]].dropna(subset=["player_norm"])


def load_team_sos(data_dir: Path) -> pd.DataFrame:
    """Load cached SOS (avg opponent talent) from data/team_sos.csv."""
    path = data_dir / "team_sos.csv"
    if not path.exists():
        return pd.DataFrame(columns=["team_norm", "year", "sos_talent"])
    df = pd.read_csv(path)
    df["sos_talent"] = pd.to_numeric(df["sos_talent"], errors="coerce")
    df["team_norm"] = df["team_norm"].str.lower().str.strip()
    return df[["team_norm", "year", "sos_talent"]]


def load_team_talent(data_dir: Path) -> pd.DataFrame:
    """
    Load cached team talent composite from data/team_talent.csv.
    Returns DataFrame with team (lowercase), year, talent columns.
    """
    path = data_dir / "team_talent.csv"
    if not path.exists():
        return pd.DataFrame(columns=["team_norm", "year", "talent"])
    df = pd.read_csv(path)
    df["team_norm"] = df["team"].str.lower().str.strip()
    return df[["team_norm", "year", "talent"]]


def load_college_box_scores(data_dir: Path) -> pd.DataFrame:
    """
    Load cached college defensive box score stats from data/college_defensive_stats.csv.
    Columns: player_norm, draft_year, SACKS, TFL, QB_HUR, PD, SOLO, TOT.
    draft_year = college season year + 1 (final season before draft).
    """
    path = data_dir / "college_defensive_stats.csv"
    if not path.exists():
        return pd.DataFrame(columns=["player_norm", "draft_year"])
    df = pd.read_csv(path)
    df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")
    return df


def load_recruiting_ratings(data_dir: Path) -> pd.DataFrame:
    """
    Load cached recruiting ratings from data/recruiting_ratings.csv.
    Returns DataFrame with player_norm, recruiting_rating, recruiting_stars.
    Keeps best rating per player (handles multi-year recruits).
    """
    path = data_dir / "recruiting_ratings.csv"
    if not path.exists():
        return pd.DataFrame(columns=["player_norm", "recruiting_rating", "recruiting_stars"])
    raw = pd.read_csv(path)
    raw["player_norm"] = _norm_name(raw["name"])
    raw["recruiting_rating"] = pd.to_numeric(raw["rating"], errors="coerce")
    raw["recruiting_stars"] = pd.to_numeric(raw["stars"], errors="coerce")
    return (
        raw.sort_values("recruiting_rating", ascending=False)
        .drop_duplicates("player_norm", keep="first")
        [["player_norm", "recruiting_rating", "recruiting_stars"]]
    )


def load_all_historical_grades(nfl_data_dir: Path) -> pd.DataFrame:
    """
    Load draftgrades{year}.csv for all available years.
    Returns a DataFrame with player_norm, draft_year, draft_grade.
    Used to join scout grades onto the historical training dataset.
    """
    frames = []
    for f in sorted(glob.glob(str(nfl_data_dir / "draftgrades*.csv"))):
        year = int(Path(f).stem.replace("draftgrades", ""))
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        df["player_norm"] = _norm_name(df["Player"])
        df["draft_grade"] = pd.to_numeric(df["Grade"], errors="coerce")
        df["draft_year"] = year
        frames.append(df[["player_norm", "draft_year", "draft_grade"]])
    if not frames:
        return pd.DataFrame(columns=["player_norm", "draft_year", "draft_grade"])
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=["player_norm", "draft_year"], keep="first")


def load_all_college_stats(data_dir: Path) -> pd.DataFrame:
    """
    Load all data/pass_rush_summary{YY}.csv files into one DataFrame.
    Returns stacked DataFrame with college_season year and player_norm_loose columns.
    """
    frames = []
    for f in sorted(glob.glob(str(data_dir / "pass_rush_summary*.csv"))):
        year_str = Path(f).stem.replace("pass_rush_summary", "")
        year = int("20" + year_str) if len(year_str) == 2 else int(year_str)
        df = pd.read_csv(f)
        df["college_season"] = year
        df["player_norm_loose"] = _norm_name_loose(df["player"])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _build_multiyr_player_features(
    player_id: int | str,
    draft_year: int,
    college_stats: pd.DataFrame,
    min_snaps: int = 50,
) -> dict:
    """
    Build multi-year PFF feature dict for a player given their draft year.
    Uses all seasons before draft_year with >= min_snaps.
    Returns empty dict if no qualifying seasons found.
    """
    seasons = college_stats[
        (college_stats["player_id"].astype(str) == str(player_id)) &
        (college_stats["college_season"] < draft_year)
    ].copy()
    seasons["_snaps"] = pd.to_numeric(seasons["snap_counts_pass_rush"], errors="coerce").fillna(0)
    seasons = seasons[seasons["_snaps"] >= min_snaps].sort_values("college_season")

    if len(seasons) == 0:
        return {}

    grades = pd.to_numeric(seasons["grades_pass_rush_defense"], errors="coerce")
    win_rates = pd.to_numeric(seasons["pass_rush_win_rate"], errors="coerce")
    pressures = pd.to_numeric(seasons["total_pressures"], errors="coerce")

    valid_grades = grades.dropna()
    feats: dict = {
        "pff_best_pass_rush_grade": float(valid_grades.max()) if len(valid_grades) else np.nan,
        "pff_grade_trend": float(valid_grades.iloc[-1] - valid_grades.iloc[-2]) if len(valid_grades) >= 2 else np.nan,
        "pff_best_win_rate": float(win_rates.dropna().max()) if win_rates.notna().any() else np.nan,
        "pff_career_total_pressures": float(pressures.sum()),
        "pff_seasons_played": float(len(seasons)),
    }

    # Final season stats → rename to training schema
    last = seasons.iloc[-1]
    for raw_col, train_col in PASS_RUSH_TO_TRAINING.items():
        val = last.get(raw_col, np.nan)
        feats[train_col] = float(pd.to_numeric(val, errors="coerce")) if pd.notna(val) else np.nan

    return feats


def load_training_pressures_multiyr(
    nfl_data_dir: Path,
    college_stats: pd.DataFrame,
    big_boards: pd.DataFrame,
    combine: pd.DataFrame | None = None,
    historical_grades: pd.DataFrame | None = None,
    recruiting: pd.DataFrame | None = None,
    team_talent: pd.DataFrame | None = None,
    sos: pd.DataFrame | None = None,
    min_games: int = 16,
    min_snaps: int = 50,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build training data using big boards (for draft class) + multi-year college stats.
    Replaces edge_rusher_dataset.csv as the source of PFF features.
    """
    nfl_stats = aggregate_nfl_career_stats(nfl_data_dir)
    nfl_lookup = nfl_stats.set_index("player_norm")
    draft_ages = load_draft_ages()

    # Name → player_id lookup (most recent season per loose name)
    name_to_id = (
        college_stats.sort_values("college_season", ascending=False)
        .drop_duplicates("player_norm_loose", keep="first")
        .set_index("player_norm_loose")["player_id"]
    )

    rows: list[dict] = []
    targets: list[float] = []

    for _, board_row in big_boards[big_boards["draft_year"] < 2026].iterrows():
        pnorm = board_row["player_norm"]
        draft_year = int(board_row["draft_year"])

        player_id = name_to_id.get(pnorm)
        if player_id is None:
            continue

        feats = _build_multiyr_player_features(player_id, draft_year, college_stats, min_snaps)
        if not feats or "pff_pass_rush_grade" not in feats:
            continue

        career_pressures = nfl_lookup["career_pressures"].get(pnorm, np.nan)
        career_games = nfl_lookup["career_games"].get(pnorm, np.nan)
        if pd.isna(career_pressures) or pd.isna(career_games) or career_games < min_games:
            continue

        last_season = (
            college_stats[
                (college_stats["player_id"].astype(str) == str(player_id)) &
                (college_stats["college_season"] < draft_year)
            ]
            .sort_values("college_season")
            .iloc[-1]
        )

        row = feats.copy()
        row["player_norm"] = pnorm
        row["draft_year_num"] = float(draft_year)
        row["consensus_board_rank"] = float(board_row["big_board_rank"])
        row["team_norm"] = str(last_season.get("team_name", "")).lower().strip()
        rows.append(row)
        targets.append(career_pressures / career_games)

    if not rows:
        return pd.DataFrame(columns=PRESSURES_FEATURE_COLUMNS), pd.Series(dtype=float)

    raw = pd.DataFrame(rows)

    # pre_draft_position_rank = ED rank within draft class by consensus board rank
    raw["pre_draft_position_rank"] = np.nan
    for yr, grp in raw.groupby("draft_year_num"):
        sorted_idx = grp["consensus_board_rank"].sort_values().index
        raw.loc[sorted_idx, "pre_draft_position_rank"] = range(1, len(sorted_idx) + 1)

    raw["draft_age"] = raw["player_norm"].map(draft_ages)

    if recruiting is not None:
        raw = raw.merge(recruiting, on="player_norm", how="left")
    else:
        raw["recruiting_rating"] = np.nan
        raw["recruiting_stars"] = np.nan

    raw["college_year"] = raw["draft_year_num"].astype(int) - 1
    if team_talent is not None:
        tt = team_talent.rename(columns={"year": "college_year", "talent": "team_talent"})
        raw = raw.merge(tt, on=["team_norm", "college_year"], how="left")
    else:
        raw["team_talent"] = np.nan
    if sos is not None:
        raw = raw.merge(sos.rename(columns={"year": "college_year"}), on=["team_norm", "college_year"], how="left")
    else:
        raw["sos_talent"] = np.nan

    raw["pre_draft_grade"] = np.nan
    if historical_grades is not None:
        raw["draft_year_num"] = pd.to_numeric(raw["draft_year_num"])
        g = historical_grades.rename(columns={"draft_year": "draft_year_num"})
        raw = raw.merge(g, on=["player_norm", "draft_year_num"], how="left")
        raw["pre_draft_grade"] = raw["pre_draft_grade"].fillna(pd.to_numeric(raw.get("draft_grade", pd.Series()), errors="coerce"))
        raw = raw.drop(columns=["draft_grade"], errors="ignore")

    raw["combine_ht_in"] = np.nan
    raw["combine_wt"] = np.nan
    if combine is not None:
        joined = _join_combine(raw, combine)
        raw["combine_ht_in"] = joined.get("combine_ht_in", pd.Series(np.nan, index=raw.index))
        raw["combine_wt"] = joined.get("combine_wt", pd.Series(np.nan, index=raw.index))

    raw["is_power_conference"] = np.nan
    for col in BOX_SCORE_FEATURES:
        if col not in raw.columns:
            raw[col] = np.nan

    y = pd.Series(targets, name="pressures_per_game")
    X = _coerce_numeric(raw, PRESSURES_FEATURE_COLUMNS)[PRESSURES_FEATURE_COLUMNS]
    assert len(X) == len(y)
    return X, y


def build_prospect_features(
    prospects_df: pd.DataFrame,
    combine: pd.DataFrame | None = None,
    draft_year: int = 2026,
    conference_col: str | None = None,
    draft_grades: pd.DataFrame | None = None,
    draft_age: float | None = None,
    recruiting: pd.DataFrame | None = None,
    box_scores: pd.DataFrame | None = None,
    team_talent: pd.DataFrame | None = None,
    sos: pd.DataFrame | None = None,
    big_boards: pd.DataFrame | None = None,
    college_stats: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build feature matrix for current-year prospects from a pass_rush_summary CSV.
    Renames raw PFF columns to training schema, adds conference tier, combine,
    scouting grades (from draft_grades DataFrame), and draft age.
    """
    out = prospects_df.copy()
    out = out.rename(columns=PASS_RUSH_TO_TRAINING)

    for c in PFF_FEATURE_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    # Conference tier
    if conference_col and conference_col in out.columns:
        out["is_power_conference"] = encode_conference(out[conference_col])
    else:
        out["is_power_conference"] = np.nan

    # Normalize player name for joins
    out["player_norm"] = _norm_name(out["player"])

    # Box score stats — join from cached CFBD stats for prospects
    for col in BOX_SCORE_FEATURES:
        out[col] = np.nan  # default NaN, overwritten below if box_scores provided

    # Scout draft grades
    if draft_grades is not None:
        grades_deduped = draft_grades.drop_duplicates(subset=["player_norm"], keep="first")
        out = out.merge(grades_deduped, on="player_norm", how="left")
        out["pre_draft_grade"] = pd.to_numeric(out["draft_grade"], errors="coerce")
        out = out.drop(columns=["draft_grade"], errors="ignore")
    else:
        out["pre_draft_grade"] = np.nan

    # Ranking features — from big board for current draft year
    if big_boards is not None:
        board_year = big_boards[big_boards["draft_year"] == draft_year][["player_norm", "big_board_rank"]].copy()
        out["player_norm_loose"] = _norm_name_loose(out["player"])
        board_year["player_norm_loose"] = board_year["player_norm"]
        out = out.merge(board_year[["player_norm_loose", "big_board_rank"]], on="player_norm_loose", how="left")
        # consensus_board_rank = overall rank across all positions (same scale as training big boards)
        out["consensus_board_rank"] = pd.to_numeric(out["big_board_rank"], errors="coerce")
        # pre_draft_position_rank = rank among EDs only (consistent with training data scale)
        board_sorted = out[out["consensus_board_rank"].notna()].sort_values("consensus_board_rank")
        out["pre_draft_position_rank"] = np.nan
        out.loc[board_sorted.index, "pre_draft_position_rank"] = range(1, len(board_sorted) + 1)
        out = out.drop(columns=["player_norm_loose", "big_board_rank"], errors="ignore")
    else:
        out["consensus_board_rank"] = np.nan
        out["pre_draft_position_rank"] = np.nan

    # Draft age — pass a float if known (e.g. from nflreadpy lookup for current class)
    out["draft_age"] = float(draft_age) if draft_age is not None else np.nan

    # Recruiting ratings
    if recruiting is not None:
        out = out.merge(recruiting, on="player_norm", how="left")
    else:
        out["recruiting_rating"] = np.nan
        out["recruiting_stars"] = np.nan

    # Team talent + SOS
    if "team_name" in out.columns:
        out["team_norm"] = out["team_name"].str.lower().str.strip()
        col_year = draft_year - 1
        if team_talent is not None:
            tt = team_talent.rename(columns={"year": "college_year", "talent": "team_talent"})
            tt_year = tt[tt["college_year"] == col_year].drop(columns=["college_year"])
            out = out.merge(tt_year, on="team_norm", how="left")
        else:
            out["team_talent"] = np.nan
        if sos is not None:
            sos_year = sos[sos["year"] == col_year][["team_norm", "sos_talent"]]
            out = out.merge(sos_year, on="team_norm", how="left")
        else:
            out["sos_talent"] = np.nan
    else:
        out["team_talent"] = np.nan
        out["sos_talent"] = np.nan

    # Box scores from CFBD cache
    if box_scores is not None:
        bs = box_scores[box_scores["draft_year"] == draft_year].copy()
        bs = bs.rename(columns={"SACKS": "college_sacks", "TFL": "college_tfl",
            "QB_HUR": "college_qb_hur", "PD": "college_pd", "SOLO": "college_solo_tackles"})
        bs = bs.drop_duplicates(subset=["player_norm"], keep="first")
        keep_cols = ["player_norm"] + [c for c in ["college_sacks","college_tfl","college_qb_hur","college_pd","college_solo_tackles"] if c in bs.columns]
        out = out.merge(bs[keep_cols], on="player_norm", how="left", suffixes=("", "_bs"))
        for col in ["college_sacks","college_tfl","college_qb_hur","college_pd","college_solo_tackles"]:
            if col + "_bs" in out.columns:
                out[col] = out[col].fillna(pd.to_numeric(out[col + "_bs"], errors="coerce"))
                out = out.drop(columns=[col + "_bs"])

    # Competition-adjusted interaction features
    out["grade_x_sos"] = pd.to_numeric(out.get("pff_pass_rush_grade"), errors="coerce") * pd.to_numeric(out.get("sos_talent"), errors="coerce")
    out["pressures_x_sos"] = pd.to_numeric(out.get("pff_total_pressures"), errors="coerce") * pd.to_numeric(out.get("sos_talent"), errors="coerce")
    out["winrate_x_sos"] = pd.to_numeric(out.get("pff_pass_rush_win_rate"), errors="coerce") * pd.to_numeric(out.get("sos_talent"), errors="coerce")

    # Multi-year PFF features from college_stats (keyed by player_id)
    for col in MULTI_YEAR_PFF_FEATURES:
        out[col] = np.nan
    if college_stats is not None and "player_id" in out.columns:
        for idx, row in out.iterrows():
            pid = row.get("player_id")
            if pd.isna(pid):
                continue
            feats = _build_multiyr_player_features(pid, draft_year, college_stats)
            for col in MULTI_YEAR_PFF_FEATURES:
                if col in feats:
                    out.at[idx, col] = feats[col]

    # Combine
    out["draft_year_num"] = float(draft_year)
    if combine is not None:
        out = _join_combine(out, combine)

    cols = feature_cols if feature_cols is not None else TRAINING_FEATURE_COLUMNS
    return _coerce_numeric(out, cols)[cols]