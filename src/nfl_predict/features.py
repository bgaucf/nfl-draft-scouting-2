"""Feature names and column mapping between raw pass-rush CSVs and training schema."""

from pathlib import Path

# Single-season college PFF features (the player's last/best college season)
PFF_FEATURE_COLUMNS: list[str] = [
    "pff_pass_rush_grade",  # r=0.32 with NFL pressures/season — strongest single feature
    "pff_pass_rush_win_rate",
    "pff_prp",              # pressure rate per opportunity
    "pff_tps_pr_win_rate",  # true pass set win rate
    "pff_tps_prp",
    "pff_total_pressures",
    "pff_sacks",
    "pff_hurries",
    "pff_games",
    "pff_pass_rush_opps",
    "pff_pass_rush_pct",
    "pff_snaps_pass_rush",
]

# ESPN/CFBD box score stats (100% coverage in training data)
BOX_SCORE_FEATURES: list[str] = [
    "college_sacks",
    "college_tfl",
    "college_qb_hur",
    "college_pd",
    "college_solo_tackles",
    "sack_share_of_tackles",
    "hurries_per_sack",
    "hurries_per_tfl",
]

# Conference strength tier (1 = Power 4, 0 = Group of 5 / FCS)
CONFERENCE_FEATURES: list[str] = ["is_power_conference"]

# Pre-draft scouting signals  (r=0.42, -0.34, -0.21 with NFL pressures/season)
SCOUTING_FEATURES: list[str] = [
    "pre_draft_grade",            # CFBD scouting grade (20–95 scale); r=0.417
    "pre_draft_position_rank",    # position rank among EDs in draft class (1=best ED)
    "consensus_board_rank",       # overall prospect rank across all positions (big board)
    "draft_age",                  # age at draft; r=-0.206
    "recruiting_rating",          # 247Sports composite rating (0-1 scale)
    "recruiting_stars",           # 247Sports star rating (1-5)
    "team_talent",                # team talent composite (proxy for competition level)
    "sos_talent",                 # avg opponent talent rating (true strength of schedule)
]

# Physical measurables + combine drills
COMBINE_FEATURE_COLUMNS: list[str] = [
    "combine_ht_in",
    "combine_wt",
    "combine_forty",      # 40-yard dash (88% coverage for EDs)
    "combine_vertical",   # vertical jump in inches (76%)
    "combine_broad_jump", # broad jump in inches (76%)
    "combine_bench",      # bench press reps (67%)
    "combine_cone",       # 3-cone drill (56%)
    "combine_shuttle",    # shuttle run (58%)
]

# Multi-year PFF features (best season + trend across college career)
MULTI_YEAR_PFF_FEATURES: list[str] = [
    "pff_best_pass_rush_grade",      # peak grade across all college seasons
    "pff_grade_trend",               # last season grade minus previous season grade
    "pff_best_win_rate",             # peak pass rush win rate
    "pff_career_total_pressures",    # total pressures across all college seasons
    "pff_seasons_played",            # number of seasons with >= 50 snaps
]

# All features (used by draft overall model)
TRAINING_FEATURE_COLUMNS: list[str] = (
    PFF_FEATURE_COLUMNS + CONFERENCE_FEATURES + SCOUTING_FEATURES + COMBINE_FEATURE_COLUMNS
)

# Competition-adjusted interaction features (grade/pressures/winrate × strength of schedule)
SOS_INTERACTION_FEATURES: list[str] = [
    "grade_x_sos",
    "pressures_x_sos",
    "winrate_x_sos",
]

# Pressures model: excludes consensus_board_rank (sparse), adds SOS interactions
PRESSURES_FEATURE_COLUMNS: list[str] = (
    [c for c in TRAINING_FEATURE_COLUMNS if c != "consensus_board_rank"]
    + SOS_INTERACTION_FEATURES
)

# edge_rusher_dataset.csv box score column -> training column name
DATASET_BOX_SCORE_MAP: dict[str, str] = {
    "SACKS": "college_sacks",
    "TFL": "college_tfl",
    "QB HUR": "college_qb_hur",
    "PD": "college_pd",
    "SOLO": "college_solo_tackles",
}

# pass_rush_summary*.csv raw column -> training column name
PASS_RUSH_TO_TRAINING: dict[str, str] = {
    "player_game_count": "pff_games",
    "grades_pass_rush_defense": "pff_pass_rush_grade",
    "hurries": "pff_hurries",
    "pass_rush_opp": "pff_pass_rush_opps",
    "pass_rush_percent": "pff_pass_rush_pct",
    "pass_rush_win_rate": "pff_pass_rush_win_rate",
    "prp": "pff_prp",
    "sacks": "pff_sacks",
    "snap_counts_pass_rush": "pff_snaps_pass_rush",
    "total_pressures": "pff_total_pressures",
    "true_pass_set_pass_rush_win_rate": "pff_tps_pr_win_rate",
    "true_pass_set_prp": "pff_tps_prp",
}

POWER_CONFERENCES: frozenset[str] = frozenset({
    "SEC", "Big Ten", "ACC", "Pac-12", "Big 12",
    "Big Ten Conference", "Atlantic Coast Conference",
    "Southeastern Conference", "Big 12 Conference",
})

EDGE_LIKE_POSITIONS: frozenset[str] = frozenset({"ED", "DI", "LB"})


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]