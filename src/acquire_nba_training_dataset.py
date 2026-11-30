"""
Acquire and build an NBA playoff prediction dataset.

Outputs:
    data/team_season_stats.csv
        One row per team and season using regular-season statistics.

    data/playoff_games.csv
        One row per playoff game with home/away teams and the winner.

    data/champions.csv
        Historical NBA champions used for evaluating predicted champions.

    data/nba_playoff_training.csv
        One row per playoff game. Features are computed as Team A minus Team B
        using only regular-season statistics from that same season. The target
        is 1 when Team A won and 0 when Team B won.

Install:
    pip install pandas numpy tqdm

Run:
    python acquire_nba_training_dataset.py

The data source is a static GitHub repository rather than the live NBA Stats
API. This makes the notebook reproducible from Google Colab, where direct
requests to stats.nba.com may time out.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(values, desc=None):
        """Fallback progress wrapper if tqdm is not installed."""
        if desc:
            print(desc)
        return values


# ----------------------------- Configuration -----------------------------

FIRST_SEASON = 2010
LAST_SEASON = 2023       # Static source currently covers through 2023-24.
OUTPUT_DIR = Path("data")

DATA_SOURCE_BASE = (
    "https://raw.githubusercontent.com/NocturneBear/"
    "NBA-Data-2010-2024/main/"
)


# These champions correspond to the season ending in the listed year.
# Example: 2023 means the 2022-23 season.
CHAMPIONS_BY_SEASON = {
    "2010-11": "Dallas Mavericks",
    "2011-12": "Miami Heat",
    "2012-13": "Miami Heat",
    "2013-14": "San Antonio Spurs",
    "2014-15": "Golden State Warriors",
    "2015-16": "Cleveland Cavaliers",
    "2016-17": "Golden State Warriors",
    "2017-18": "Golden State Warriors",
    "2018-19": "Toronto Raptors",
    "2019-20": "Los Angeles Lakers",
    "2020-21": "Milwaukee Bucks",
    "2021-22": "Golden State Warriors",
    "2022-23": "Denver Nuggets",
    "2023-24": "Boston Celtics",
    "2024-25": "Oklahoma City Thunder",
}


def season_string(first_year: int) -> str:
    """Convert 2022 to the NBA season string 2022-23."""
    return f"{first_year}-{str(first_year + 1)[-2:]}"


def clean_column_names(data: pd.DataFrame) -> pd.DataFrame:
    """Make API column names easier to work with."""
    result = data.copy()
    result.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in result.columns
    ]
    return result


def find_column(data: pd.DataFrame, *names: str) -> str:
    """Return the first available column name from several possible names."""
    for name in names:
        if name in data.columns:
            return name
    raise KeyError(f"None of these columns were found: {names}")


# ------------------------- Regular-season features ------------------------

def download_regular_season_stats(seasons: list[str]) -> pd.DataFrame:
    """Download and aggregate static regular-season team game totals."""
    url = DATA_SOURCE_BASE + "regular_season_totals_2010_2024.csv"
    raw = clean_column_names(pd.read_csv(url))
    raw = raw[raw["season_year"].isin(seasons)].copy()

    numeric_columns = [
        "fg_pct", "fg3_pct", "ft_pct", "oreb", "dreb", "reb", "ast",
        "tov", "stl", "blk", "pts", "plus_minus",
    ]
    for column in numeric_columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    raw["win"] = (raw["wl"] == "W").astype(int)
    raw["loss"] = (raw["wl"] == "L").astype(int)
    raw["points_allowed"] = raw["pts"] - raw["plus_minus"]

    grouped = raw.groupby(
        ["season_year", "team_id", "team_name"],
        as_index=False,
    )
    stats = grouped.agg(
        wins=("win", "sum"),
        losses=("loss", "sum"),
        win_pct=("win", "mean"),
        points_per_game=("pts", "mean"),
        field_goal_pct=("fg_pct", "mean"),
        three_point_pct=("fg3_pct", "mean"),
        free_throw_pct=("ft_pct", "mean"),
        rebounds_per_game=("reb", "mean"),
        assists_per_game=("ast", "mean"),
        turnovers_per_game=("tov", "mean"),
        steals_per_game=("stl", "mean"),
        blocks_per_game=("blk", "mean"),
        plus_minus=("plus_minus", "mean"),
        points_allowed_per_game=("points_allowed", "mean"),
    ).rename(columns={"season_year": "season"})

    # These are transparent game-total approximations, not proprietary ratings.
    stats["off_rating"] = stats["points_per_game"]
    stats["def_rating"] = stats["points_allowed_per_game"]
    stats["net_rating"] = stats["plus_minus"]
    stats["pace"] = np.nan
    return stats


def select_training_features(stats: pd.DataFrame) -> pd.DataFrame:
    """Select and normalize the regular-season features used by the model."""
    # Column names are lower-case after clean_column_names(). Some NBA API
    # versions use slightly different names, so we support common variants.
    desired_columns = {
        "team_id": ("team_id",),
        "team_name": ("team_name",),
        "wins": ("wins", "w"),
        "losses": ("losses", "l"),
        "win_pct": ("win_pct", "w_pct"),
        "points_per_game": ("points_per_game", "pts"),
        "field_goal_pct": ("field_goal_pct", "fg_pct"),
        "three_point_pct": ("three_point_pct", "fg3_pct"),
        "free_throw_pct": ("free_throw_pct", "ft_pct"),
        "rebounds_per_game": ("rebounds_per_game", "reb"),
        "assists_per_game": ("assists_per_game", "ast"),
        "turnovers_per_game": ("turnovers_per_game", "tov"),
        "steals_per_game": ("steals_per_game", "stl"),
        "blocks_per_game": ("blocks_per_game", "blk"),
        "plus_minus": ("plus_minus",),
        "off_rating": ("off_rating",),
        "def_rating": ("def_rating",),
        "net_rating": ("net_rating",),
        "pace": ("pace",),
    }

    selected = {}
    missing = []
    for output_name, possible_names in desired_columns.items():
        try:
            selected[output_name] = find_column(stats, *possible_names)
        except KeyError:
            missing.append(output_name)

    if missing:
        print("Warning: these features were not available and will be omitted:")
        print(missing)

    columns_to_keep = ["season"] + list(selected.values())
    features = stats[columns_to_keep].copy()
    features = features.rename(
        columns={source: target for target, source in selected.items()}
    )

    # NBA team IDs are integers, but strings make merges more reliable.
    features["team_id"] = features["team_id"].astype(str)

    # Add a simple within-season seed approximation using win percentage.
    # This is intentionally called seed_proxy because official conference
    # seeding requires a separate standings endpoint and tiebreaker handling.
    features["seed_proxy"] = features.groupby("season")["win_pct"].rank(
        ascending=False,
        method="first",
    )

    return features


# ---------------------------- Playoff outcomes ----------------------------

def infer_playoff_round(game_id: str) -> str:
    """Infer the playoff round from the NBA game ID series component."""
    digits = re.sub(r"\D", "", str(game_id))

    # NBA playoff IDs generally look like 0042200101:
    # 004 = playoffs, 22 = season ending year, 01 = series, 01 = game.
    if len(digits) >= 4:
        series_number = int(digits[-4:-2])
        if series_number <= 4:
            return "First Round"
        if series_number <= 8:
            return "Conference Semifinals"
        if series_number <= 10:
            return "Conference Finals"
        if series_number == 11:
            return "Finals"

    return "Unknown"


def download_playoff_games(seasons: list[str]) -> pd.DataFrame:
    """Download static playoff team logs and convert paired rows into games."""
    url = DATA_SOURCE_BASE + "play_off_totals_2010_2024.csv"
    all_logs = clean_column_names(pd.read_csv(url))
    all_logs = all_logs[all_logs["season_year"].isin(seasons)].copy()
    all_logs["team_id"] = all_logs["team_id"].astype(str)
    all_logs["game_id"] = all_logs["game_id"].astype(str)
    all_logs["pts"] = pd.to_numeric(all_logs["pts"], errors="coerce")

    all_games: list[pd.DataFrame] = []

    for season in tqdm(seasons, desc="Processing playoff game logs"):
        logs = all_logs[all_logs["season_year"] == season].copy()
        if logs.empty:
            print(f"No playoff games returned for {season}; skipping.")
            continue

        # Each game appears twice: once for each team. Build one row per game
        # from the home row and away row.
        logs["season"] = season
        logs["is_away"] = logs["matchup"].str.contains("@", na=False)

        rows = []
        for game_id, game_rows in logs.groupby("game_id"):
            if len(game_rows) < 2:
                continue

            home_rows = game_rows[~game_rows["is_away"]]
            away_rows = game_rows[game_rows["is_away"]]

            # Most NBA game logs identify one team with "@". For unusual
            # neutral-site games, fall back to the first two rows.
            if len(home_rows) == 1 and len(away_rows) == 1:
                home = home_rows.iloc[0]
                away = away_rows.iloc[0]
            else:
                home = game_rows.iloc[0]
                away = game_rows.iloc[1]

            if home["wl"] == "W":
                winner = home["team_name"]
            elif away["wl"] == "W":
                winner = away["team_name"]
            else:
                continue

            rows.append({
                "season": season,
                "game_id": game_id,
                "game_date": home.get("game_date", np.nan),
                "home_team_id": home["team_id"],
                "home_team": home["team_name"],
                "away_team_id": away["team_id"],
                "away_team": away["team_name"],
                "home_score": home.get("pts", np.nan),
                "away_score": away.get("pts", np.nan),
                "winner": winner,
                "round": infer_playoff_round(game_id),
            })

        all_games.append(pd.DataFrame(rows))

    if not all_games:
        raise RuntimeError("No playoff games were downloaded.")

    games = pd.concat(all_games, ignore_index=True)
    games = games.drop_duplicates(subset=["season", "game_id"])
    return games


# ------------------------ Build the training table ------------------------

def build_matchup_training_data(
    team_features: pd.DataFrame,
    playoff_games: pd.DataFrame,
) -> pd.DataFrame:
    """Create one supervised-learning row per playoff game."""
    feature_columns = [
        column for column in team_features.columns
        if column not in {"season", "team_id", "team_name"}
    ]

    left = team_features.rename(
        columns={
            "team_id": "home_team_id",
            "team_name": "home_team_from_stats",
            **{
                column: f"home_{column}"
                for column in feature_columns
            },
        }
    )
    right = team_features.rename(
        columns={
            "team_id": "away_team_id",
            "team_name": "away_team_from_stats",
            **{
                column: f"away_{column}"
                for column in feature_columns
            },
        }
    )

    matchup_data = playoff_games.merge(
        left,
        on=["season", "home_team_id"],
        how="inner",
    ).merge(
        right,
        on=["season", "away_team_id"],
        how="inner",
    )

    # Difference features are compact and work naturally with classifiers.
    # Each feature is home team minus away team.
    for column in feature_columns:
        matchup_data[f"diff_{column}"] = (
            matchup_data[f"home_{column}"]
            - matchup_data[f"away_{column}"]
        )

    matchup_data["home_win"] = (
        matchup_data["winner"] == matchup_data["home_team"]
    ).astype(int)

    # The home team is not necessarily a true home team in every playoff game,
    # but this flag captures the home/away information returned by the API.
    matchup_data["home_court"] = 1

    output_columns = [
        "season",
        "game_id",
        "game_date",
        "home_team_id",
        "home_team",
        "away_team_id",
        "away_team",
        "home_score",
        "away_score",
        "winner",
        "round",
        "home_win",
        "home_court",
    ] + [f"diff_{column}" for column in feature_columns]

    training = matchup_data[output_columns].copy()
    training = training.sort_values(["season", "game_date", "game_id"])
    return training.reset_index(drop=True)


def save_outputs(
    team_features: pd.DataFrame,
    playoff_games: pd.DataFrame,
    training_data: pd.DataFrame,
    seasons: list[str],
) -> None:
    """Save all CSV files used by the project."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    champions = pd.DataFrame({
        "season": seasons,
        "champion": [CHAMPIONS_BY_SEASON.get(season, "") for season in seasons],
    })

    team_features.to_csv(OUTPUT_DIR / "team_season_stats.csv", index=False)
    playoff_games.to_csv(OUTPUT_DIR / "playoff_games.csv", index=False)
    champions.to_csv(OUTPUT_DIR / "champions.csv", index=False)
    training_data.to_csv(
        OUTPUT_DIR / "nba_playoff_training.csv",
        index=False,
    )


def main() -> None:
    seasons = [
        season_string(first_year)
        for first_year in range(FIRST_SEASON, LAST_SEASON + 1)
    ]

    print(f"Collecting seasons: {seasons[0]} through {seasons[-1]}")
    print("This may take several minutes because the NBA API is rate-limited.")

    raw_stats = download_regular_season_stats(seasons)
    team_features = select_training_features(raw_stats)
    playoff_games = download_playoff_games(seasons)
    training_data = build_matchup_training_data(team_features, playoff_games)

    save_outputs(
        team_features=team_features,
        playoff_games=playoff_games,
        training_data=training_data,
        seasons=seasons,
    )

    print("\nDataset creation complete.")
    print(f"Team-season rows: {len(team_features):,}")
    print(f"Playoff-game rows: {len(playoff_games):,}")
    print(f"Training rows: {len(training_data):,}")
    print("\nFiles saved in the data/ directory:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"  - {path}")

    missing_champions = [
        season for season in seasons
        if not CHAMPIONS_BY_SEASON.get(season)
    ]
    if missing_champions:
        print("\nWarning: champions are missing for:", missing_champions)


if __name__ == "__main__":
    main()
