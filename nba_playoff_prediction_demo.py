from pathlib import Path

import gradio as gr
import joblib
import pandas as pd


# -------------------------------------------------------------------
# File paths
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "output"
    / "nba_logistic_regression_model.joblib"
)

STATS_PATH = (
    BASE_DIR
    / "data"
    / "team_season_stats.csv"
)


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not STATS_PATH.exists():
    raise FileNotFoundError(
        f"Team statistics file not found: {STATS_PATH}"
    )


# -------------------------------------------------------------------
# Load model and data
# -------------------------------------------------------------------

model = joblib.load(MODEL_PATH)
team_stats = pd.read_csv(STATS_PATH)


# -------------------------------------------------------------------
# Features used during training
# -------------------------------------------------------------------

base_features = [
    "wins",
    "losses",
    "win_pct",
    "points_per_game",
    "field_goal_pct",
    "three_point_pct",
    "free_throw_pct",
    "rebounds_per_game",
    "assists_per_game",
    "turnovers_per_game",
    "steals_per_game",
    "blocks_per_game",
    "plus_minus",
    "off_rating",
    "def_rating",
    "net_rating",
    "seed_proxy",
]

feature_columns = [
    f"diff_{feature}"
    for feature in base_features
]


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def get_teams(season):
    """Return teams available during a selected season."""

    season_data = team_stats[
        team_stats["season"] == season
    ]

    return sorted(
        season_data["team_name"].unique()
    )


def create_matchup_features(season, home_team, away_team):
    """
    Create matchup features using:

    home team statistic - away team statistic
    """

    season_data = team_stats[
        team_stats["season"] == season
    ]

    home_rows = season_data[
        season_data["team_name"] == home_team
    ]

    away_rows = season_data[
        season_data["team_name"] == away_team
    ]

    if home_rows.empty:
        raise ValueError(
            f"{home_team} is not available during {season}."
        )

    if away_rows.empty:
        raise ValueError(
            f"{away_team} is not available during {season}."
        )

    home = home_rows.iloc[0]
    away = away_rows.iloc[0]

    matchup_features = {
        f"diff_{feature}": (
            home[feature] - away[feature]
        )
        for feature in base_features
    }

    input_data = pd.DataFrame([matchup_features])

    # Make sure the order matches model training.
    input_data = input_data[feature_columns]

    return input_data


def update_team_dropdowns(season):
    """Update team choices when the season changes."""

    teams = get_teams(season)

    if len(teams) < 2:
        return (
            gr.Dropdown(
                choices=teams,
                value=teams[0] if teams else None,
                label="Home Team",
            ),
            gr.Dropdown(
                choices=teams,
                value=teams[0] if teams else None,
                label="Away Team",
            ),
        )

    return (
        gr.Dropdown(
            choices=teams,
            value=teams[0],
            label="Home Team",
        ),
        gr.Dropdown(
            choices=teams,
            value=teams[1],
            label="Away Team",
        ),
    )


def predict_winner(season, home_team, away_team):
    """Predict the winner and display win probabilities."""

    if home_team == away_team:
        return (
            {},
            "Please select two different teams."
        )

    try:
        input_data = create_matchup_features(
            season=season,
            home_team=home_team,
            away_team=away_team,
        )

        probabilities = model.predict_proba(input_data)[0]

        # The model was trained with:
        # 0 = away team win
        # 1 = home team win
        away_probability = float(probabilities[0])
        home_probability = float(probabilities[1])

        predicted_winner = (
            home_team
            if home_probability >= 0.5
            else away_team
        )

        probability_results = {
            home_team: home_probability,
            away_team: away_probability,
        }

        winner_message = f"""
## Predicted Winner: {predicted_winner}

**Season:** {season}

**Matchup:** {home_team} vs. {away_team}

**{home_team} win probability:** {home_probability:.2%}

**{away_team} win probability:** {away_probability:.2%}
"""

        return (
            probability_results,
            winner_message,
        )

    except Exception as error:
        return (
            {},
            f"Error: {error}"
        )


# -------------------------------------------------------------------
# Create the compact Gradio interface
# -------------------------------------------------------------------

seasons = sorted(
    team_stats["season"].unique()
)

default_season = seasons[-1]
default_teams = get_teams(default_season)

custom_css = """
.gradio-container {
    max-width: 1000px !important;
    margin: auto;
}

#prediction-results {
    min-height: 150px;
}
"""

with gr.Blocks() as demo:

    gr.Markdown(
        """
        # NBA Playoff Game Predictor

        Select a season and two teams to predict the playoff winner.
        """
    )

    # Inputs displayed side by side
    with gr.Row():
        season_dropdown = gr.Dropdown(
            choices=seasons,
            value=default_season,
            label="Season",
            scale=1,
        )

        home_dropdown = gr.Dropdown(
            choices=default_teams,
            value=default_teams[0],
            label="Home Team",
            scale=2,
        )

        away_dropdown = gr.Dropdown(
            choices=default_teams,
            value=default_teams[1],
            label="Away Team",
            scale=2,
        )

        predict_button = gr.Button(
            value="Predict Winner",
            variant="primary",
            scale=1,
        )

    # Results displayed side by side
    with gr.Row(elem_id="prediction-results"):

        probability_output = gr.Label(
            label="Win Probabilities",
            scale=1,
        )

        winner_output = gr.Markdown(
            value="Select teams and click **Predict Winner**.",
            scale=1,
        )

    # Update team choices when the season changes
    season_dropdown.change(
        fn=update_team_dropdowns,
        inputs=season_dropdown,
        outputs=[
            home_dropdown,
            away_dropdown,
        ],
    )

    # Generate prediction
    predict_button.click(
        fn=predict_winner,
        inputs=[
            season_dropdown,
            home_dropdown,
            away_dropdown,
        ],
        outputs=[
            probability_output,
            winner_output,
        ],
    )


# -------------------------------------------------------------------
# Launch the application
# -------------------------------------------------------------------

if __name__ == "__main__":
    demo.launch()