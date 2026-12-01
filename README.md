# NBA Playoff Prediction Using Logistic Regression

## Project Overview

This project develops a machine-learning system that predicts NBA playoff game outcomes using historical team statistics. The system estimates the probability that the home team will win a playoff game and can later be extended to simulate complete playoff brackets.

The project uses regular-season team statistics to create matchup features. For each playoff game, the model compares the home team and away team by calculating the difference between their regular-season statistics.

The initial machine-learning model is logistic regression. A simple higher-win-percentage prediction rule is planned as a baseline for comparison.

## Machine-Learning Task

The project treats playoff prediction as a binary classification problem.

The target variable is:

- `home_win = 1`: the home team won
- `home_win = 0`: the away team won

The model uses matchup-difference features such as:

- Difference in regular-season wins
- Difference in win percentage
- Difference in points per game
- Difference in field-goal percentage
- Difference in three-point percentage
- Difference in rebounds
- Difference in assists
- Difference in turnovers
- Difference in steals and blocks
- Difference in average point differential
- Difference in estimated team ranking

## Dataset

The dataset contains historical regular-season and playoff data from the 2010–11 through 2023–24 NBA seasons.

The data was collected from the following GitHub repository:

https://github.com/NocturneBear/NBA-Data-2010-2024

The acquisition script downloads the regular-season and playoff CSV files, aggregates regular-season statistics by team and season, and creates the final matchup-level training dataset.

The processed data includes approximately:

- 420 team-season records
- 1,170 playoff-game records
- 17 model features

## How to use
1. Install dependencies
`pip install -r requirements.txt`
2. Acquire dataset by running `acquire_nba_training_dataset.py`
3. Run the training notebook `NBA_Game_Prediction.py`
4. Run the demo `nba_playoff_prediction_demo.py`
5. Open browser and enter `http://127.0.0.1:7860` to view demo
6. Select two teams and year to get prediction.