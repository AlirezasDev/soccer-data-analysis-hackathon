# Question 2: Soccer Goal Probability Model

This project builds a machine learning model to predict the probability of a shot resulting in a goal, based on shot characteristics.

## Problem

Given soccer shot data (train.csv), build a model that predicts the probability of a goal (0-1) for each shot in test.csv. The model must be independent of player and match IDs.

Note: Own goals are considered as goals for the shot.

## Solution

- Preprocess data: Encode categorical features, select relevant columns
- Train a Random Forest classifier on training data
- Predict probabilities on test data
- Output: CSV file with prediction probabilities

## Implementation

Uses scikit-learn for preprocessing and modeling, pandas for data handling.

## Files

- `submit.py`: Contains the model training and prediction code
- `train.csv`: Training data
- `test.csv`: Test data for predictions