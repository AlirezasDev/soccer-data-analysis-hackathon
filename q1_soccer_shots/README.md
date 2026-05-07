# Question 1: Soccer Shots Analysis

This project analyzes soccer shot data from the previous season to answer key questions about players and shots.

## Problem

Given a dataset of shots from football matches (train.csv), answer the following questions:

1. How many players are there in the dataset?
2. Which player scored the most goals?
3. Which players have the highest and lowest shot-to-goal conversion rates?
4. What is the Euclidean distance of the farthest shot from the goal center (integer part only)?

Note: Own goals are not considered as goals for the shooter.

## Solution

- Load the data using pandas
- Perform aggregations and calculations to answer each question
- Output results to output.txt

## Implementation

Uses pandas for data manipulation and numpy for distance calculations.

## Files

- `submit.py`: Contains the analysis code
- `train.csv`: Training data with shot information