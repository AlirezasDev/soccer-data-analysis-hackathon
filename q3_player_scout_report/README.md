# Question 3: Player Scout Report - Top Performers Analysis

This project creates a comprehensive scout report identifying the top 5 shot-takers based on advanced metrics.

## Problem

Using the Q2 goal probability model and Q1 data analysis, identify the 5 best shot-takers in the league that Captain Tsubasa's team could recruit. Present findings in a professional PDF report.

## Solution

- Load training data and apply Q2 goal probability model
- Calculate advanced metrics for each player:
  - Expected Goals (xG) using model predictions
  - Actual goals scored
  - Conversion rate
  - Shot efficiency
  - Risk-adjusted performance
- Identify top 5 players based on combined metrics
- Generate professional PDF report with visualizations

## Implementation

Uses pandas for analysis, matplotlib/seaborn for visualization, reportlab for PDF generation.

## Key Metrics

- **Expected Goals (xG)**: Sum of predicted goal probabilities per player
- **Actual Goals**: Count of shots resulting in goals
- **Overperformance**: Goals - xG
- **Conversion Rate**: Goals / Total Shots
- **Shot Frequency**: Number of shots taken

## Files

- `submit.py`: Contains analysis and PDF generation
- `train.csv`: Training data