# Soccer Data Analysis Hackathon

A comprehensive data analysis project for the Soccer Data Analysis Hackathon, focusing on professional soccer shot data analysis.

## Project structure

```
soccer-data-analysis-hackathon/
├── q1_soccer_shots/            # Soccer shots data analysis
├── q2_soccer_goal_probability/ # Goal probability prediction model
├── q3_player_scout_report/     # Player analysis and scout report
└── q4_match_analysis/          # Match analysis with xG comparison
```

## Questions overview

### Q1: Soccer Shots Analysis

**Problem**: Analyze soccer shot data to answer key questions about players and shots.

**Solution**:
- Load and process shot data from CSV
- Calculate player statistics and shot metrics
- Output: Text file with answers to 4 questions

**Key concepts**: Data aggregation, conversion rates, Euclidean distance

**Tech stack**: Pandas, NumPy

---

### Q2: Soccer Goal Probability Model

**Problem**: Build a model to predict the probability of a shot resulting in a goal.

**Solution**:
- Preprocess shot data: encode categoricals, select features
- Train Random Forest classifier on training data
- Predict goal probabilities for test data
- Output: CSV with prediction probabilities

**Key concepts**: Machine learning, classification, probability prediction

**Tech stack**: Pandas, NumPy, scikit-learn

---

### Q3: Player Scout Report - Top Performers Analysis

**Problem**: Identify the top 5 shot-takers using the Q2 model and create a professional scout report.

**Solution**:
- Calculate Expected Goals (xG) using the Q2 model
- Compute advanced metrics: conversion rate, overperformance, efficiency score
- Identify top 5 players based on combined metrics
- Generate professional PDF report with comprehensive visualizations

**Key concepts**: Expected Goals (xG), player valuation, advanced analytics, data visualization

**Tech stack**: Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, ReportLab

---

### Q4: Match Analysis - Bench (نیمکت)

**Problem**: Analyze a real soccer match using event and tracking data to determine which team deserved to win.

**Solution**:
- Parse Metrica Sports sample match data (event and tracking data)
- Extract all shots from the match
- Apply Q2 goal probability model to calculate xG for each shot
- Compare expected goals between teams
- Generate professional PDF analysis report with match verdict

**Key concepts**: Event data analysis, tracking data, xG comparison, match analytics

**Tech stack**: Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, ReportLab

## Getting started

1. Clone the repository
2. Navigate to the question directory
3. Install dependencies: `pip install -r requirements.txt`
4. Run the analysis: `python submit.py`

## Author

Implemented by: Alireza Sepehri