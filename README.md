# Soccer Data Analysis Hackathon

A comprehensive data analysis project for the Soccer Data Analysis Hackathon, focusing on professional soccer shot data analysis.

## Project structure

```
soccer-data-analysis-hackathon/
├── q1_soccer_shots/            # Soccer shots data analysis
└── q2_soccer_goal_probability/ # Goal probability prediction model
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

## Getting started

1. Clone the repository
2. Navigate to the question directory
3. Install dependencies: `pip install -r requirements.txt`
4. Run the analysis: `python submit.py`

## Author

Implemented by: Alireza Sepehri