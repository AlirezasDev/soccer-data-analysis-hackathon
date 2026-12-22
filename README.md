# Soccer Data Analysis Hackathon

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20Pandas-orange.svg)]()

Four end-to-end football analytics and machine learning solutions developed for the Soccer Data Analysis Hackathon, spanning exploratory shot analytics, Random Forest goal-probability (xG) modeling, automated PDF scouting reports, and Metrica Sports match-level evaluation.

## Problem & Dataset

- **Q1 (`q1_soccer_shots`):** Shot volume, conversion rates, and Euclidean distance analysis from structured shot CSV data.
- **Q2 (`q2_soccer_goal_probability`):** Binary classification predicting goal probability (expected goals / xG) from spatial and contextual shot features.
- **Q3 (`q3_player_scout_report`):** Multi-metric player profiling and automated PDF scouting report generation for top-5 players.
- **Q4 (`q4_match_analysis`):** Event-level match analysis and xG performance comparison producing visual charts and a match report.

## Methodology & Pipeline

| Module | Method & Implementation | Primary Output |
|---|---|---|
| `q1_soccer_shots/submit.py` | Pandas aggregation, conversion rates, Euclidean distance calculations | Structured answers file |
| `q2_soccer_goal_probability/submit.py` | Feature engineering + `scikit-learn` classification model for goal probability | Predicted goal probabilities |
| `q3_player_scout_report/submit.py` | Player clustering/ranking, Matplotlib/Seaborn charts embedded via ReportLab | `scout_report.pdf` |
| `q4_match_analysis/submit.py` | Event-stream xG modeling, momentum plots, and automated match report | `match_analysis.png`, `match_report.pdf` |

## Evaluation & Results

Generated visual and PDF deliverables are checked into the repository:
- Player Scouting Report: `q3_player_scout_report/scout_report.pdf`
- Match Analysis Chart & Report: `q4_match_analysis/match_analysis.png`, `q4_match_analysis/match_report.pdf`

<!-- TODO: Add validation ROC-AUC / Brier score table for the Q2 goal probability model -->

## Tech Stack & Reproducibility

Each problem directory contains an isolated `requirements.txt` and `submit.py` entry point (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `reportlab`).

```bash
git clone https://github.com/AlirezasDev/soccer-data-analysis-hackathon.git
cd soccer-data-analysis-hackathon

# Example: run any question independently
cd q2_soccer_goal_probability
pip install -r requirements.txt
python submit.py
```

## Project Structure

```text
soccer-data-analysis-hackathon/
├── q1_soccer_shots/               # Shot statistics & spatial distance metrics
├── q2_soccer_goal_probability/    # Goal probability (xG) ML model
├── q3_player_scout_report/        # Automated top-5 player PDF scout report
├── q4_match_analysis/             # Event-data xG match analysis & charts
└── README.md
```

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
