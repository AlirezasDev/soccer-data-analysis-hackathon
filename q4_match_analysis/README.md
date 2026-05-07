# Question 4: Match Analysis - Bench (نیمکت)

This project analyzes a real soccer match using event and tracking data.

## Problem

Analyze a real match (Sample Game 2 from Metrica Sports) using:
- Event data (shots, passes, other events)
- Tracking data (player and ball positions)
- Q2 goal probability model

Determine which team deserved to win based on expected goals (xG).

## Solution

- Download and parse Metrica Sports sample data
- Extract all shots and reconstruct shot situations
- Apply Q2 goal probability model to calculate xG for each team
- Visualize shot maps and expected goals
- Generate professional PDF analysis report

## Implementation

Uses pandas for data processing, matplotlib for visualizations, reportlab for PDF generation.

## Key Metrics

- **Expected Goals (xG)**: Using Q2 model predictions for each shot
- **Shot Analysis**: Type, location, defensive pressure
- **Team Comparison**: xG for Away team (Captain Tsubasa) vs Home team

## Files

- `submit.py`: Match analysis and report generation
- Downloaded from Metrica Sports sample data