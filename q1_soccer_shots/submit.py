"""
Question 1: Soccer Shots Analysis
Analysis of soccer shot data to answer key questions.
"""
# Implement by: Alireza Sepehri

import pandas as pd
import numpy as np

def main():
    """
    Main function to load data, perform analysis, and generate output.txt.
    """
    print("Loading dataset...")
    df = pd.read_csv('train.csv')

    # Question 1: Number of unique players
    num_players = df['playerId'].nunique()
    print(f"Number of players: {num_players}")

    # Question 2: Player with most goals
    goals = df[df['outcome'] == 'گُل']['playerId'].value_counts()
    top_scorer = goals.idxmax()
    print(f"Top scorer: {top_scorer}")

    # Question 3: Players with highest and lowest conversion rates
    total_shots = df['playerId'].value_counts()
    goals_count = df[df['outcome'] == 'گُل']['playerId'].value_counts()
    conversion_rate = goals_count / total_shots
    conversion_rate = conversion_rate.fillna(0)
    max_rate_player = conversion_rate.idxmax()
    min_rate_player = conversion_rate.idxmin()
    print(f"Highest conversion: {max_rate_player}, Lowest: {min_rate_player}")

    # Question 4: Maximum Euclidean distance
    df['distance'] = np.sqrt(df['x']**2 + df['y']**2)
    max_dist = int(df['distance'].max())
    print(f"Max distance: {max_dist}")

    # Write output.txt
    with open('output.txt', 'w') as f:
        f.write(f"{num_players}\n")
        f.write(f"{top_scorer}\n")
        f.write(f"{max_rate_player},{min_rate_player}\n")
        f.write(f"{max_dist}\n")

    print("output.txt generated successfully!")

if __name__ == "__main__":
    main()