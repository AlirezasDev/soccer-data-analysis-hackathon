"""
Question 2: Soccer Goal Probability Model
Build and train a model to predict goal probability from shot data.
"""
# Implement by: Alireza Sepehri

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess_data(df):
    """
    Preprocess the dataframe: encode categoricals, select features.
    """
    # Select features (exclude playerId, matchId if present)
    features = ['playType', 'bodyPart', 'x', 'y', 'interveningOpponents',
                'interveningTeammates', 'interferenceOnShooter', 'minute', 'second']
    X = df[features].copy()

    # Encode categorical features
    le_playType = LabelEncoder()
    le_bodyPart = LabelEncoder()
    le_interference = LabelEncoder()

    X['playType'] = le_playType.fit_transform(X['playType'])
    X['bodyPart'] = le_bodyPart.fit_transform(X['bodyPart'])
    X['interferenceOnShooter'] = le_interference.fit_transform(X['interferenceOnShooter'])

    return X

def main():
    """
    Main function to train model and generate predictions.
    """
    print("Loading training data...")
    train_df = pd.read_csv('../q1_soccer_shots/train.csv')  # Assuming train.csv is in q1

    print("Preprocessing data...")
    X = preprocess_data(train_df)

    # Create target: 1 if goal or own goal, 0 otherwise
    y = ((train_df['outcome'] == 'گُل') | (train_df['outcome'] == 'گُل به‌خودی')).astype(int)

    print("Training model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    print("Loading test data...")
    test_df = pd.read_csv('test.csv')  # Assuming test.csv is in this directory

    print("Preprocessing test data...")
    X_test = preprocess_data(test_df)

    print("Predicting probabilities...")
    probabilities = model.predict_proba(X_test)[:, 1]

    print("Saving predictions...")
    output = pd.DataFrame({'prediction': probabilities})
    output.to_csv('output.csv', index=False)
    print("output.csv generated successfully!")

if __name__ == "__main__":
    main()