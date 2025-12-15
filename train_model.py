import argparse
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample
import joblib
import os

def load_data(path):
    """Load dataset from CSV file."""
    df = pd.read_csv(path)
    return df

def preprocess(df):
    """Preprocess CKD dataset for model training."""
    df = df.copy()

    # Drop rows with missing target
    if 'prediction' in df.columns:
        df = df[df['prediction'].notna()]

    # Drop unnecessary or unavailable columns
    drop_cols = ['id', 'Unnamed: 0', 'blood_pressure', 'packed_cell_volume',
                 'white_blood_cell_count', 'red_blood_cell_count']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True, errors='ignore')

    # If "diabetes mellitus" exists, normalize its values (yes/no)
    if 'diabetes mellitus' in df.columns:
        df['diabetes mellitus'] = df['diabetes mellitus'].astype(str).str.lower().replace(
            {'yes': 'yes', 'no': 'no', 'present': 'yes', 'notpresent': 'no'}
        )

    # Convert yes/no columns to binary
    for col in ['hypertension', 'coronary_artery_disease', 'diabetes mellitus']:
        if col in df.columns:
            df[col] = df[col].map({'yes': 1, 'no': 0}).fillna(0)

    # Convert numeric columns properly
    numeric_cols = ['age', 'blood_urea', 'serum_creatinine', 'hemoglobin']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median())

    # Encode categorical columns
    le = {}
    for c in df.select_dtypes(include=['object', 'category']).columns:
        if c == 'prediction':
            continue
        le[c] = LabelEncoder()
        df[c] = le[c].fit_transform(df[c].astype(str))

    # Encode target column (CKD / Not CKD)
    if 'prediction' in df.columns:
        y = (df['prediction'].astype(str).str.lower().str.contains('ckd')).astype(int)
        X = df.drop(columns=['prediction'])
    else:
        raise ValueError("No 'prediction' column found. Please include target column for training.")

    return X, y, le


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/sample_ckd.csv', help='Path to CSV')
    parser.add_argument('--out', type=str, default='model.joblib', help='Output model file')
    args = parser.parse_args()

    df = load_data(args.data)
    X, y, le = preprocess(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ✅ Ensure both classes exist in training
    if len(np.unique(y_train)) < 2:
        print("⚠️ Only one class found in training data — duplicating samples to balance...")
        # duplicate samples to ensure both classes are seen
        X_bal, y_bal = resample(X, y, n_samples=len(X), replace=True, random_state=42)
        X_train, y_train = X_bal, y_bal

    # Train model
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nModel Accuracy: {acc:.2f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))

    # Save model and label encoders
    joblib.dump({'model': clf, 'encoders': le, 'feature_columns': list(X.columns)}, args.out)
    print(f"\n✅ Model retrained and saved successfully to '{args.out}'")


if __name__ == '__main__':
    main()
