"""
train_model.py - Generates sample data and trains the ML model
==============================================================
This script does two important things:
  1. Creates realistic sample appointment data (since we don't have real data)
  2. Trains a Random Forest model to predict no-shows

Run this file FIRST before launching the app:
    python train_model.py

MACHINE LEARNING CONCEPTS EXPLAINED:
--------------------------------------
- Features (X): The inputs we use to make predictions
  (age, gender, waiting_days, sms_received, previous_no_shows)

- Label (y): What we want to predict
  (0 = Show, 1 = No-Show)

- Training: Showing the model many examples so it learns patterns

- Random Forest: An ensemble of Decision Trees — each tree votes,
  and the majority vote wins. Great for beginners!
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Set random seed so results are reproducible (same data every time we run)
np.random.seed(42)

# ─────────────────────────────────────────────
# STEP 1: Generate Realistic Sample Data
# ─────────────────────────────────────────────

def generate_sample_data(n_samples=2000):
    """
    Creates a realistic synthetic dataset of medical appointments.

    In the real world, you'd load a CSV or database dump.
    Here we simulate plausible patterns based on known research:
      - Longer waits → more no-shows
      - SMS reminders → fewer no-shows
      - More past no-shows → more likely to miss again
    """
    print(f"📊 Generating {n_samples} sample appointment records...")

    # --- Generate each feature column ---

    # Age: patients range from 1 to 90 years old
    ages = np.random.randint(1, 91, size=n_samples)

    # Gender: roughly 50/50 split
    genders = np.random.choice(['Female', 'Male'], size=n_samples, p=[0.52, 0.48])

    # Waiting days: how many days between scheduling and the appointment
    # Most are within 30 days; some can be up to 90
    waiting_days = np.random.exponential(scale=15, size=n_samples).astype(int)
    waiting_days = np.clip(waiting_days, 0, 90)  # Cap at 90 days

    # SMS received: 60% of patients get an SMS reminder
    sms_received = np.random.choice([0, 1], size=n_samples, p=[0.40, 0.60])

    # Previous no-shows: most patients have 0–2; some have more
    previous_no_shows = np.random.choice([0, 1, 2, 3, 4, 5],
                                          size=n_samples,
                                          p=[0.50, 0.25, 0.12, 0.07, 0.04, 0.02])

    # ─────────────────────────────────────────────────────
    # STEP 2: Generate Labels (No-Show = 1, Show = 0)
    # Using weighted probability based on known risk factors
    # ─────────────────────────────────────────────────────

    # Start with a base no-show probability of 20%
    base_prob = 0.20 * np.ones(n_samples)

    # Waiting too long increases risk (+2% per 10 extra days)
    base_prob += (waiting_days / 10) * 0.02

    # SMS reminder reduces risk (−10%)
    base_prob -= sms_received * 0.10

    # Each previous no-show increases risk (+8%)
    base_prob += previous_no_shows * 0.08

    # Children and elderly are slightly more likely to show up
    base_prob[ages < 18] -= 0.05
    base_prob[ages > 65] -= 0.03

    # Clip to valid probability range [0.05, 0.85]
    base_prob = np.clip(base_prob, 0.05, 0.85)

    # Convert probabilities into actual 0/1 labels
    no_show = (np.random.rand(n_samples) < base_prob).astype(int)

    # ─────────────────────────────────────────────────────
    # STEP 3: Build the DataFrame
    # ─────────────────────────────────────────────────────

    df = pd.DataFrame({
        'age': ages,
        'gender': genders,
        'waiting_days': waiting_days,
        'sms_received': sms_received,
        'previous_no_shows': previous_no_shows,
        'no_show': no_show  # This is our target label
    })

    print(f"✅ Dataset created: {len(df)} rows")
    print(f"   Show rate:    {(df['no_show'] == 0).sum()} ({(df['no_show'] == 0).mean()*100:.1f}%)")
    print(f"   No-Show rate: {(df['no_show'] == 1).sum()} ({(df['no_show'] == 1).mean()*100:.1f}%)")
    return df


# ─────────────────────────────────────────────
# STEP 3: Prepare Data for ML
# ─────────────────────────────────────────────

def prepare_features(df):
    """
    Machine learning models only understand numbers.
    We need to convert 'Male'/'Female' into 0/1.
    This process is called 'encoding'.
    """
    df = df.copy()

    # LabelEncoder converts text categories → numbers
    # 'Female' → 0, 'Male' → 1  (alphabetical order)
    le = LabelEncoder()
    df['gender_encoded'] = le.fit_transform(df['gender'])

    # Select feature columns (inputs to the model)
    feature_columns = ['age', 'gender_encoded', 'waiting_days', 'sms_received', 'previous_no_shows']
    X = df[feature_columns]

    # Target column (what we're predicting)
    y = df['no_show']

    return X, y, le, feature_columns


# ─────────────────────────────────────────────
# STEP 4: Train the Model
# ─────────────────────────────────────────────

def train_model():
    """
    Trains the Random Forest classifier and saves it to disk.

    RANDOM FOREST EXPLAINED:
    -------------------------
    Imagine asking 100 doctors to each predict if a patient will show up.
    Each doctor looks at slightly different information and uses a slightly
    different approach. Then we take the majority vote.
    That's exactly what Random Forest does — 100 "decision trees" vote!
    """

    # Generate data
    df = generate_sample_data(2000)

    # Prepare features
    X, y, label_encoder, feature_columns = prepare_features(df)

    # ─── Split into Training and Testing sets ───
    # We train on 80% of data, test on 20% (data the model has NEVER seen)
    # This tells us how well the model generalizes to new patients
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,     # 20% for testing
        random_state=42,    # Same split every time
        stratify=y          # Keep class balance in both splits
    )

    print(f"\n🔀 Split: {len(X_train)} training samples, {len(X_test)} test samples")

    # ─── Create and Train the Model ───
    print("\n🌲 Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,   # Use 100 decision trees
        max_depth=8,        # Each tree can go 8 levels deep
        random_state=42,    # Reproducibility
        class_weight='balanced'  # Handle imbalanced data fairly
    )

    # .fit() is where learning happens!
    model.fit(X_train, y_train)
    print("✅ Model trained!")

    # ─── Evaluate the Model ───
    print("\n📈 Model Performance on Test Data:")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Accuracy: {accuracy * 100:.1f}%")
    print("\n   Detailed Report:")
    print(classification_report(y_test, y_pred, target_names=['Show', 'No-Show']))

    # Feature importance: which input matters most?
    print("\n🔍 Feature Importance (which factors matter most):")
    importances = model.feature_importances_
    for feat, imp in zip(feature_columns, importances):
        bar = '█' * int(imp * 50)
        print(f"   {feat:<22} {bar} {imp:.3f}")

    # ─── Save the Model to Disk ───
    # pickle saves Python objects as files so we can reload them later
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, 'model.pkl')
    encoder_path = os.path.join(models_dir, 'label_encoder.pkl')

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    with open(encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)

    print(f"\n💾 Model saved to: {model_path}")
    print(f"💾 Encoder saved to: {encoder_path}")

    # Also save the training data for the analytics charts
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'sample_data.csv')
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    df.to_csv(data_path, index=False)
    print(f"💾 Sample data saved to: {data_path}")

    return model, label_encoder


# ─────────────────────────────────────────────
# Run training when this file is executed directly
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 55)
    print("  Medical No-Show Predictor — Model Training")
    print("=" * 55)
    model, le = train_model()
    print("\n🎉 Training complete! You can now run the app:")
    print("   streamlit run app.py")
