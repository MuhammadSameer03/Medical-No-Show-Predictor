"""
predictor.py - Loads the trained model and makes predictions
=============================================================
This module is the bridge between the UI (app.py) and the ML model.
It handles:
  - Loading the saved model from disk
  - Transforming raw user input into model-ready features
  - Returning human-readable predictions and risk scores
"""

import pickle
import numpy as np
import pandas as pd
import os

# File paths for saved model files
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project root
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')
ENCODER_PATH = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')


def load_model():
    """
    Loads the trained Random Forest model and label encoder from disk.

    Returns:
    --------
    model   : The trained RandomForestClassifier
    encoder : The LabelEncoder for gender (Female→0, Male→1)

    Raises a clear error if the model hasn't been trained yet.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "❌ Model file not found!\n"
            "Please run this command first:\n"
            "    python train_model.py"
        )

    # Open the .pkl files and load the Python objects back into memory
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

    with open(ENCODER_PATH, 'rb') as f:
        encoder = pickle.load(f)

    return model, encoder


def predict_no_show(age, gender, waiting_days, sms_received, previous_no_shows):
    """
    Takes patient details and returns a no-show prediction.

    Parameters:
    -----------
    age               : int  - Patient age (1–90)
    gender            : str  - 'Male' or 'Female'
    waiting_days      : int  - Days between booking and appointment
    sms_received      : int  - 1 if SMS reminder sent, 0 if not
    previous_no_shows : int  - Number of past missed appointments

    Returns:
    --------
    dict with keys:
      'prediction'  : 'Show' or 'No-Show'
      'probability' : float (0.0–1.0), probability of no-show
      'risk_pct'    : str, e.g. '73.4%'
      'risk_level'  : str, 'Low' / 'Medium' / 'High'
      'show_prob'   : float, probability of showing up
    """
    model, encoder = load_model()

    # ─── Encode Gender ───
    # The model was trained with encoded gender (0/1), not text ('Female'/'Male')
    # We use transform() (not fit_transform()) because we use the SAME mapping as training
    gender_encoded = encoder.transform([gender])[0]

    # ─── Build the Feature DataFrame ───
    # We use a DataFrame (not a plain array) so column names match training exactly.
    # The order MUST match the order used during training!
    features = pd.DataFrame([[age, gender_encoded, waiting_days, sms_received, previous_no_shows]],
                             columns=['age', 'gender_encoded', 'waiting_days', 'sms_received', 'previous_no_shows'])

    # ─── Make Prediction ───
    # predict() → gives us 0 (Show) or 1 (No-Show)
    prediction_label = model.predict(features)[0]

    # predict_proba() → gives us [P(Show), P(No-Show)]
    probabilities = model.predict_proba(features)[0]

    no_show_prob = probabilities[1]  # Probability of No-Show
    show_prob = probabilities[0]     # Probability of Show

    # Convert 0/1 label back to human-readable text
    prediction_text = 'No-Show' if prediction_label == 1 else 'Show'

    # ─── Determine Risk Level ───
    if no_show_prob < 0.35:
        risk_level = 'Low'
    elif no_show_prob < 0.60:
        risk_level = 'Medium'
    else:
        risk_level = 'High'

    return {
        'prediction': prediction_text,
        'probability': round(no_show_prob, 4),
        'risk_pct': f"{no_show_prob * 100:.1f}%",
        'risk_level': risk_level,
        'show_prob': round(show_prob, 4)
    }
