# 🏥 Medical Appointment No-Show Predictor

A beginner-friendly Machine Learning project that predicts whether a patient
will attend or miss a medical appointment — built with Python, Streamlit,
Scikit-learn, SQLite, and Plotly.

---

## 📁 Project Structure

```
medical_noshow_predictor/
│
├── app.py                  ← Main Streamlit app (run this!)
├── train_model.py          ← Generates data & trains the ML model
├── requirements.txt        ← Python packages needed
├── README.md               ← This file
│
├── utils/
│   ├── __init__.py         ← Makes utils a Python package
│   ├── database.py         ← SQLite database operations
│   └── predictor.py        ← Loads model, makes predictions
│
├── models/                 ← Created automatically after training
│   ├── model.pkl           ← Saved Random Forest model
│   └── label_encoder.pkl   ← Saved gender encoder
│
└── data/                   ← Created automatically
    ├── appointments.db     ← SQLite database file
    └── sample_data.csv     ← Generated training data
```

---

## 🚀 Quick Start (Step by Step)

### Step 1 — Install Python packages
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python train_model.py
```
This will:
- Generate 2,000 realistic appointment records
- Train a Random Forest classifier
- Save the model to `models/model.pkl`
- Save training data to `data/sample_data.csv`

### Step 3 — Launch the app
```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`

---

## 🧠 Machine Learning Concepts Used

| Concept              | What it means in plain English                                      |
|----------------------|----------------------------------------------------------------------|
| **Features (X)**     | The inputs: age, gender, waiting days, SMS, past no-shows           |
| **Label (y)**        | What we predict: 0 = Show, 1 = No-Show                             |
| **Random Forest**    | 100 decision trees that each vote; majority wins                    |
| **train_test_split** | 80% of data for training, 20% for testing (unseen data)             |
| **LabelEncoder**     | Converts 'Male'/'Female' text → numbers (1/0)                      |
| **predict_proba()**  | Returns probability, not just yes/no — gives us the risk score      |
| **Pickle**           | Saves trained Python objects to files for reuse                     |

---

## 📊 Features

| Feature              | Description                        |
|----------------------|------------------------------------|
| Age                  | Patient age (1–90)                 |
| Gender               | Male / Female                      |
| Waiting Days         | Days between booking & appointment |
| SMS Reminder         | Did they receive an SMS? Yes/No    |
| Previous No-Shows    | How many times they've missed before|

---

## 🖥️ App Pages

- **🔮 Predict** — Enter patient details → see risk gauge & prediction
- **📊 Analytics** — Charts: pie, bar, scatter, histogram, boxplot
- **📋 Records** — Filter & download all saved predictions

---

## 📚 Learning Notes

This project was built to demonstrate:
1. **Data generation** with NumPy (simulating real-world patterns)
2. **Feature engineering** (encoding categories, selecting inputs)
3. **Model training** with Scikit-learn's `RandomForestClassifier`
4. **Model evaluation** with accuracy score and classification report
5. **Persistence** — saving/loading models with `pickle`
6. **Database** — storing results with SQLite
7. **UI** — interactive dashboard with Streamlit + Plotly

---

## 🛠️ Customisation Ideas

- Swap `RandomForestClassifier` for `LogisticRegression` in `train_model.py`
- Add more features: neighbourhood, chronic conditions, appointment type
- Load real data from a CSV instead of generating synthetic data
- Add email/SMS alert when risk is High

---

Made with ❤️ for ML learners
