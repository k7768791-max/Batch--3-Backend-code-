from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# ─── Load models at startup ─────────────────────────────────────────────────
BASE = os.path.dirname(__file__)
model   = joblib.load(os.path.join(BASE, "model.pkl"))
scaler  = joblib.load(os.path.join(BASE, "scaler.pkl"))
encoder = joblib.load(os.path.join(BASE, "encoder.pkl"))

print("✅  model.pkl, scaler.pkl, encoder.pkl loaded successfully")

# ─── Exact categories / platforms from training data ────────────────────────
KNOWN_CATEGORIES = [
    "Cybersecurity Expert","Virtual Assistant","Blockchain Developer",
    "Data Scientist","Podcaster","YouTuber","Voice Over Artist","App Developer",
    "Video Editor","Content Writer","Game Developer","Animator","Translator",
    "SEO Specialist","Graphic Designer","Photographer","Web Developer",
    "Social Media Manager","Music Producer","Digital Marketer","UI UX Designer",
    "AI Engineer"
]
KNOWN_PLATFORMS = [
    "Upwork","Kaggle","Spotify","YouTube","Fiverr","Unity Connect","Toptal",
    "500px","Freelancer","LinkedIn","SoundCloud","Behance","Instagram","Dribbble"
]

# ─── Feature engineering (mirrors notebook exactly) ─────────────────────────
def feature_columns(df):
    df = df.copy()
    df["EMI_Income_Ratio"]   = df["EMI_Amount"]         / (df["Income_1M"] + 1)
    df["Income_Stability"]   = df["Projects_Last_6M"]   / 6
    df["Experience_Score"]   = df["Work_Experience"]    / (df["Age"] + 1)
    df["Loan_Burden"]        = df["Existing_Loans"]     * df["EMI_Amount"]
    df["Income_per_Project"] = df["Income_1M"]          / (df["Projects_Last_1M"] + 1)
    return df

# ─── Reasons & Suggestions ───────────────────────────────────────────────────
def generate_reasons_suggestions(row, score):
    reasons     = []
    suggestions = []

    age      = row["Age"].values[0]
    exp      = row["Work_Experience"].values[0]
    p1       = row["Projects_Last_1M"].values[0]
    p6       = row["Projects_Last_6M"].values[0]
    income   = row["Income_1M"].values[0]
    avg_val  = row["Avg_Project_Value"].values[0]
    loans    = row["Existing_Loans"].values[0]
    emi      = row["EMI_Amount"].values[0]
    category = row["Freelancer_Category"].values[0]

    if p1 < 4:
        reasons.append("Low number of projects in last 1 month indicates unstable income.")
        suggestions.append("Increase monthly project count to at least 5+.")

    if p6 < 20:
        reasons.append("Low project activity over 6 months.")
        suggestions.append("Maintain consistent workflow across months.")

    expected_income = p1 * avg_val
    if income < expected_income * 0.5:
        reasons.append("Income is low compared to project value.")
        suggestions.append("Ensure better pricing or consistent payments.")

    if exp > 4 and income < 50000:
        reasons.append("Income is low compared to experience level.")
        suggestions.append("Increase rates or take higher-value projects.")

    if loans == 0:
        reasons.append("No existing loans reduces credit history visibility.")
        suggestions.append("Consider taking a small loan or credit card to build history.")

    if income > 0 and emi > income * 0.4:
        reasons.append("High EMI compared to income increases financial risk.")
        suggestions.append("Reduce EMI burden or increase income.")

    risky = ["YouTuber", "Podcaster", "Music Producer"]
    if category in risky:
        reasons.append(f"{category} income is considered unstable.")
        suggestions.append("Diversify income sources across platforms.")

    if score < 580:
        suggestions.append("Focus on improving income consistency and credit history.")
    elif score < 670:
        suggestions.append("Maintain steady income and reduce financial risk.")
    elif score < 750:
        suggestions.append("You are doing well. Slight improvements can reach excellent range.")
    else:
        suggestions.append("Excellent profile. Maintain current financial discipline.")

    return reasons, suggestions

# ─── /api/predict ─────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # Required fields
        required = [
            "Age","Work_Experience","Projects_Last_1M","Projects_Last_6M",
            "Avg_Project_Value","Income_1M","Existing_Loans","EMI_Amount",
            "Freelancer_Category","Platform"
        ]
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # Build raw dataframe
        row = pd.DataFrame([{
            "Age":                 int(data["Age"]),
            "Work_Experience":     int(data["Work_Experience"]),
            "Projects_Last_1M":    int(data["Projects_Last_1M"]),
            "Projects_Last_6M":    int(data["Projects_Last_6M"]),
            "Avg_Project_Value":   float(data["Avg_Project_Value"]),
            "Income_1M":           float(data["Income_1M"]),
            "Existing_Loans":      int(data["Existing_Loans"]),
            "EMI_Amount":          float(data["EMI_Amount"]),
            "Freelancer_Category": str(data["Freelancer_Category"]),
            "Platform":            str(data["Platform"]),
        }])

        # Handle unseen categorical values
        if row["Freelancer_Category"].values[0] not in KNOWN_CATEGORIES:
            row["Freelancer_Category"] = "Virtual Assistant"
        if row["Platform"].values[0] not in KNOWN_PLATFORMS:
            row["Platform"] = "Upwork"

        # Feature engineering
        row = feature_columns(row)

        # Split num / cat
        numerical_cols   = row.select_dtypes(include=["int64","float64","int32","float32"]).columns.tolist()
        categorical_cols = row.select_dtypes(include=["object"]).columns.tolist()

        X_num = row[numerical_cols]
        X_cat = row[categorical_cols]

        # Transform
        X_num_scaled  = scaler.transform(X_num)
        X_cat_encoded = encoder.transform(X_cat)
        X = np.concatenate([X_num_scaled, X_cat_encoded], axis=1)

        # Predict & clamp
        raw_score = model.predict(X)[0]
        score     = float(max(300, min(850, raw_score)))
        score     = round(score, 2)

        # Range label
        if score < 580:
            score_range = "Poor"
        elif score < 670:
            score_range = "Fair"
        elif score < 750:
            score_range = "Good"
        else:
            score_range = "Excellent"

        # Loan eligible
        loan_eligible = score >= 730

        # Reasons & suggestions
        reasons, suggestions = generate_reasons_suggestions(row, score)

        return jsonify({
            "score":         score,
            "score_range":   score_range,
            "loan_eligible": loan_eligible,
            "reasons":       reasons,
            "suggestions":   suggestions
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Syntic Credit Score API running"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
