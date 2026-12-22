# Student-Dropout-Academic-Success-Prediction-System-Machine-Learning-Code-python
import json
import os
import subprocess
import sys

# 1. Install missing packages automatically
packages = [
    "numpy",
    "pandas",
    "scikit-learn",
    "imbalanced-learn",
    "matplotlib",
    "seaborn",
    "joblib",
    "streamlit",
    "ucimlrepo",
]
print("1/3 Installing required packages...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo

os.makedirs("artifacts", exist_ok=True)
os.makedirs("data", exist_ok=True)

# 2. Load official UCI dataset (ID 697), apply SMOTE ONLY on train split, train 4 models
print("2/3 Downloading UCI dataset & training 4 models (SMOTE on train only)...")
dataset = fetch_ucirepo(id=697)
X = dataset.data.features.copy()
y_raw = dataset.data.targets.iloc[:, 0].copy()

full_df = X.copy()
full_df["Target"] = y_raw
full_df.to_csv("data/uci_student_dropout.csv", index=False)
X.head(15).to_csv("data/sample_batch.csv", index=False)

le = LabelEncoder()
y = le.fit_transform(y_raw)
class_names = list(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
}

results = {}
confusion_matrices = {}
best_name, best_f1, best_model = None, -1.0, None

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    preds = model.predict(X_test_scaled)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    results[name] = {
        "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "Precision": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "F1-Score": round(float(f1), 4),
    }
    confusion_matrices[name] = confusion_matrix(y_test, preds).tolist()
    if f1 > best_f1:
        best_f1, best_name, best_model = f1, name, model

joblib.dump(best_model, "artifacts/best_model.pkl")
joblib.dump(scaler, "artifacts/scaler.pkl")
joblib.dump(le, "artifacts/label_encoder.pkl")

metadata = {
    "feature_names": list(X.columns),
    "class_names": class_names,
    "best_model": best_name,
    "results": results,
    "confusion_matrices": confusion_matrices,
    "before_smote": {str(k): int(v) for k, v in y_raw.value_counts().items()},
    "after_smote_train": {str(k): int(v) for k, v in zip(class_names, np.bincount(y_train_res))},
    "feature_defaults": {col: float(X[col].median()) for col in X.columns},
}
with open("artifacts/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# 3. Write Streamlit app and launch it
app_code = '''import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Student Dropout Prediction", layout="wide")

@st.cache_resource
def load_all():
    model = joblib.load("artifacts/best_model.pkl")
    scaler = joblib.load("artifacts/scaler.pkl")
    le = joblib.load("artifacts/label_encoder.pkl")
    with open("artifacts/metadata.json") as f:
        meta = json.load(f)
    df = pd.read_csv("data/uci_student_dropout.csv")
    return model, scaler, le, meta, df

model, scaler, le, meta, df = load_all()
feats = meta["feature_names"]
classes = meta["class_names"]

st.title("Student Dropout & Academic Success Prediction System")
st.caption(f"Best Model: {meta['best_model']} | SMOTE applied to training data only")

page = st.sidebar.radio(
    "Section",
    ["Dashboard & EDA", "Single Prediction", "Batch Prediction", "Model Performance"],
)

if page == "Dashboard & EDA":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", len(df))
    c2.metric("Dropout", int((df["Target"] == "Dropout").sum()))
    c3.metric("Enrolled", int((df["Target"] == "Enrolled").sum()))
    c4.metric("Graduate", int((df["Target"] == "Graduate").sum()))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Before SMOTE")
        fig, ax = plt.subplots()
        sns.barplot(x=list(meta["before_smote"].keys()), y=list(meta["before_smote"].values()), ax=ax)
        st.pyplot(fig)
    with col2:
        st.subheader("After SMOTE (Train Only)")
        fig, ax = plt.subplots()
        sns.barplot(x=list(meta["after_smote_train"].keys()), y=list(meta["after_smote_train"].values()), ax=ax)
        st.pyplot(fig)
    st.dataframe(df.head(20), use_container_width=True)

elif page == "Single Prediction":
    defaults = meta["feature_defaults"].copy()
    keys = [
        "Age at enrollment", "Admission grade", "Scholarship holder",
        "Tuition fees up to date", "Debtor",
        "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
    ]
    cols = st.columns(3)
    for i, k in enumerate(keys):
        if k in defaults:
            val = defaults[k]
            if float(val).is_integer() and "grade" not in k.lower():
                defaults[k] = cols[i % 3].number_input(k, value=int(val))
            else:
                defaults[k] = cols[i % 3].number_input(k, value=float(val))
    if st.button("Predict", type="primary"):
        row = pd.DataFrame([defaults])[feats]
        scaled = scaler.transform(row)
        pred = le.inverse_transform([model.predict(scaled)[0]])[0]
        probs = model.predict_proba(scaled)[0]
        st.success(f"Prediction: {pred}")
        st.bar_chart(pd.DataFrame({"Outcome": classes, "Prob %": np.round(probs * 100, 2)}).set_index("Outcome"))

elif page == "Batch Prediction":
    st.write("Test with `data/sample_batch.csv`")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up:
        bdf = pd.read_csv(up)
        if "Target" in bdf.columns:
            bdf = bdf.drop(columns=["Target"])
        missing = [c for c in feats if c not in bdf.columns]
        if missing:
            st.error(f"Missing columns: {missing[:5]}")
        else:
            preds = le.inverse_transform(model.predict(scaler.transform(bdf[feats])))
            bdf["Predicted_Outcome"] = preds
            st.dataframe(bdf, use_container_width=True)
            st.download_button("Download CSV", bdf.to_csv(index=False).encode(), "predictions.csv")

else:
    st.dataframe(pd.DataFrame(meta["results"]).T, use_container_width=True)
    choice = st.selectbox("Confusion Matrix", list(meta["confusion_matrices"].keys()))
    cm = np.array(meta["confusion_matrices"][choice])
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
'''

with open("app.py", "w", encoding="utf-8") as f:
    f.write(app_code)

print(f"3/3 Best Model: {best_name}. Launching Streamlit...")
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=False)
