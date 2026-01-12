import gradio as gr
import pandas as pd
import pickle

# Load trained objects
model = pickle.load(open("fraud_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
feature_names = pickle.load(open("feature_names.pkl", "rb"))

FRAUD_THRESHOLD = 20.0  # %

def predict_fraud(
    Time,
    V1, V2, V3, V4, V5, V6, V7, V8, V9, V10,
    V11, V12, V13, V14, V15, V16, V17, V18, V19, V20,
    V21, V22, V23, V24, V25, V26, V27, V28,
    Amount
):
    # Create input dictionary
    input_data = {
        "Time": Time,
        "V1": V1, "V2": V2, "V3": V3, "V4": V4, "V5": V5,
        "V6": V6, "V7": V7, "V8": V8, "V9": V9, "V10": V10,
        "V11": V11, "V12": V12, "V13": V13, "V14": V14, "V15": V15,
        "V16": V16, "V17": V17, "V18": V18, "V19": V19, "V20": V20,
        "V21": V21, "V22": V22, "V23": V23, "V24": V24, "V25": V25,
        "V26": V26, "V27": V27, "V28": V28,
        "Amount": Amount
    }

    input_df = pd.DataFrame([input_data], columns=feature_names)

    # Scale Amount
    input_df["Amount"] = scaler.transform(input_df[["Amount"]])

    # Prediction
    fraud_prob = model.predict_proba(input_df)[0][1] * 100

    # Risk level
    if fraud_prob < 10:
        risk = "Low Risk 🟢"
    elif fraud_prob < 40:
        risk = "Medium Risk 🟡"
    else:
        risk = "High Risk 🔴"

    # Decision
    if fraud_prob >= FRAUD_THRESHOLD:
        result = "🚨 Fraudulent Transaction"
    else:
        result = "✅ Normal Transaction"

    return result, f"{fraud_prob:.2f}%", risk


# ---------------- UI ----------------
inputs = [
    gr.Number(label="Time"),
    *[gr.Number(label=f"V{i}") for i in range(1, 29)],
    gr.Number(label="Amount"),
]

outputs = [
    gr.Textbox(label="Prediction Result"),
    gr.Textbox(label="Fraud Probability"),
    gr.Textbox(label="Risk Level"),
]

interface = gr.Interface(
    fn=predict_fraud,
    inputs=inputs,
    outputs=outputs,
    title="💳 AI-Based Credit Card Fraud Detection System",
    description=(
        "Enter all 30 transaction features as required by the trained Machine Learning model "
        "to detect fraudulent credit card transactions."
    ),
)

interface.launch()
