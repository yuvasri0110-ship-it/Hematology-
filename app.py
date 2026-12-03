import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import date

st.set_page_config(page_title="AI Hematology CBC Analyzer", page_icon="🩸", layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "cbc_model.joblib"
DATA_PATH = BASE_DIR / "cbc_educational_synthetic_dataset.csv"

FEATURES = [
    "Age_years", "Sex", "Hemoglobin_g_dL", "RBC_million_uL",
    "WBC_thousand_uL", "Platelets_thousand_uL", "MCV_fL",
    "MCH_pg", "MCHC_g_dL", "Neutrophils_percent", "Lymphocytes_percent"
]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        from train_model import train_and_save
        train_and_save()
    return joblib.load(MODEL_PATH)

def reference_ranges(sex):
    # Educational example ranges only; local laboratory ranges take priority.
    hb_low = 13.0 if sex == "Male" else 12.0
    hb_high = 17.0 if sex == "Male" else 15.5
    return {
        "Hemoglobin (g/dL)": (hb_low, hb_high),
        "RBC (million/µL)": ((4.5, 5.9) if sex == "Male" else (4.1, 5.1)),
        "WBC (thousand/µL)": (4.0, 11.0),
        "Platelets (thousand/µL)": (150, 450),
        "MCV (fL)": (80, 100),
        "MCH (pg)": (27, 33),
        "MCHC (g/dL)": (32, 36),
    }

def flag(value, low, high):
    if value < low:
        return "Low"
    if value > high:
        return "High"
    return "Within example range"

st.title("🩸 AI-Based Hematology CBC Analyzer")
st.caption("Educational prototype for CBC parameter review and anemia-pattern learning.")

st.warning(
    "Educational use only. This tool is not a diagnostic device. Predictions are based on "
    "a small synthetic teaching dataset and must not guide patient care. Always use the "
    "laboratory's validated reference intervals and qualified professional interpretation."
)

with st.sidebar:
    st.header("About this project")
    st.write("Enter CBC values to view example reference-range flags and a machine-learning pattern classification.")
    st.write("Model: Random Forest classifier")
    st.write("Dataset: synthetic educational records")
    st.divider()
    st.caption("Do not enter patient names, phone numbers, hospital numbers or other identifying information.")

st.subheader("Enter CBC details")
with st.form("cbc_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        sample_id = st.text_input("Sample ID (non-identifying)", value="CBC-001")
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=30)
        sex = st.selectbox("Sex used for example Hb/RBC ranges", ["Female", "Male"])
        hb = st.number_input("Hemoglobin (g/dL)", min_value=2.0, max_value=25.0, value=9.5, step=0.1)
    with c2:
        rbc = st.number_input("RBC (million/µL)", min_value=0.5, max_value=10.0, value=3.5, step=0.01)
        wbc = st.number_input("WBC (thousand/µL)", min_value=0.1, max_value=100.0, value=8.0, step=0.1)
        platelets = st.number_input("Platelets (thousand/µL)", min_value=1, max_value=1500, value=200)
        mcv = st.number_input("MCV (fL)", min_value=30.0, max_value=150.0, value=70.0, step=0.1)
    with c3:
        mch = st.number_input("MCH (pg)", min_value=5.0, max_value=50.0, value=24.0, step=0.1)
        mchc = st.number_input("MCHC (g/dL)", min_value=15.0, max_value=45.0, value=30.0, step=0.1)
        neut = st.number_input("Neutrophils (%)", min_value=0.0, max_value=100.0, value=60.0, step=0.1)
        lymph = st.number_input("Lymphocytes (%)", min_value=0.0, max_value=100.0, value=30.0, step=0.1)
    submitted = st.form_submit_button("Analyze CBC", type="primary", use_container_width=True)

if submitted:
    if neut + lymph > 100:
        st.error("Neutrophils + lymphocytes cannot exceed 100%. Check the differential values.")
        st.stop()

    input_row = pd.DataFrame([{
        "Age_years": age, "Sex": sex, "Hemoglobin_g_dL": hb,
        "RBC_million_uL": rbc, "WBC_thousand_uL": wbc,
        "Platelets_thousand_uL": platelets, "MCV_fL": mcv,
        "MCH_pg": mch, "MCHC_g_dL": mchc,
        "Neutrophils_percent": neut, "Lymphocytes_percent": lymph
    }])

    model = load_model()
    prediction = model.predict(input_row[FEATURES])[0]
    probabilities = model.predict_proba(input_row[FEATURES])[0]
    classes = model.classes_
    confidence = float(np.max(probabilities)) * 100

    st.divider()
    st.subheader(f"Analysis summary — {sample_id or 'No sample ID'}")
    a, b = st.columns(2)
    with a:
        st.metric("AI pattern classification", prediction.replace("_", " "))
    with b:
        st.metric("Model score for predicted class", f"{confidence:.1f}%")
    st.caption("The model score is not a clinical probability and does not indicate diagnostic certainty.")

    ranges = reference_ranges(sex)
    values = {
        "Hemoglobin (g/dL)": hb, "RBC (million/µL)": rbc,
        "WBC (thousand/µL)": wbc, "Platelets (thousand/µL)": platelets,
        "MCV (fL)": mcv, "MCH (pg)": mch, "MCHC (g/dL)": mchc
    }
    results = []
    for name, value in values.items():
        low, high = ranges[name]
        results.append({"Parameter": name, "Entered value": value,
                        "Example interval": f"{low}–{high}",
                        "Flag": flag(value, low, high)})
    result_df = pd.DataFrame(results)
    st.subheader("CBC parameter flags")
    st.dataframe(result_df, use_container_width=True, hide_index=True)

    st.subheader("Basic red-cell index interpretation")
    if mcv < 80:
        st.info("MCV is below the example interval: microcytic red-cell pattern.")
    elif mcv > 100:
        st.info("MCV is above the example interval: macrocytic red-cell pattern.")
    else:
        st.info("MCV is within the example interval: normocytic red-cell pattern.")

    st.subheader("Model class scores")
    score_df = pd.DataFrame({"Class": [str(x).replace("_", " ") for x in classes],
                             "Model score (%)": probabilities * 100})
    st.bar_chart(score_df.set_index("Class"))

    report = result_df.to_csv(index=False)
    st.download_button("Download parameter flags (CSV)", report,
                       file_name=f"{sample_id or 'CBC'}_flags.csv", mime="text/csv")

    st.markdown("**Interpretation note:** Anemia classification requires clinical context, age- and sex-appropriate reference intervals, blood film review and, when indicated, iron studies, reticulocyte count, B12/folate and other investigations. CBC indices alone cannot establish the cause.")
else:
    st.info("Enter the CBC values and select **Analyze CBC** to view the educational output.")
