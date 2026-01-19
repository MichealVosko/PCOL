import streamlit as st
import pandas as pd
import io
import json
from pathlib import Path

from core.pdf_processing import read_pdf_text
from core.cpt_selection import (
    build_categories_prompt,
    categories_prediction_llm,
    select_cpts,
)
from core.utils import norm

# =========================
# CONFIG
# =========================

CPT_MAPPING_PATH = Path("data/cpt_mapping.json")

st.set_page_config(page_title="PCOL", layout="wide")
st.title("Pediatric of La Porte")

# =========================
# LOAD CPT MAPPING
# =========================


@st.cache_data
def load_cpt_mapping():
    if not CPT_MAPPING_PATH.exists():
        raise FileNotFoundError(f"Missing CPT mapping: {CPT_MAPPING_PATH}")

    with open(CPT_MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    # lowercase keys for safe lookup
    return {k.strip().lower(): v for k, v in mapping.items()}


normalized_mapping = load_cpt_mapping()

# =========================
# FILE UPLOAD
# =========================

uploaded_files = st.file_uploader(
    "Upload SOAP note PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

if "patient_data" not in st.session_state:
    st.session_state.patient_data = []

# =========================
# PROCESS FILES
# =========================

if uploaded_files and not st.session_state.patient_data:
    progress_bar = st.progress(0)
    status_text = st.empty()
    total_files = len(uploaded_files)

    for idx, uploaded_file in enumerate(uploaded_files, start=1):
        status_text.text(f"Processing file {idx}/{total_files}: {uploaded_file.name}")

        # Read uploaded file into BytesIO
        pdf_bytes = io.BytesIO(uploaded_file.read())

        # -------------------------
        # Extract SOAP text + demographics
        # read_pdf_text must now handle file-like objects
        # -------------------------
        masked_text, demographics = read_pdf_text(pdf_bytes)

        # -------------------------
        # Category Prediction
        # -------------------------
        cat_prompt = build_categories_prompt(masked_text)
        cat_obj = categories_prediction_llm.invoke(cat_prompt)
        predicted_categories = [norm(c.value) for c in cat_obj.categories]

        # -------------------------
        # CPT Selection (includes E/M)
        # -------------------------
        service_date = demographics.get("service_date", "")
        final_cpts = select_cpts(
            masked_text=masked_text,
            predicted_categories=predicted_categories,
            normalized_mapping=normalized_mapping,
            service_date=service_date,
        )

        # -------------------------
        # Store results
        # -------------------------
        record = {
            "filename": uploaded_file.name,
            "patient_name": demographics.get("patient_name"),
            "dob": demographics.get("dob"),
            "age": demographics.get("age"),
            "service_date": service_date,
            "predicted_categories": ", ".join(predicted_categories),
            "final_cpt_codes": ", ".join(sorted(set(final_cpts))),
        }
        st.session_state.patient_data.append(record)
        progress_bar.progress(idx / total_files)

    status_text.text("All files processed successfully!")

# =========================
# DISPLAY RESULTS
# =========================

if st.session_state.patient_data:
    st.subheader("Prediction Results")
    df = pd.DataFrame(st.session_state.patient_data)
    st.dataframe(df, width=1200)

    # Excel download
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")

    filename = st.text_input(
        "Enter filename for Excel download:", value="pcol_results.xlsx"
    )
    if not filename.lower().endswith(".xlsx"):
        filename += ".xlsx"

    st.download_button(
        label="Download Results as Excel",
        data=buffer.getvalue(),
        file_name=filename,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
