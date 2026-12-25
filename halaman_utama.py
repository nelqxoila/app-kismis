import streamlit as st
import pandas as pd

st.set_page_config(layout="wide")

st.sidebar.markdown("#### Halaman Utama 🏠")

st.title("🍇 Aplikasi Klasifikasi Varietas Kismis")
st.write("Aplikasi analisis data dan prediksi varietas kismis Kecimen atau Besni.")

st.subheader("Business Problem")
st.write(
    "Penyortiran varietas kismis secara manual lambat, subjektif, dan hasilnya "
    "bisa tidak konsisten. Aplikasi ini membantu mengenali varietas secara otomatis."
)

st.subheader("Data Problem")
st.write(
    "Klasifikasi biner varietas kismis berdasarkan 7 fitur morfologi "
    "hasil pengolahan citra."
)

st.subheader("Perbandingan Model (180 data uji)")
st.table(pd.DataFrame(
    {
        "CV Accuracy (data latih)": ["86.81%", "83.47%"],
        "Accuracy": ["87.22%", "85.00%"],
        "Precision": ["88.29%", "85.75%"],
        "Recall": ["87.22%", "85.00%"],
        "F1-score": ["87.13%", "84.92%"],
    },
    index=["Random Forest (terpilih)", "Decision Tree"],
))

st.caption(
    "Sumber data: Raisin Dataset (Cinar, Koklu, dan Tasdemir, 2020), "
    "900 sampel. DOI: 10.30855/gmbd.2020.03.03"
)
