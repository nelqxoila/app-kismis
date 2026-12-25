import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Konfigurasi halaman harus diletakkan sebelum komponen Streamlit lainnya
st.set_page_config(layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_kismis.pkl"
DATA_PATH = BASE_DIR / "dataset/raisin_dataset.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df = load_data()

st.sidebar.markdown("#### Halaman Prediksi 💡")

st.title("Prediksi Varietas Kismis")
st.write("Masukkan 7 fitur morfologi kismis untuk memperkirakan varietasnya.")

# Urutan fitur harus sama dengan data training
fitur = ["Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity",
         "ConvexArea", "Extent", "Perimeter"]

st.subheader("Input Fitur")
st.caption("Nilai awal adalah nilai tengah (median) dataset. Ukuran dalam satuan piksel.")

kolom = st.columns(3)
nilai = {}
for i, nama in enumerate(fitur):
    pecahan = nama in ["Eccentricity", "Extent"]
    with kolom[i % 3]:
        nilai[nama] = st.number_input(
            nama,
            min_value=float(df[nama].min()),
            max_value=float(df[nama].max()),
            value=float(df[nama].median()),
            step=0.01 if pecahan else 1.0,
            format="%.4f" if pecahan else "%.2f",
        )

if st.button("Prediksi Varietas", type="primary"):
    data_baru = pd.DataFrame([nilai])
    hasil = model.predict(data_baru)[0]
    peluang = dict(zip(model.classes_, model.predict_proba(data_baru)[0]))

    st.subheader("Hasil Prediksi")
    st.metric("Varietas", hasil)
    st.success(
        f"Berdasarkan input yang diberikan, kismis diperkirakan varietas {hasil} "
        f"dengan probabilitas model {peluang[hasil]:.1%}."
    )

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru, width="stretch")

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan jaminan kebenaran varietas."
)
