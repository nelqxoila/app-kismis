import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Konfigurasi halaman harus diletakkan sebelum komponen Streamlit lainnya
st.set_page_config(layout="wide")

# Lokasi file mengikuti folder tempat file ini berada
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset/raisin_dataset.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.sidebar.markdown("#### Halaman EDA 🔍")

st.title("Exploratory Data Analysis")
st.write("Eksplorasi data morfologi kismis varietas Kecimen dan Besni")

kolom_angka = [k for k in df.columns if k != "Class"]

# Summary Card
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Data", len(df))
c2.metric("Jumlah Atribut", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))

st.subheader("Sampel Data Kismis")
st.dataframe(df.head(), width="stretch")

st.subheader("Statistik Deskriptif")
st.dataframe(df[kolom_angka].describe().T, width="stretch")

# Visualisasi 1: jumlah data per varietas
st.subheader("1. Distribusi Varietas")
fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(data=df, x="Class", hue="Class", ax=ax)
ax.set_xlabel("Varietas")
ax.set_ylabel("Frekuensi")
st.pyplot(fig)
plt.close(fig)

# Visualisasi 2: distribusi fitur per varietas
st.subheader("2. Distribusi Fitur per Varietas")
pilihan = st.selectbox("Pilih fitur", kolom_angka)
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df, x=pilihan, hue="Class", bins=30, kde=True, ax=ax)
ax.set_ylabel("Frekuensi")
st.pyplot(fig)
plt.close(fig)

# Visualisasi 3: hubungan dua fitur
st.subheader("3. Hubungan Major Axis Length dan Perimeter")
fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(data=df, x="MajorAxisLength", y="Perimeter", hue="Class", ax=ax)
st.pyplot(fig)
plt.close(fig)

# Visualisasi 4: korelasi
st.subheader("4. Korelasi Antarvariabel")
fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(df[kolom_angka].corr(), annot=True, fmt=".2f", cmap="Blues",
            vmin=-1, vmax=1, ax=ax)
ax.set_title("Matriks Korelasi")
st.pyplot(fig)
plt.close(fig)

st.info("Catatan: korelasi bukan menunjukkan hubungan sebab akibat")
