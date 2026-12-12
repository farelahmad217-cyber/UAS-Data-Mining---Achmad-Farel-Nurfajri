import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(layout="wide")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset/dataset_bersih_titik.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.sidebar.markdown("#### Halaman EDA 🔍")
st.title("Exploratory Data Analysis")
st.write("Eksplorasi kebiasaan belajar, penggunaan AI, dan nilai ujian mahasiswa.")

kolom_angka = [
    "Study_Hours_Per_Day", "Attendance_Percentage", "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night", "Previous_GPA", "Final_Exam_Score",
]

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Data", len(df))
c2.metric("Jumlah Atribut", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))

st.subheader("Sampel Data")
st.dataframe(df.head())

st.subheader("Statistik Deskriptif")
st.dataframe(df[kolom_angka].describe().T)

st.subheader("1. Distribusi Nilai Ujian Akhir")
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df, x="Final_Exam_Score", bins=20, kde=True, ax=ax)
ax.set_title("Distribusi Nilai Ujian Akhir")
ax.set_xlabel("Nilai Ujian Akhir")
ax.set_ylabel("Frekuensi")
st.pyplot(fig)
plt.close(fig)

st.subheader("2. Nilai Ujian Berdasarkan Tujuan Penggunaan AI")
rata = (df.groupby("AI_Usage_Purpose")["Final_Exam_Score"]
          .mean().sort_values(ascending=False).reset_index())
fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(data=rata, x="Final_Exam_Score", y="AI_Usage_Purpose", ax=ax)
ax.set_title("Rata-rata Nilai Ujian per Tujuan Penggunaan AI")
ax.set_xlabel("Rata-rata Nilai Ujian")
ax.set_ylabel("Tujuan Penggunaan AI")
st.pyplot(fig)
plt.close(fig)

st.subheader("3. Jam Belajar dan Nilai Ujian")
fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(data=df, x="Study_Hours_Per_Day", y="Final_Exam_Score",
                hue="AI_Usage_Purpose", alpha=0.6, ax=ax)
ax.set_title("Jam Belajar per Hari vs Nilai Ujian Akhir")
ax.set_xlabel("Jam Belajar per Hari")
ax.set_ylabel("Nilai Ujian Akhir")
st.pyplot(fig)
plt.close(fig)

st.subheader("4. Korelasi Antarvariabel")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df[kolom_angka].corr(), annot=True, fmt=".2f",
            cmap="Blues", vmin=-1, vmax=1, ax=ax)
ax.set_title("Matriks Korelasi")
st.pyplot(fig)
plt.close(fig)

st.info("Catatan: korelasi bukan menunjukkan hubungan sebab akibat.")