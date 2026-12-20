import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from data_utils import muat_data_bersih, DATA_RAW
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering

st.set_page_config(layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_klaster.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_profil():
    # Profil rata-rata tiap cluster dihitung dari data latih
    data = muat_data_bersih()
    art = load_model()
    data["cluster"] = art["model"].predict(data[art["fitur"]])
    return data.groupby("cluster")[art["fitur"]].mean()

@st.cache_data
def hitung_info():
    # Dihitung langsung dari data, supaya tidak bergantung pada isi file pkl
    art = load_model()
    n_awal = len(pd.read_csv(DATA_RAW, sep=";", dtype=str))
    df = muat_data_bersih()
    Xs = art["model"][0].transform(df[art["fitur"]])
    labels = art["model"].predict(df[art["fitur"]])
    agg = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs)
    return {
        "n_awal": n_awal,
        "n_bersih": len(df),
        "silhouette": round(float(silhouette_score(Xs, labels)), 4),
        "silhouette_pembanding": round(float(silhouette_score(Xs, agg)), 4),
    }

def format_angka(x):
    return f"{x:,}".replace(",", ".")

artefak = load_model()
model = artefak["model"]
nama = artefak["nama"]
fitur = artefak["fitur"]
info = hitung_info()
profil = load_profil()

st.sidebar.markdown("#### Halaman Klasterisasi 🧩")
st.title("Klasterisasi Mahasiswa")
st.write("Masukkan data mahasiswa untuk mengetahui kelompok profil yang paling sesuai.")

with st.expander("Tentang model"):
    st.markdown(
        f"""
        - **Algoritma**: KMeans Clustering dengan k = 3 dan StandardScaler dalam satu pipeline
        - **Fitur**: jam belajar, kehadiran, jam penggunaan AI, jam tidur, IPK sebelumnya, dan nilai ujian akhir
        - **Dataset**: {format_angka(info['n_bersih'])} baris setelah pembersihan dari {format_angka(info['n_awal'])} baris awal
        """
    )
    st.markdown("**Metrik evaluasi (Silhouette Score)**")
    st.table(pd.DataFrame({
        "Model": ["KMeans (dipilih)", "Agglomerative Clustering"],
        "Silhouette Score": [info["silhouette"], info["silhouette_pembanding"]],
    }))

st.subheader("Input Data")
col1, col2, col3 = st.columns(3)
with col1:
    study = st.number_input("Jam belajar per hari", min_value=0.0, max_value=24.0,
                            value=4.0, step=0.25, format="%.2f")
    attendance = st.number_input("Persentase kehadiran (%)", min_value=0.0,
                                 max_value=100.0, value=85.0, step=0.5, format="%.2f")
with col2:
    ai_hours = st.number_input("Jam penggunaan AI per hari", min_value=0.0,
                               max_value=24.0, value=1.0, step=0.25, format="%.2f")
    sleep = st.number_input("Jam tidur per malam", min_value=0.0, max_value=24.0,
                            value=7.0, step=0.25, format="%.2f")
with col3:
    gpa = st.number_input("IPK sebelumnya", min_value=0.0, max_value=4.0,
                          value=3.00, step=0.01, format="%.2f")
    exam = st.number_input("Nilai ujian akhir", min_value=0.0, max_value=100.0,
                           value=70.0, step=0.5, format="%.2f")

if st.button("Tentukan Klaster", type="primary"):
    data_baru = pd.DataFrame([{
        "Study_Hours_Per_Day": study,
        "Attendance_Percentage": attendance,
        "AI_Tools_Usage_Hours": ai_hours,
        "Sleep_Hours_Per_Night": sleep,
        "Previous_GPA": gpa,
        "Final_Exam_Score": exam,
    }])[fitur]

    label = int(model.predict(data_baru)[0])

    st.subheader("Hasil Klasterisasi")
    st.metric("Kelompok Mahasiswa", nama[label])
    st.success(f"Data ini masuk ke kelompok **{nama[label]}** (cluster {label}).")

    st.subheader("Profil Rata-rata Kelompok")
    tabel = profil.rename(index=nama).T.round(2)
    st.dataframe(tabel)

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru)

st.caption(
    "Kelompok ditentukan berdasarkan kemiripan dengan profil rata-rata data latih. "
    "Hasil merupakan pengelompokan, bukan penilaian individu."
)