import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_nilai.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.sidebar.markdown("#### Halaman Prediksi 💡")
st.title("Prediksi Nilai Ujian Akhir Mahasiswa")
st.write("Masukkan kebiasaan belajar dan penggunaan AI untuk memperoleh estimasi nilai ujian akhir.")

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
    purpose = st.selectbox("Tujuan penggunaan AI",
                           ["Summarization", "Concept Understanding",
                            "Direct Assignment Solving", "Not Used"])

if st.button("Prediksi Nilai Ujian", type="primary"):
    data_baru = pd.DataFrame([{
        "Study_Hours_Per_Day": study,
        "Attendance_Percentage": attendance,
        "AI_Tools_Usage_Hours": ai_hours,
        "Sleep_Hours_Per_Night": sleep,
        "Previous_GPA": gpa,
        "AI_Usage_Purpose": purpose,
    }])

    hasil = float(model.predict(data_baru)[0])

    st.subheader("Hasil Prediksi")
    st.metric("Estimasi Nilai Ujian Akhir", f"{hasil:.2f}")

    if 0 <= hasil <= 100:
        st.success(f"Estimasi nilai ujian akhir mahasiswa adalah {hasil:.2f}.")
    else:
        st.warning(f"Model menghasilkan estimasi {hasil:.2f}, di luar rentang 0–100. Hasil perlu ditinjau.")

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru)

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan jaminan nilai ujian mahasiswa."
)