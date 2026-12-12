import streamlit as st

st.title("🎓 Aplikasi Prediksi Nilai Ujian Mahasiswa")
st.write(
    "Aplikasi ini menganalisis hubungan kebiasaan belajar dan penggunaan AI "
    "dengan nilai ujian akhir mahasiswa, lalu memprediksi nilai ujian "
    "berdasarkan kebiasaan tersebut."
)
st.markdown(
    """
    **Menu yang tersedia:**
    - **EDA**: eksplorasi data kebiasaan belajar, penggunaan AI, dan nilai ujian.
    - **Prediksi Nilai Ujian**: estimasi nilai ujian akhir dengan model regresi linear.
    """
)
st.sidebar.markdown("#### Halaman Utama 🏠")