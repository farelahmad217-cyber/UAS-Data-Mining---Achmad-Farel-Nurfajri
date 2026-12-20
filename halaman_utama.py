import streamlit as st

st.title("🎓 Aplikasi Klasterisasi Mahasiswa")
st.write(
    "Aplikasi ini mengelompokkan mahasiswa berdasarkan kebiasaan belajar, "
    "kehadiran, penggunaan AI, jam tidur, IPK sebelumnya, dan nilai ujian akhir."
)
st.markdown(
    """
    **Menu yang tersedia:**
    - **EDA**: eksplorasi data mahasiswa dan hubungan antarvariabel.
    - **Klasterisasi Mahasiswa**: menentukan kelompok profil mahasiswa dari data yang dimasukkan.
    """
)
st.sidebar.markdown("#### Halaman Utama 🏠")