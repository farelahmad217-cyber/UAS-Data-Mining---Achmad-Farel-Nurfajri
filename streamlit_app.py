import streamlit as st

halaman_utama = st.Page("halaman_utama.py", title="Halaman Utama", icon="🏠")
hal_1 = st.Page("hal_1.py", title="EDA", icon="🔍")
hal_2 = st.Page("hal_2.py", title="Klasterisasi Mahasiswa", icon="🧩")

pg = st.navigation([halaman_utama, hal_1, hal_2])
pg.run()