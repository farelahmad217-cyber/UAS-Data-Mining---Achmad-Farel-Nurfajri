import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from data_utils import muat_data_bersih, DATA_RAW, KOLOM_NUMERIK

BASE_DIR = Path(__file__).parent

# 1. Membaca dan membersihkan data
n_awal = len(pd.read_csv(DATA_RAW, sep=";", dtype=str))
df = muat_data_bersih()
print("Jumlah data setelah dibersihkan:", len(df))

# 2. Fitur untuk clustering
fitur = KOLOM_NUMERIK
X = df[fitur]

# 3. Model utama: KMeans dengan scaling
K = 3
model = make_pipeline(StandardScaler(), KMeans(n_clusters=K, n_init=10, random_state=42))
labels = model.fit_predict(X)
Xs = model[0].transform(X)

# 4. Pembanding: Agglomerative Clustering
agg_labels = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xs)

# 5. Evaluasi
sil_kmeans = round(float(silhouette_score(Xs, labels)), 4)
sil_agg = round(float(silhouette_score(Xs, agg_labels)), 4)
print("KMeans (k=3) Silhouette:", sil_kmeans)
print("Agglomerative (k=3) Silhouette:", sil_agg)

# 6. Nama cluster berdasarkan profil rata-rata
df["cluster"] = labels
print(df.groupby("cluster")[fitur].mean().round(2).T)
nama_cluster = {
    0: "Mahasiswa dengan IPK Awal Rendah",
    1: "Mahasiswa Belajar Terbatas",
    2: "Mahasiswa Rajin dan Berprestasi",
}

# 7. Informasi untuk ditampilkan di aplikasi
info_model = {
    "n_awal": n_awal,
    "n_bersih": len(df),
    "silhouette": sil_kmeans,
    "silhouette_pembanding": sil_agg,
}

# 8. Simpan model beserta informasinya
joblib.dump({"model": model, "nama": nama_cluster, "fitur": fitur, "info": info_model},
            BASE_DIR / "model_klaster.pkl")
print("Model berhasil disimpan sebagai model_klaster.pkl")