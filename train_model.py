import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).parent

# 1. Membaca data
df = pd.read_csv(BASE_DIR / "dataset/student_study_habits_ai_impact.csv")

# 2. Fitur untuk clustering (tanpa target, semua fitur numerik)
fitur = ["Study_Hours_Per_Day", "Attendance_Percentage", "AI_Tools_Usage_Hours",
         "Sleep_Hours_Per_Night", "Previous_GPA", "Final_Exam_Score"]
X = df[fitur]

# 3. Model utama: KMeans dengan scaling
K = 3
model = make_pipeline(StandardScaler(), KMeans(n_clusters=K, n_init=10, random_state=42))
labels = model.fit_predict(X)
Xs = model[0].transform(X)

# 4. Evaluasi dengan Silhouette Score
sil_kmeans = silhouette_score(Xs, labels)
print("KMeans (k=3) Silhouette:", round(sil_kmeans, 4))

# 5. Pembanding: Agglomerative Clustering
agg_labels = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xs)
sil_agg = silhouette_score(Xs, agg_labels)
print("Agglomerative (k=3) Silhouette:", round(sil_agg, 4))

# 6. Nama cluster berdasarkan profil rata-rata
nama_cluster = {
    0: "Mahasiswa dengan IPK Awal Rendah",
    1: "Mahasiswa Belajar Terbatas",
    2: "Mahasiswa Rajin dan Berprestasi",
}

# 7. Simpan model beserta nama cluster
joblib.dump({"model": model, "nama": nama_cluster, "fitur": fitur},
            BASE_DIR / "model_klaster.pkl")
print("Model berhasil disimpan sebagai model_klaster.pkl")