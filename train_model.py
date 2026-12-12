import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "dataset/dataset_bersih_titik.csv")

fitur_angka = ["Study_Hours_Per_Day", "Attendance_Percentage",
               "AI_Tools_Usage_Hours", "Sleep_Hours_Per_Night", "Previous_GPA"]
fitur_kategori = ["AI_Usage_Purpose"]
X = df[fitur_angka + fitur_kategori]
y = df["Final_Exam_Score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocess = ColumnTransformer([
    ("angka", StandardScaler(), fitur_angka),
    ("kategori", OneHotEncoder(handle_unknown="ignore"), fitur_kategori),
])
model = make_pipeline(preprocess, LinearRegression())
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("MAE :", round(mean_absolute_error(y_test, pred), 4))
print("RMSE:", round(mean_squared_error(y_test, pred) ** 0.5, 4))
print("R2  :", round(r2_score(y_test, pred), 4))

joblib.dump(model, BASE_DIR / "model_nilai.pkl")
print("Model berhasil disimpan sebagai model_nilai.pkl")