import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_RAW = BASE_DIR / "dataset/student_study_habits_ai_impact.csv"

KOLOM_NUMERIK = ["Study_Hours_Per_Day", "Attendance_Percentage", "AI_Tools_Usage_Hours",
                 "Sleep_Hours_Per_Night", "Previous_GPA", "Final_Exam_Score"]

def ubah_angka(x):
    if pd.isna(x) or str(x).strip() == "":
        return np.nan
    s = str(x).strip()
    if "," in s:
        # format jam:menit yang tersimpan sebagai pecahan hari dari Excel
        total_menit = round(float(s.replace(",", ".")) * 24 * 60)
        jam, menit = divmod(total_menit, 60)
        return jam + menit / 100
    bagian = s.split(".")
    if len(bagian) > 2:
        s = bagian[0] + "." + bagian[1]
    return float(s)

def muat_data_bersih():
    df = pd.read_csv(DATA_RAW, sep=";", dtype=str)
    df["AI_Usage_Purpose"] = df["AI_Usage_Purpose"].str.strip()
    for k in KOLOM_NUMERIK:
        df[k] = df[k].apply(ubah_angka)
    df = df.dropna().reset_index(drop=True)
    df = df[df["Previous_GPA"].between(0, 4)
            & (df["Attendance_Percentage"] <= 100)
            & (df["Final_Exam_Score"] <= 100)].reset_index(drop=True)
    return df