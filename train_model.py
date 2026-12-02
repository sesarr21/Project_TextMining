
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocessing import preprocess_text


# ==========================================
# KONFIGURASI
# ==========================================

DATASET_PATH = "dataset/berita.csv"
MODEL_PATH = "models/model_klasifikasi.joblib"
REPORT_PATH = "hasil/classification_report.txt"
CM_PATH = "hasil/confusion_matrix.png"

KATEGORI = [
    "olahraga",
    "politik",
    "ekonomi",
    "kesehatan"
]

TEST_SIZE = 0.2
RANDOM_STATE = 42


# ==========================================
# PERSIAPAN FOLDER
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("hasil", exist_ok=True)


# ==========================================
# MEMBACA DATASET
# ==========================================

print("Membaca dataset...")

df = pd.read_csv(
    DATASET_PATH,
    encoding="utf-8",
    engine="python"
)

required_columns = [
    "judul_berita",
    "isi_konten",
    "kategori"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Kolom '{column}' tidak ditemukan dalam dataset."
        )

# Menghapus data kosong
df = df.dropna(
    subset=["judul_berita", "isi_konten", "kategori"]
).copy()

# Menyeragamkan label
df["kategori"] = (
    df["kategori"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Menghapus kategori di luar empat kelas
df = df[df["kategori"].isin(KATEGORI)].copy()

# Menggabungkan judul dan isi berita
df["teks"] = (
    df["judul_berita"].astype(str)
    + " "
    + df["isi_konten"].astype(str)
)

# Menghapus dokumen duplikat
df = df.drop_duplicates(
    subset=["teks"]
).copy()

# Menghapus teks kosong
df = df[
    df["teks"].str.strip().ne("")
].copy()

print("\nDistribusi dataset:")
print(df["kategori"].value_counts())

print("\nTotal dokumen:", len(df))


# ==========================================
# TEXT PREPROCESSING
# ==========================================

print("\nMelakukan preprocessing...")

df["teks_bersih"] = df["teks"].apply(
    preprocess_text
)

# Menghapus dokumen yang kosong setelah preprocessing
df = df[
    df["teks_bersih"].str.strip().ne("")
].copy()

print("\nDistribusi kategori setelah preprocessing:")
print(df["kategori"].value_counts())

print("\nKategori yang tidak ditemukan:")
print(set(KATEGORI) - set(df["kategori"].unique()))

print("\nKategori yang ditemukan:")
print(df["kategori"].unique())

print("\nKategori yang hilang:")
print(set(KATEGORI) - set(df["kategori"].unique()))

print("Preprocessing selesai.")
print("Total dokumen bersih:", len(df))


# ==========================================
# DATA SPLITTING
# ==========================================

X = df["teks_bersih"]
y = df["kategori"]

# Memastikan setiap kategori memiliki data cukup
jumlah_kelas = y.value_counts()

# if len(jumlah_kelas) != 4:
#     raise ValueError(
#         "Dataset harus memiliki keempat kategori berita."
#     )

if jumlah_kelas.min() < 2:
    raise ValueError(
        "Setiap kategori minimal harus memiliki 2 dokumen."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nPembagian dataset:")
print("Data training:", len(X_train))
print("Data testing :", len(X_test))


# ==========================================
# MEMBANGUN PIPELINE MODEL
# ==========================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True
            
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=1.0)
    )
])


# ==========================================
# TRAINING MODEL
# ==========================================

print("\nMelatih model Multinomial Naive Bayes...")

model.fit(X_train, y_train)

print("Training selesai.")


# ==========================================
# PREDIKSI DATA TESTING
# ==========================================

print("\nMelakukan prediksi...")

y_pred = model.predict(X_test)

# ==========================================
# ANALISIS KESALAHAN PREDIKSI
# ==========================================

hasil_prediksi = pd.DataFrame({
    "teks": X_test,
    "kategori_asli": y_test,
    "kategori_prediksi": y_pred
})

# Mengambil dokumen yang salah diklasifikasikan
salah_prediksi = hasil_prediksi[
    hasil_prediksi["kategori_asli"] !=
    hasil_prediksi["kategori_prediksi"]
]

print("\n================================")
print("ANALISIS KESALAHAN PREDIKSI")
print("================================")

print("Total prediksi salah:", len(salah_prediksi))

print("\nDistribusi kesalahan:")
print(
    salah_prediksi.groupby(
        ["kategori_asli", "kategori_prediksi"]
    ).size()
)

print("\nContoh berita yang salah diklasifikasikan:")

for _, row in salah_prediksi.head(15).iterrows():
    print("\n-----------------------------")
    print("Kategori asli     :", row["kategori_asli"])
    print("Kategori prediksi :", row["kategori_prediksi"])
    print("Isi berita        :", row["teks"][:500])

# ==========================================
# EVALUASI MODEL
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

report = classification_report(
    y_test,
    y_pred,
    labels=KATEGORI,
    target_names=KATEGORI,
    zero_division=0
)

print("\n================================")
print("HASIL EVALUASI MODEL")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(report)


# ==========================================
# MENYIMPAN HASIL EVALUASI
# ==========================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("HASIL EVALUASI MODEL\n")
    file.write("====================\n\n")

    file.write(
        f"Total dataset: {len(df)}\n"
    )

    file.write(
        f"Data training: {len(X_train)}\n"
    )

    file.write(
        f"Data testing: {len(X_test)}\n\n"
    )

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(report)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=KATEGORI
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=KATEGORI
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.xlabel("Prediksi")
plt.ylabel("Kategori Sebenarnya")
plt.tight_layout()

plt.savefig(
    CM_PATH,
    dpi=300
)

plt.close()

print("Confusion matrix berhasil disimpan.")


# ==========================================
# MENYIMPAN MODEL
# ==========================================

joblib.dump(
    model,
    MODEL_PATH
)

print("\n================================")
print("PROSES SELESAI")
print("================================")

print("Model disimpan:", MODEL_PATH)
print("Laporan evaluasi:", REPORT_PATH)
print("Confusion matrix:", CM_PATH)
