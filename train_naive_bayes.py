
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocessing import preprocess_for_classical


# ==========================================
# 1. PERSIAPAN PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "spam.csv"
MODEL_PATH = BASE_DIR / "hasil_model" / "naive_bayes_tfidf.joblib"


# ==========================================
# 2. MEMUAT DATASET
# ==========================================

print("Memuat dataset...")

df = pd.read_csv(DATASET_PATH)

print("Jumlah data awal:", len(df))
print("Kolom dataset:", df.columns.tolist())


# ==========================================
# 3. MEMBERSIHKAN DATASET
# ==========================================

df = df[["Category", "Message"]].copy()

df.dropna(subset=["Category", "Message"], inplace=True)

df["Category"] = df["Category"].astype(str).str.lower().str.strip()
df["Message"] = df["Message"].astype(str).str.strip()

df = df[df["Message"] != ""]
df = df.drop_duplicates()

label_mapping = {
    "ham": 0,
    "not spam": 0,
    "non-spam": 0,
    "nonspam": 0,
    "legitimate": 0,
    "safe": 0,
    "0": 0,
    "spam": 1,
    "1": 1
}

df["Category"] = df["Category"].map(label_mapping)

df.dropna(subset=["Category"], inplace=True)

df["Category"] = df["Category"].astype(int)

X = df["Message"]
y = df["Category"]

print("\nJumlah data setelah dibersihkan:", len(df))
print("Distribusi label:")
print(y.value_counts())


# ==========================================
# 4. MEMBAGI DATASET
# ==========================================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.125,
    random_state=42,
    stratify=y_train_val
)

print("\nPembagian dataset:")
print("Data training :", len(X_train))
print("Data validasi :", len(X_val))
print("Data testing  :", len(X_test))


# ==========================================
# 5. PREPROCESSING TEKS
# ==========================================

print("\nMelakukan preprocessing teks...")

X_train_clean = X_train.apply(preprocess_for_classical)
X_test_clean = X_test.apply(preprocess_for_classical)


# ==========================================
# 6. TF-IDF VECTORIZATION
# ==========================================

print("\nMelakukan TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train_clean)
X_test_tfidf = tfidf.transform(X_test_clean)


# ==========================================
# 7. MELATIH NAIVE BAYES
# ==========================================

print("\nMelatih model Naive Bayes...")

nb_model = MultinomialNB(alpha=1.0)

nb_model.fit(X_train_tfidf, y_train)


# ==========================================
# 8. EVALUASI MODEL
# ==========================================

print("\nMelakukan evaluasi...")

y_pred = nb_model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n===== HASIL EVALUASI NAIVE BAYES =====")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")


# ==========================================
# 9. MENYIMPAN MODEL
# ==========================================

model_package = {
    "model": nb_model,
    "tfidf": tfidf
}

joblib.dump(model_package, MODEL_PATH)

print("\nModel berhasil disimpan!")
print("Lokasi:", MODEL_PATH)

print("\nVersi scikit-learn saat ini:")
import sklearn
print(sklearn.__version__)

print("\nPROSES SELESAI.")
