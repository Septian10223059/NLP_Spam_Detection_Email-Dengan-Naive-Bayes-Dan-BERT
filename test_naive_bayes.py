
import joblib
from pathlib import Path

from preprocessing import preprocess_for_classical


print("=" * 55)
print("PENGUJIAN NAIVE BAYES DENGAN PREPROCESSING NOTEBOOK")
print("=" * 55)

# Menentukan lokasi folder proyek
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hasil_model" / "naive_bayes_tfidf.joblib"

try:
    # Memuat model dan TF-IDF
    saved_data = joblib.load(MODEL_PATH)

    nb_model = saved_data["model"]
    tfidf = saved_data["tfidf"]

    print("\n[BERHASIL] Model berhasil dimuat.")

    # Contoh pesan pengujian
    pesan = [
        "Congratulations! You have won a free prize. Call now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "You have been selected to receive a free gift. Visit www.example.com",
        "Please send the assignment to student@example.com"
    ]

    print("\nHASIL PREPROCESSING DAN PREDIKSI")

    for teks in pesan:

        # Preprocessing sesuai notebook
        teks_bersih = preprocess_for_classical(teks)

        # Mengubah teks menjadi fitur TF-IDF
        fitur = tfidf.transform([teks_bersih])

        # Prediksi
        prediksi = int(nb_model.predict(fitur)[0])

        # Probabilitas spam
        probabilitas = float(
            nb_model.predict_proba(fitur)[0][1]
        )

        label = "SPAM" if prediksi == 1 else "HAM"

        print("\nPesan asli:", teks)
        print("Hasil preprocessing:", teks_bersih)
        print("Prediksi:", label)
        print("Probabilitas spam:", f"{probabilitas * 100:.2f}%")

    print("\n[SELESAI] Pengujian berhasil.")

except Exception as e:
    print("\n[ERROR] Pengujian gagal.")
    print("Jenis error:", type(e).__name__)
    print("Pesan error:", e)
