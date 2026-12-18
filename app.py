
import streamlit as st
import torch
import joblib

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from preprocessing import (
    preprocess_for_classical,
    clean_for_bert
)


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Deteksi Spam NLP",
    page_icon="📩",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

NB_PATH = BASE_DIR / "hasil_model" / "naive_bayes_tfidf.joblib"
BERT_PATH = BASE_DIR / "hasil_model" / "bert_spam"

DEVICE = torch.device("cpu")


# ==========================================
# 2. MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_models():

    # Memuat Naive Bayes dan TF-IDF
    nb_data = joblib.load(NB_PATH)

    nb_model = nb_data["model"]
    tfidf = nb_data["tfidf"]

    # Memuat tokenizer BERT
    tokenizer = AutoTokenizer.from_pretrained(
        str(BERT_PATH),
        local_files_only=True
    )

    # Memuat model BERT
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        str(BERT_PATH),
        local_files_only=True
    )

    bert_model.to(DEVICE)
    bert_model.eval()

    return nb_model, tfidf, tokenizer, bert_model


# ==========================================
# 3. FUNGSI PREDIKSI NAIVE BAYES
# ==========================================

def predict_naive_bayes(text, nb_model, tfidf):

    # Preprocessing sesuai notebook
    cleaned_text = preprocess_for_classical(text)

    # Mengubah teks menjadi fitur TF-IDF
    features = tfidf.transform([cleaned_text])

    # Prediksi kelas
    prediction = int(nb_model.predict(features)[0])

    # Mengambil probabilitas kelas SPAM
    spam_index = list(nb_model.classes_).index(1)

    probability = float(
        nb_model.predict_proba(features)[0][spam_index]
    )

    label = "SPAM" if prediction == 1 else "HAM"

    return label, probability


# ==========================================
# 4. FUNGSI PREDIKSI BERT
# ==========================================

def predict_bert(text, tokenizer, bert_model):

    # Cleaning sesuai notebook
    cleaned_text = clean_for_bert(text)

    # Tokenisasi teks
    inputs = tokenizer(
        cleaned_text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Prediksi tanpa menghitung gradien
    with torch.inference_mode():

        outputs = bert_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

    label = bert_model.config.id2label[prediction]

    spam_index = bert_model.config.label2id["SPAM"]

    probability = probabilities[0][spam_index].item()

    return label, probability


# ==========================================
# 5. TAMPILAN APLIKASI
# ==========================================

st.title("📩 Deteksi Pesan Spam")
st.write(
    "Aplikasi klasifikasi pesan menggunakan "
    "Naive Bayes dan BERT."
)

st.info(
    "Masukkan sebuah pesan untuk mengetahui "
    "apakah pesan tersebut termasuk HAM atau SPAM."
)


# Memuat model
try:
    with st.spinner("Memuat model Naive Bayes dan BERT..."):

        nb_model, tfidf, tokenizer, bert_model = load_models()

    st.success("Kedua model berhasil dimuat.")

except Exception as e:

    st.error("Terjadi kesalahan ketika memuat model.")
    st.exception(e)
    st.stop()


# ==========================================
# 6. INPUT PESAN
# ==========================================

message = st.text_area(
    "Masukkan pesan yang ingin diperiksa:",
    height=150,
    placeholder="Contoh: Congratulations! You have won a free prize!"
)

if st.button("Periksa Pesan", type="primary"):

    if not message.strip():

        st.warning("Silakan masukkan pesan terlebih dahulu.")

    else:

        with st.spinner("Kedua model sedang menganalisis pesan..."):

            try:

                # Prediksi Naive Bayes
                nb_label, nb_probability = predict_naive_bayes(
                    message,
                    nb_model,
                    tfidf
                )

                # Prediksi BERT
                bert_label, bert_probability = predict_bert(
                    message,
                    tokenizer,
                    bert_model
                )

                st.subheader("Hasil Analisis")

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown("### Naive Bayes")

                    if nb_label == "SPAM":
                        st.error("Prediksi: SPAM")
                    else:
                        st.success("Prediksi: HAM")

                    st.metric(
                        "Probabilitas SPAM",
                        f"{nb_probability * 100:.2f}%"
                    )

                with col2:

                    st.markdown("### BERT")

                    if bert_label == "SPAM":
                        st.error("Prediksi: SPAM")
                    else:
                        st.success("Prediksi: HAM")

                    st.metric(
                        "Probabilitas SPAM",
                        f"{bert_probability * 100:.2f}%"
                    )

                # Perbandingan hasil
                st.divider()
                st.subheader("Perbandingan Kedua Model")

                if nb_label == bert_label:

                    st.success(
                        f"Kedua model memberikan prediksi yang sama: {nb_label}."
                    )

                else:

                    st.warning(
                        "Kedua model memberikan hasil prediksi yang berbeda."
                    )

                st.caption(
                    "Catatan: Probabilitas merupakan keluaran model, "
                    "bukan jaminan kebenaran klasifikasi."
                )

            except Exception as e:

                st.error("Terjadi kesalahan saat memproses pesan.")
                st.exception(e)
