
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("=" * 50)
print("PENGUJIAN MODEL BERT")
print("=" * 50)

model_path = "hasil_model/bert_spam"

try:
    # Menggunakan CPU
    device = torch.device("cpu")
    print("\nPerangkat:", device)

    # Memuat tokenizer dari folder lokal
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )

    print("[BERHASIL] Tokenizer berhasil dimuat.")

    # Memuat model BERT
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True
    )

    model.to(device)
    model.eval()

    print("[BERHASIL] Model BERT berhasil dimuat.")
    print("Jenis model:", type(model).__name__)
    print("Label:", model.config.id2label)

    # Pesan pengujian
    pesan = [
        "Congratulations! You have won a free prize. Call now!",
        "Hey, are we still meeting for lunch tomorrow?"
    ]

    # Tokenisasi
    inputs = tokenizer(
        pesan,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Prediksi tanpa menghitung gradien
    with torch.inference_mode():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

    print("\nHASIL PREDIKSI")

    for i, teks in enumerate(pesan):
        predicted_id = predictions[i].item()

        label = model.config.id2label[predicted_id]

        confidence = (
            probabilities[i][predicted_id].item() * 100
        )

        print("\nPesan:", teks)
        print("Prediksi:", label)
        print("Keyakinan model:", f"{confidence:.2f}%")

    print("\n[SELESAI] Pengujian BERT selesai.")

except Exception as e:
    print("\n[ERROR] Model BERT gagal diuji.")
    print("Jenis error:", type(e).__name__)
    print("Pesan error:", e)
