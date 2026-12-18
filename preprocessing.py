
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


# Memastikan resource NLTK tersedia
def setup_nltk():
    resources = {
        "corpora/stopwords": "stopwords",
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
    }

    for resource_path, package_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


# Jalankan pemeriksaan sebelum menggunakan resource NLTK
setup_nltk()

# Menggunakan stopword bahasa Inggris sesuai notebook
english_stopwords = set(stopwords.words("english"))

# Inisialisasi Porter Stemmer
stemmer = PorterStemmer()


def clean_for_bert(text):
    """
    Cleaning ringan untuk model BERT.
    Mempertahankan tanda baca, URL, angka, dan konteks kalimat.
    """
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_for_classical(text):
    """
    Preprocessing untuk Naive Bayes + TF-IDF.
    Mengikuti tahapan preprocessing dalam notebook.
    """

    # 1. Case folding
    text = str(text).lower()

    # 2. Normalisasi URL
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URLTOKEN ",
        text
    )

    # 3. Normalisasi email
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        " EMAILTOKEN ",
        text
    )

    # 4. Tokenisasi
    tokens = word_tokenize(text)

    # 5. Mempertahankan kata alfabet dan token khusus
    tokens = [
        t for t in tokens
        if t.isalpha() or t in {"urltoken", "emailtoken"}
    ]

    # 6. Stopword removal
    tokens = [
        t for t in tokens
        if t not in english_stopwords
        or t in {"urltoken", "emailtoken"}
    ]

    # 7. Stemming
    tokens = [
        stemmer.stem(t)
        if t not in {"urltoken", "emailtoken"}
        else t
        for t in tokens
    ]

    return " ".join(tokens)
