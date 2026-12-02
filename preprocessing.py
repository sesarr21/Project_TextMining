
import re
import string

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)

# Inisialisasi stemmer
stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

# Inisialisasi stopword remover
stopword_factory = StopWordRemoverFactory()
stopwords = set(stopword_factory.get_stop_words())

# Tambahan stopword
custom_stopwords = {
    "detik",
    "com",
    "cnn",
    "tempo",
    "tribun",
    "kumparan",
    "rep",
    "antara"
}

stopwords.update(custom_stopwords)


def clean_text(text):
    """
    Menghapus URL, HTML, angka, simbol,
    dan karakter yang tidak diperlukan.
    """

    text = str(text)

    # Case folding
    text = text.lower()

    # Menghapus URL
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Menghapus HTML
    text = re.sub(r"<.*?>", " ", text)

    # Menghapus angka
    text = re.sub(r"\d+", " ", text)

    # Menghapus tanda baca dan simbol
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Menghapus spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text):
    """
    Memecah teks menjadi token kata.
    """

    return re.findall(r"\b[a-z]{2,}\b", text)


def remove_stopwords(tokens):
    """
    Menghapus kata yang termasuk stopword.
    """

    return [
        word for word in tokens
        if word not in stopwords
    ]


def stemming(tokens):
    """
    Mengubah kata menjadi bentuk dasarnya.
    """

    return [
        stemmer.stem(word)
        for word in tokens
    ]


def preprocess_text(text):
    """
    Pipeline preprocessing lengkap.
    """

    # Cleaning dan case folding
    text = clean_text(text)

    # Tokenization
    tokens = tokenize(text)

    # Stopword removal
    tokens = remove_stopwords(tokens)

    # Stemming
    tokens = stemming(tokens)

    return " ".join(tokens)
