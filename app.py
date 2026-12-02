
import os
import joblib
import streamlit as st

from preprocessing import preprocess_text


# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

MODEL_PATH = "models/model_klasifikasi.joblib"

st.set_page_config(
    page_title="Klasifikasi Berita",
    page_icon="📰",
    layout="centered"
)


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# ==========================================
# TAMPILAN APLIKASI
# ==========================================

st.title("📰 Klasifikasi Berita Daring")

st.write(
    """
    Aplikasi ini digunakan untuk mengklasifikasikan
    dokumen berita daring ke dalam empat kategori:
    **Olahraga, Politik, Ekonomi, dan Kesehatan**.

    Metode yang digunakan adalah TF-IDF dan
    algoritma Multinomial Naive Bayes.
    """
)

st.divider()


# ==========================================
# VALIDASI MODEL
# ==========================================

if model is None:

    st.error(
        "Model belum ditemukan. "
        "Silakan jalankan train_model.py terlebih dahulu."
    )

    st.stop()


# ==========================================
# INPUT BERITA
# ==========================================

st.subheader("Masukkan Dokumen Berita")

teks_berita = st.text_area(
    "Teks berita",
    height=250,
    placeholder="Masukkan judul dan isi berita di sini..."
)


# ==========================================
# PROSES KLASIFIKASI
# ==========================================

if st.button(
    "Klasifikasikan Berita",
    type="primary",
    use_container_width=True
):

    if not teks_berita.strip():

        st.warning(
            "Silakan masukkan teks berita terlebih dahulu."
        )

    else:

        with st.spinner("Sedang melakukan klasifikasi..."):

            # Preprocessing
            teks_bersih = preprocess_text(teks_berita)

            if not teks_bersih.strip():

                st.warning(
                    "Teks tidak memiliki kata yang dapat diproses."
                )

            else:

                # Prediksi kategori
                hasil_prediksi = model.predict(
                    [teks_bersih]
                )[0]

                # Menghitung probabilitas setiap kategori
                probabilitas = model.predict_proba(
                    [teks_bersih]
                )[0]

                kelas = model.named_steps[
                    "classifier"
                ].classes_

                st.divider()

                st.subheader("Hasil Klasifikasi")

                st.success(
                    f"Kategori Berita: {hasil_prediksi.upper()}"
                )

                st.subheader(
                    "Distribusi Probabilitas Prediksi"
                )

                for nama_kelas, nilai in sorted(
                    zip(kelas, probabilitas),
                    key=lambda x: x[1],
                    reverse=True
                ):

                    persentase = nilai * 100

                    st.write(
                        f"**{nama_kelas.capitalize()}** "
                        f"({persentase:.2f}%)"
                    )

                    st.progress(float(nilai))

                st.caption(
                    "Nilai probabilitas merupakan estimasi "
                    "model dan bukan jaminan tingkat kebenaran "
                    "prediksi."
                )

