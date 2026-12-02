import os
import re
import time
import hashlib
import logging
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

import requests
import feedparser
import pandas as pd
import trafilatura


# ==========================================
# KONFIGURASI
# ==========================================

OUTPUT_PATH = "dataset/berita.csv"

MAX_ARTICLES_PER_CATEGORY = 100
REQUEST_DELAY = 3
MIN_CONTENT_LENGTH = 300

# Feed kanal Detik
FEEDS = {
    "olahraga": [
        "https://sport.detik.com/rss",
    ],
    "politik": [
        "https://news.detik.com/berita/rss",
        "https://news.detik.com/pemilu/rss",
    ],
    "ekonomi": [
        "https://finance.detik.com/rss",
    ],
    "kesehatan": [
        "https://health.detik.com/rss",
    ],
}

# Kata kunci untuk menyaring berita politik dari detikNews.
# Ini penyaringan awal, bukan jaminan label benar.
POLITIK_KEYWORDS = [
    # Lembaga & Jabatan Legislatif/Elektoral
    'dpr', 'mpr', 'dpd', 'parlemen', 'senayan', 'komisi i', 'komisi ii', 'komisi iii',
    'fraksi', 'baleg', 'pansus', 'panja', 'hak angket', 'hak interpelasi', 'paripurna',
    'kpu', 'bawaslu', 'dkpp', 'mahkamah konstitusi',

    # Partai & Dinamika Kekuasaan
    'partai', 'parpol', 'koalisi', 'oposisi', 'kader', 'ketum', 'sekjen', 'dpp', 'dpw', 'dpc',
    'pdip', 'gerindra', 'golkar', 'pkb', 'nasdem', 'pks', 'demokrat', 'pan', 'ppp', 'psi', 'perindo',
    'reshuffle', 'kabinet', 'istana negara', 'politik', 'politisi', 'pengamat politik',

    # Elektoral & Konstitusi
    'pemilu', 'pilkada', 'pilpres', 'pileg', 'cagub', 'cawagub', 'cabup', 'cawalkot',
    'paslon', 'kampanye', 'debat capres', 'debat cagub', 'ambang batas', 'parliamentary threshold',
    'ruu', 'undang-undang', 'perppu', 'revisi uu'
]

# Blacklist untuk memblokir berita kriminal, hukum pidana umum, kecelakaan, dan topik luar domain
BLACKLIST_KEYWORDS = [
    # Kriminal & Kepolisian
    'polisi', 'polres', 'polsek', 'polda', 'kapolres', 'kapolsek', 'kapolda',
    'tersangka', 'pelaku', 'korban', 'ditangkap', 'dibekuk', 'diringkus', 'diciduk', 'buron', 'dpo',
    'penjara', 'tahanan', 'lapas', 'rutan', 'pidana', 'vonis', 'terdakwa', 'jaksa', 'kejari', 'kejati',
    'pembunuhan', 'dibunuh', 'tewas', 'mayat', 'jasad', 'mutilasi', 'penganiayaan', 'dianiaya', 'pengeroyokan',
    'pencurian', 'maling', 'begal', 'perampokan', 'curanmor', 'penipuan', 'penggelapan', 'pemerasan',
    'narkoba', 'sabu', 'ganja', 'ekstasi', 'bnn', 'judi online', 'judol', 'prostitusi',
    'asusila', 'pencabulan', 'kdrt', 'bunuh diri',

    # Kecelakaan, Bencana & Non-Politik
    'kebakaran', 'kecelakaan', 'tabrakan', 'tenggelam', 'gempa', 'banjir', 'longsor',
    'liga', 'timnas', 'gol', 'pelatih', 'stadion', 'skor', 'piala',
    'ihsg', 'saham', 'rupiah', 'inflasi', 'umkm', 'sinopsis', 'drakor', 'konser'
]

POLITIK_PATTERN = re.compile(
    r'\b(?:' + '|'.join(re.escape(k) for k in POLITIK_KEYWORDS) + r')\b',
    re.IGNORECASE
)

BLACKLIST_PATTERN = re.compile(
    r'\b(?:' + '|'.join(re.escape(k) for k in BLACKLIST_KEYWORDS) + r')\b',
    re.IGNORECASE
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
    )
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

session = requests.Session()
session.headers.update(HEADERS)


# ==========================================
# NORMALISASI URL
# ==========================================

def normalize_url(url):
    """Menghapus parameter tracking tanpa menghapus parameter penting."""
    parsed = urlparse(url)

    tracking_params = {
        "utm_source", "utm_medium", "utm_campaign",
        "utm_term", "utm_content", "fbclid", "gclid"
    }

    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query)
        if key.lower() not in tracking_params
    ]

    return urlunparse(
        parsed._replace(
            query=urlencode(query),
            fragment=""
        )
    )


# ==========================================
# MEMBACA RSS
# ==========================================

def get_rss_entries(feed_url):
    try:
        response = session.get(
            feed_url,
            timeout=20
        )

        response.raise_for_status()

        feed = feedparser.parse(response.content)

        if feed.bozo and not feed.entries:
            logging.warning(
                "RSS tidak dapat dibaca: %s",
                feed_url
            )
            return []

        return feed.entries

    except requests.RequestException as error:
        logging.error(
            "Gagal mengambil RSS %s: %s",
            feed_url,
            error
        )
        return []


# ==========================================
# FILTER BERITA POLITIK
# ==========================================

def is_politics(url, title, summary):
    url_lower = url.lower()
    title_lower = title.lower()
    text = f"{title} {summary}".lower()

    # 1. Tolak jika URL masuk sub-kanal hukum & kriminal
    if "/hukum-dan-kriminal/" in url_lower or "/kriminal/" in url_lower:
        return False

    # 2. Tolak jika JUDUL mengandung kata kunci kriminal/non-politik
    if BLACKLIST_PATTERN.search(title_lower):
        return False

    # 3. Tolak jika kombinasi judul + summary mengandung >= 2 kata blacklist
    matched_blacklist = {m.lower() for m in BLACKLIST_PATTERN.findall(text)}
    if len(matched_blacklist) >= 2:
        return False

    # 4. Wajib ada minimal 1 keyword politik yang cocok secara utuh di judul
    if not POLITIK_PATTERN.search(title_lower):
        return False

    # 5. Wajib ada minimal 2 keyword politik berbeda di gabungan judul + summary
    matched_politik = {m.lower() for m in POLITIK_PATTERN.findall(text)}
    return len(matched_politik) >= 2


# ==========================================
# MENGAMBIL ISI ARTIKEL
# ==========================================

def extract_article(url):
    try:
        response = session.get(
            url,
            timeout=25
        )

        response.raise_for_status()

        # Hanya mengambil halaman dari domain Detik.
        hostname = urlparse(response.url).hostname or ""

        if not hostname.endswith("detik.com"):
            logging.warning("Domain bukan Detik: %s", url)
            return None

        content = trafilatura.extract(
            response.text,
            include_comments=False,
            include_tables=False,
            favor_precision=True
        )

        if not content:
            return None

        content = re.sub(r"\s+", " ", content).strip()

        if len(content) < MIN_CONTENT_LENGTH:
            return None

        return content

    except requests.RequestException as error:
        logging.warning(
            "Gagal mengambil artikel %s: %s",
            url,
            error
        )
        return None


# ==========================================
# MENGAMBIL TANGGAL ARTIKEL
# ==========================================

def get_article_date(entry):
    parsed_date = (
        entry.get("published_parsed")
        or entry.get("updated_parsed")
    )

    if parsed_date:
        try:
            return datetime(
                *parsed_date[:6],
                tzinfo=timezone.utc
            ).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            pass

    return None


# ==========================================
# HASH KONTEN
# ==========================================

def generate_hash(content):
    return hashlib.sha256(
        content.lower().encode("utf-8")
    ).hexdigest()


# ==========================================
# SCRAPING PER KATEGORI
# ==========================================

def scrape_category(category, feed_urls):
    logging.info("Mulai scraping kategori: %s", category)

    articles = []
    visited_urls = set()

    for feed_url in feed_urls:
        if len(articles) >= MAX_ARTICLES_PER_CATEGORY:
            break

        logging.info("Membaca RSS: %s", feed_url)

        entries = get_rss_entries(feed_url)

        logging.info(
            "Jumlah entri RSS ditemukan: %s",
            len(entries)
        )

        for entry in entries:
            if len(articles) >= MAX_ARTICLES_PER_CATEGORY:
                break

            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            summary = entry.get("summary", "")

            if not title or not link:
                continue

            url = normalize_url(link)

            if url in visited_urls:
                continue

            visited_urls.add(url)

            # Filter khusus kategori politik.
            if category == "politik":
                if not is_politics(url, title, summary):
                    continue

            logging.info("Mengambil: %s", title)

            content = extract_article(url)

            if not content:
                logging.warning(
                    "Artikel dilewati karena isi tidak berhasil diekstrak."
                )
                continue

            article = {
                "judul_berita": title,
                "link": url,
                "tanggal": get_article_date(entry),
                "isi_konten": content,
                "kategori": category,
                "sumber": "Detik.com",
                "content_hash": generate_hash(content),
            }

            articles.append(article)

            logging.info(
                "Berhasil: %s (%s/%s)",
                category,
                len(articles),
                MAX_ARTICLES_PER_CATEGORY
            )

            time.sleep(REQUEST_DELAY)

    logging.info(
        "Selesai kategori %s: %s artikel",
        category,
        len(articles)
    )

    return articles


# ==========================================
# SCRAPING SEMUA KATEGORI
# ==========================================

def scrape_all_categories():
    all_articles = []

    for category, feed_urls in FEEDS.items():
        category_articles = scrape_category(
            category,
            feed_urls
        )

        all_articles.extend(category_articles)

    return all_articles


# ==========================================
# MEMBERSIHKAN DATASET
# ==========================================

def clean_dataset(articles):
    if not articles:
        return pd.DataFrame()

    df = pd.DataFrame(articles)

    df = df.dropna(
        subset=[
            "judul_berita",
            "isi_konten",
            "kategori"
        ]
    )

    df["judul_berita"] = (
        df["judul_berita"].astype(str).str.strip()
    )

    df["isi_konten"] = (
        df["isi_konten"].astype(str).str.strip()
    )

    df = df[
        df["isi_konten"].str.len() >= MIN_CONTENT_LENGTH
    ]

    # Menghapus artikel duplikat.
    df = df.drop_duplicates(subset=["link"])
    df = df.drop_duplicates(subset=["content_hash"])

    return df.reset_index(drop=True)


# ==========================================
# MENYIMPAN DATASET
# ==========================================

def save_dataset(df):
    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    if df.empty:
        logging.warning("Tidak ada artikel untuk disimpan.")
        return

    # Gabungkan dengan dataset sebelumnya jika tersedia.
    if os.path.exists(OUTPUT_PATH):
        old_df = pd.read_csv(
            OUTPUT_PATH,
            encoding="utf-8"
        )

        df = pd.concat(
            [old_df, df],
            ignore_index=True
        )

        df = df.drop_duplicates(subset=["link"])
        df = df.drop_duplicates(subset=["content_hash"])

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    logging.info("Dataset disimpan: %s", OUTPUT_PATH)


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():
    print("=" * 50)
    print("SCRAPER DATASET BERITA DETIK.COM")
    print("=" * 50)

    articles = scrape_all_categories()

    df = clean_dataset(articles)

    if df.empty:
        print("\nTidak ada artikel berhasil dikumpulkan.")
        return

    save_dataset(df)

    print("\nDistribusi kategori hasil scraping:")
    print(df["kategori"].value_counts())

    print("\nTotal artikel sesi ini:", len(df))

    print("\nDataset tersimpan di:")
    print(OUTPUT_PATH)

    print("\nCatatan: periksa label politik secara manual.")


if __name__ == "__main__":
    main()