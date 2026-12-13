
import re
import pandas as pd

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# 1. MEMBACA DATASET
df = pd.read_csv("dataset_youtube_ai_generatif.csv")

print(f"Jumlah data awal: {len(df)}")


# 2. KAMUS NORMALISASI KATA TIDAK BAKU & SINGKATAN
KAMUS_NORMALISASI = {
    "gw": "saya",
    "gua": "saya",
    "aku": "saya",
    "sy": "saya",

    "nggak": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "tdk": "tidak",

    "udah": "sudah",
    "dah": "sudah",
    "udh": "sudah",

    "kalo": "kalau",
    "kl": "kalau",
    "bener": "benar",
    "bnr": "benar",

    "makasih": "terima kasih",
    "mksih": "terima kasih",
    "thx": "terima kasih",

    "kls": "kelas",
    "pake": "pakai",
    "ngetes": "tes",
    "ted": "tes",

    "ngasal": "asal",
    "ngobrolin": "membahas",
    "pengin": "ingin",
    "pengen": "ingin",

    "bgt": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "dr": "dari",
    "jd": "jadi",
    "jgn": "jangan",

    "bisa": "bisa",
    "krn": "karena",
    "karna": "karena",
    "tp": "tapi",
    "tpi": "tapi",

    "sm": "sama",
    "dlm": "dalam",
    "org": "orang",
    "min": "admin",
}


# 3. INISIALISASI STEMMER & STOPWORD SASTRAWI
stemmer = StemmerFactory().create_stemmer()
stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

# Mempertahankan kata negasi agar polaritas sentimen
# tidak berubah akibat penghapusan stopword.
KATA_NEGASI = {
    "tidak",
    "bukan",
    "jangan",
    "belum",
    "kurang",
    "tanpa"
}

stopwords = stopwords - KATA_NEGASI

# 4. FUNGSI PREPROCESSING TEKS

def preprocess_text(teks):

    teks = str(teks)

    # a. Menghapus token privasi, URL, mention, dan tagar
    teks = re.sub(
        r"\[(USER|EMAIL|NO_TELP)\]",
        " ",
        teks
    )

    teks = re.sub(
        r"http\S+|www\.\S+",
        " ",
        teks
    )

    teks = re.sub(
        r"[@#]\w+",
        " ",
        teks
    )

    # b. Menghapus emotikon teks dan karakter non-ASCII
    teks = re.sub(
        r":\s?[vVpPdD3\(\)]+",
        " ",
        teks
    )

    teks = teks.encode(
        "ascii",
        "ignore"
    ).decode("ascii")

    # c. Case folding (mengubah seluruh huruf menjadi kecil)

    teks = teks.lower()

    # d. Cleaning (menghapus angka dan tanda baca)
    teks = re.sub(
        r"[^a-z\s]",
        " ",
        teks
    )

    teks = re.sub(
        r"\s+",
        " ",
        teks
    ).strip()

    # e. Tokenisasi (memisahkan teks menjadi kata)
    tokens = teks.split()

    # f. Normalisasi kata tidak baku dan singkatan
    tokens_norm = []

    for token in tokens:

        if token in KAMUS_NORMALISASI:
            tokens_norm.extend(
                KAMUS_NORMALISASI[token].split()
            )

        else:
            tokens_norm.append(token)

    # g. Stopword removal dan penghapusan kata terlalu pendek
    tokens_clean = [
        token
        for token in tokens_norm
        if token not in stopwords and len(token) > 1
    ]

    # h. Stemming (mengubah kata menjadi kata dasar)
    hasil_stemmed = stemmer.stem(
        " ".join(tokens_clean)
    )

    return hasil_stemmed


# 5. MENJALANKAN PREPROCESSING
print("\nSedang menjalankan preprocessing (mohon tunggu sebentar)...")

df["teks_bersih"] = df["teks"].apply(preprocess_text)

# 6. MENGHAPUS HASIL PREPROCESSING KOSONG
df_clean = df[
    df["teks_bersih"].str.strip() != ""
].reset_index(drop=True)

# 7. MENYIMPAN DATASET HASIL PREPROCESSING
output_file = "dataset_youtube_preprocessed.csv"

df_clean.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


# 8. MENAMPILKAN INFORMASI HASIL PREPROCESSING
print("\n========== HASIL PREPROCESSING ==========")

print(f"Jumlah data awal       : {len(df)}")
print(f"Jumlah data siap model : {len(df_clean)}")
print(f"File tersimpan         : {output_file}")


# 9. CONTOH SEBELUM & SESUDAH PREPROCESSING
print("\n=== 10 CONTOH SEBELUM & SESUDAH PREPROCESSING ===\n")

for i, row in df_clean.head(10).iterrows():

    print(f"[{i + 1}] SEBELUM : {row['teks']}")
    print(f"    SESUDAH : {row['teks_bersih']}\n")
