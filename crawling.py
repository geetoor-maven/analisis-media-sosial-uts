
import re
import pandas as pd

from datetime import datetime, timedelta
from youtube_comment_downloader import (
    YoutubeCommentDownloader,
    SORT_BY_RECENT
)

# 1. KONFIGURASI URL VIDEO YOUTUBE
VIDEO_URLS = [
    ("https://www.youtube.com/watch?v=9H8yqvCY4vk", "kampus"),
    ("https://www.youtube.com/watch?v=aF84VDLu1oA", "kampus"),
    ("https://www.youtube.com/watch?v=UYp32dGr5X8", "kampus"),
    ("https://www.youtube.com/watch?v=a4H9HSkqNuQ", "kampus"),
    ("https://www.youtube.com/watch?v=LTVcrA1q78w", "kampus"),
    ("https://www.youtube.com/watch?v=JHR9tCsPvx0", "kampus"),
    ("https://www.youtube.com/watch?v=aey4xkrz7zE", "tempat_kerja"),
    ("https://www.youtube.com/watch?v=oZh7SpRN1sk", "tempat_kerja"),
    ("https://www.youtube.com/watch?v=NnGB0Hhm8Yg", "tempat_kerja"),
    ("https://www.youtube.com/watch?v=waqKJZVAkn0", "tempat_kerja"),
    ("https://www.youtube.com/watch?v=bSzDNwB7YSw", "tempat_kerja"),
    ("https://www.youtube.com/watch?v=KX3QoQApoyk", "tempat_kerja"),
    ("https://www.youtube.com/watch?v=XXWvIFnuDWI", "tempat_kerja")
]

# 2. KONFIGURASI RENTANG WAKTU
# Mengambil komentar dalam 6 bulan terakhir (180 hari).
cutoff_date = datetime.now() - timedelta(days=180)
cutoff_ts = cutoff_date.timestamp()


# 3. PROSES PENGAMBILAN KOMENTAR
downloader = YoutubeCommentDownloader()
raw_data = []

for url, konteks in VIDEO_URLS:

    print(f"Mengambil komentar dari: {url} ({konteks})...")

    comments = downloader.get_comments_from_url(
        url,
        sort_by=SORT_BY_RECENT
    )

    for comment in comments:

        timestamp = comment.get("time_parsed")
        time_str = str(comment.get("time", "")).lower()

        if timestamp is not None:

            if timestamp < cutoff_ts:
                continue

            tanggal = datetime.fromtimestamp(timestamp).strftime(
                "%Y-%m-%d"
            )

        else:
            if "year" in time_str or "tahun" in time_str:
                continue

            tanggal = time_str

        # Simpan data komentar mentah.
        raw_data.append({
            "konteks": konteks,
            "tanggal": tanggal,
            "author_asli": comment.get("author", ""),
            "teks_asli": comment.get("text", ""),
            "likes": comment.get("votes", 0),
        })


# 4. MEMBUAT DATAFRAME
df = pd.DataFrame(raw_data)
print(
    f"\nTotal komentar mentah (dalam 6 bulan terakhir): {len(df)}"
)


# 5. PEMBERSIHAN DATA
df["teks_asli"] = df["teks_asli"].astype(str).str.strip()
df = df[df["teks_asli"] != ""]
df = df.drop_duplicates(
    subset=["teks_asli"]
).reset_index(drop=True)

# 6. PENYAMARAN IDENTITAS PENGGUNA (PRIVASI)
def samarkan_privasi(teks):
    # Samarkan mention pengguna.
    teks = re.sub(r"@\w+", "[USER]", teks)
    # Samarkan alamat email.
    teks = re.sub(
        r"\b[\w\.-]+@[\w\.-]+\.\w+\b",
        "[EMAIL]",
        teks
    )

    # Samarkan nomor telepon Indonesia.
    teks = re.sub(
        r"(\+62|62|08)\d{8,13}",
        "[NO_TELP]",
        teks
    )

    return teks

df["user_id_anonim"] = [
    f"USER_{i+1:04d}"
    for i in range(len(df))
]
df["teks"] = df["teks_asli"].apply(samarkan_privasi)


# 7. SELEKSI KOLOM DATASET FINAL
df_final = df[
    [
        "user_id_anonim",
        "konteks",
        "tanggal",
        "teks",
        "likes"
    ]
]

# 8. EKSPOR DATASET KE CSV
output_file = "dataset_youtube_ai_generatif.csv"

df_final.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


# 9. INFORMASI HASIL PENGAMBILAN DATA
total_komentar = len(df_final)

print("\n========== HASIL PENGAMBILAN DATA ==========")

print(f"Total komentar unik : {total_komentar}")
print(
    "Status syarat >= 500 data:",
    "MEMENUHI" if total_komentar >= 500 else "KURANG (tambah video lagi)"
)
print(f"File tersimpan      : {output_file}")
