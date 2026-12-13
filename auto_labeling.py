
import pandas as pd


df = pd.read_csv("dataset_youtube_preprocessed.csv")

df["teks_bersih"] = df["teks_bersih"].fillna("").astype(str)


KATA_POSITIF = {
    "bagus", "baik", "keren", "mantap", "hebat",
    "membantu", "bantu", "mudah", "cepat", "efektif",
    "efisien", "kreatif", "pintar", "cerdas", "bermanfaat",
    "manfaat", "positif", "setuju", "suka", "senang",
    "cakep", "sukses", "cerah", "solusi", "lancar",
    "optimal", "unggul", "rekomendasi", "terima", "kasih",
    "lengkap", "paham", "dukung", "inovatif", "produktif",
    "juara"
}


KATA_NEGATIF = {
    "buruk", "jelek", "parah", "asal", "ngasal",
    "salah", "keliru", "sesat", "gagal", "susah",
    "sulit", "ribet", "malas", "bodoh", "nyontek",
    "contek", "plagiat", "ketergantungan", "candu",
    "bahaya", "ancaman", "takut", "khawatir", "negatif",
    "tolak", "benci", "kecewa", "sampah", "rusak",
    "hancur", "bohong", "hoaks", "lambat", "mahal",
    "rugi", "curang", "lemah"
}


KATA_NEGASI = {
    "tidak", "bukan", "jangan",
    "belum", "kurang", "tanpa"
}


def hitung_sentimen(teks):

    tokens = teks.split()
    skor = 0

    for i, kata in enumerate(tokens):

        bobot = 0

        if kata in KATA_POSITIF:
            bobot = 1

        elif kata in KATA_NEGATIF:
            bobot = -1

        if (
            bobot != 0
            and i > 0
            and tokens[i - 1] in KATA_NEGASI
        ):
            bobot = -bobot

        skor += bobot

    if skor > 0:
        return skor, "positif"

    elif skor < 0:
        return skor, "negatif"

    else:
        return skor, "netral"


hasil = df["teks_bersih"].apply(hitung_sentimen)

df["skor_lexicon"] = [h[0] for h in hasil]
df["sentimen"] = [h[1] for h in hasil]


df.to_csv(
    "dataset_youtube_labeled.csv",
    index=False,
    encoding="utf-8-sig"
)


print("Hasil Pelabelan Semi-Otomatis:")
print(df["sentimen"].value_counts())

print("\nPersentase (%):")
print(
    (df["sentimen"].value_counts(normalize=True) * 100).round(2)
)

print("\nFile tersimpan: dataset_youtube_labeled.csv")
