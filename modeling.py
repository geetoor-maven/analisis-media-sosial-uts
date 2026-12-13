
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


df = pd.read_csv("dataset_youtube_labeled.csv")

df["teks_bersih"] = df["teks_bersih"].fillna("").astype(str)

df["sentimen"] = (
    df["sentimen"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df = df[
    df["sentimen"].isin(["positif", "netral", "negatif"])
].reset_index(drop=True)


print("Distribusi Kelas Sentimen:")
print(df["sentimen"].value_counts())

print("\nPersentase (%):")
print(
    (df["sentimen"].value_counts(normalize=True) * 100).round(2)
)


X = df["teks_bersih"]
y = df["sentimen"]
X_raw = df["teks"]

X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
    X,
    y,
    X_raw,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nJumlah Data Latih (80%): {len(X_train)}")
print(f"Jumlah Data Uji (20%): {len(X_test)}")


models = {
    "Naive Bayes": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=3000
            )
        ),
        ("clf", MultinomialNB())
    ]),

    "SVM": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=3000
            )
        ),
        ("clf", LinearSVC(random_state=42))
    ]),

    "Logistic Regression": Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=3000
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])
}


labels = ["negatif", "netral", "positif"]


for name, pipe in models.items():

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)

    print(f"\n{name}")

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    print("Confusion Matrix (Baris=Aktual, Kolom=Prediksi):")
    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )
    )

    hasil = pd.DataFrame({
        "teks_asli": raw_test.values,
        "teks_bersih": X_test.values,
        "aktual": y_test.values,
        "prediksi": y_pred
    })

    benar = hasil[
        hasil["aktual"] == hasil["prediksi"]
    ].head(2)

    salah = hasil[
        hasil["aktual"] != hasil["prediksi"]
    ].head(2)

    print("\nContoh Prediksi BENAR:")

    for _, row in benar.iterrows():
        print(
            f"Aktual: {row['aktual']} | "
            f"Prediksi: {row['prediksi']} | "
            f"Teks: {row['teks_asli'][:100]}..."
        )

    print("\nContoh Prediksi SALAH:")

    if len(salah) == 0:
        print("Tidak ada kesalahan prediksi.")
    else:
        for _, row in salah.iterrows():
            print(
                f"Aktual: {row['aktual']} | "
                f"Prediksi: {row['prediksi']} | "
                f"Teks: {row['teks_asli'][:100]}..."
            )
