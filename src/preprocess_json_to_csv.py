import json
import re
import pandas as pd
import nltk
import string

# İlk çalıştırmada indirilir
nltk.download('stopwords')

from nltk.corpus import stopwords

# Türkçe stopwords listesi
STOPWORDS = set(stopwords.words("turkish"))

# Noktalama karakterleri
PUNCT = string.punctuation + "“”‘’…—–"


def clean_text(text: str) -> str:
    """NLTK stopwords + noktalama + tek satır temizleme
    -> ve sonuç tek bir string olarak tırnak içinde döner."""

    # newline temizle
    text = text.replace("\n", " ").replace("\r", " ")

    # noktalama temizle
    text = text.translate(str.maketrans("", "", PUNCT))

    # küçük harf
    text = text.lower()

    # split
    tokens = text.split()

    # stopwords temizle
    tokens = [t for t in tokens if t not in STOPWORDS]

    # birleştir
    cleaned = " ".join(tokens).strip()

    # CSV’de bozulmasın diye tırnak ekle
    cleaned = f"\"{cleaned}\""

    return cleaned


def main():
    input_path = "data/youtube_comments_labeled.csv"     # youtube-comment-downloader çıktısı
    output_path = "data/youtube_comments_clean.csv"

    cleaned_rows = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                data = json.loads(line)
            except:
                continue

            text = data.get("text", "")
            if not text:
                continue

            cleaned = clean_text(text)

            cleaned_rows.append({"comment_clean": cleaned})

    df = pd.DataFrame(cleaned_rows)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"{len(df)} yorum temizlendi → {output_path}")


if __name__ == "__main__":
    main()