import json
import pandas as pd

input_path = "data/comments.csv"
output_path = "data/youtube_comments_raw.csv"

rows = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            data = json.loads(line.strip())
            text = data.get("text", "")
            if text:
                rows.append({"comment": text})
        except json.JSONDecodeError:
            continue

df = pd.DataFrame(rows)
df.to_csv(output_path, index=False, encoding="utf-8")

print(f"Kaydedildi: {output_path} ({len(df)} yorum)")
