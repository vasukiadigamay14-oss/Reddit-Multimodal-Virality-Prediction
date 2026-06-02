import pandas as pd
import os

# -----------------------------
# CONFIG (relative paths)
# -----------------------------
TSV_PATH = "train_subset_15k.tsv"
IMAGE_DIR = "images"
OUT_CSV = "multimodal_final.csv"

# -----------------------------
# Load TSV
# -----------------------------
df = pd.read_csv(TSV_PATH, sep="\t")
df["id"] = df["id"].astype(str)

# -----------------------------
# Collect existing image IDs (FAST)
# -----------------------------
image_ids = {
    os.path.splitext(f)[0]
    for f in os.listdir(IMAGE_DIR)
    if f.endswith((".jpg", ".png"))
}

print("Images found:", len(image_ids))

# -----------------------------
# Filter rows with images
# -----------------------------
df = df[df["id"].isin(image_ids)]

# -----------------------------
# Select required columns
# -----------------------------
final_cols = [
    "id",
    "clean_title",
    "score",
    "num_comments",
    "upvote_ratio",
    "created_utc",
    "subreddit",
    "domain",
    "6_way_label"
]

df_final = df[final_cols]

# -----------------------------
# Save
# -----------------------------
df_final.to_csv(OUT_CSV, index=False)

print("Multimodal metadata CSV created")
print("Final samples:", len(df_final))
print("Saved to:", OUT_CSV)
