import argparse
import pandas as pd
import os
from tqdm import tqdm
import urllib.request
import numpy as np
import time
from urllib.error import HTTPError, URLError

# -----------------------------
# Argument parser
# -----------------------------
parser = argparse.ArgumentParser(description='r/Fakeddit image downloader')
parser.add_argument('file', type=str, help='TSV file (e.g., train_subset_15k.tsv)')
args = parser.parse_args()

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(args.file, sep="\t")
df = df.replace(np.nan, '', regex=True)
df.fillna('', inplace=True)

# -----------------------------
# Create image directory
# -----------------------------
IMAGE_DIR = "images"
if not os.path.exists(IMAGE_DIR):
    os.makedirs(IMAGE_DIR)

# -----------------------------
# Download images
# -----------------------------
pbar = tqdm(total=len(df))
downloaded = 0

for _, row in df.iterrows():
    pbar.update(1)

    # Check if image exists
    if row.get("hasImage") is True and row.get("image_url") not in ["", "nan"]:
        image_id = row["id"]
        image_path = os.path.join(IMAGE_DIR, image_id + ".jpg")

        # Skip if already downloaded
        if os.path.exists(image_path):
            continue

        image_url = row["image_url"]

        try:
            urllib.request.urlretrieve(image_url, image_path)
            downloaded += 1
            time.sleep(0.5)  # IMPORTANT: slow down to avoid 429

        except HTTPError as e:
            if e.code == 429:
                print("\nRate limit hit (429). Sleeping for 30 seconds...")
                time.sleep(30)
            else:
                pass

        except URLError:
            pass

        except Exception:
            pass

pbar.close()
print(f"\nDone. Images downloaded: {downloaded}")
