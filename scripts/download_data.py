"""Download Flickr8k (images + captions + official splits) into data/raw/.

Source mirror: https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k (original: Hodosh et al. 2013,
University of Illinois). ~1.1 GB. Images are Flickr photos released for non-commercial research use only.
Usage: python scripts/download_data.py [--data-dir data]
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
FILES = ["Flickr8k_text.zip", "Flickr8k_Dataset.zip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    raw = Path(ap.parse_args().data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for fn in FILES:
        dst = raw / fn
        if not dst.exists():
            print(f"Downloading {fn} ...", flush=True)
            urllib.request.urlretrieve(BASE + fn, dst)
        with zipfile.ZipFile(dst) as z:
            members = [m for m in z.namelist() if not m.startswith("__MACOSX")]
            if not all((raw / m).exists() for m in members[:5] + members[-5:]):
                print(f"Extracting {fn} ...", flush=True)
                z.extractall(raw, members)
    n = len(list(raw.glob("Flicker8k_Dataset/*.jpg")))
    print(f"OK: {n} images in {raw / 'Flicker8k_Dataset'}")


if __name__ == "__main__":
    main()
