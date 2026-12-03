import csv
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow",
           "elephant", "bear", "zebra", "giraffe"]

PATTERNS = {w: re.compile(r"\b" + w + r"(e?s)?\b", re.I) for w in ANIMALS}
NOT_ANIMAL = re.compile(r"teddy[\s-]*bears?|hot[\s-]*dogs?|corn[\s-]*dogs?", re.I)
BASE_URL = "http://images.cocodataset.org/train2014/"

# check animals
def matched_animals(phrase):
    cleaned = NOT_ANIMAL.sub("", phrase)
    res = []
    for w, p in PATTERNS.items():
        if p.search(cleaned):
            res.append(w)
    return res

def write_candidates(items, path):
    rows = []
    for idx, it in enumerate(items):
        found = matched_animals(it["phrase"])
        if len(found) > 0:
            rows.append([idx, it["image"], it["phrase"], "+".join(found), ""])
    # write to csv file
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["index", "image", "phrase", "matched", "KEEP? (y/n)"])
    w.writerows(rows)
    f.close()
    print("Wrote csv to", path)

def download_images(items, out_dir):
    out_dir.mkdir(exist_ok=True)
    names = sorted({it["image"] for it in items})
    i = 0
    for name in names:
        i += 1
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        try:
            urllib.request.urlretrieve(BASE_URL + name, dest)
        except:
            print("failed to get", name)
        if i % 25 == 0:
            print("downloaded some images...", i)
            time.sleep(0.2) 
    missing = []
    for n in names:
        if not (out_dir / n).exists():
            missing.append(n)
    print("Finished downloading. Missing count:", len(missing))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("python prepare_benchmark.py file.json [--no-download]")
        sys.exit(1)
    f_in = open(sys.argv[1], encoding="utf-8")
    items = json.load(f_in)
    f_in.close()
    print("loaded items:", len(items))
    write_candidates(items, "animal_candidates.csv")
    if "--no-download" not in sys.argv:
        download_images(items, Path("coco_train2014"))