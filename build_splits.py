import argparse
import json
import random
import re
from pathlib import Path

ANIMAL_CATEGORY_IDS  =   {16, 17, 18, 19, 20, 21, 22, 23, 24, 25}
ANIMAL_WORDS = [
    "bird", "seagull", "gull", "duck", "goose", "geese", "swan", "pigeon", "parrot",
    "owl", "eagle", "hawk", "chicken", "rooster", "hen", "penguin", "ostrich",
    "cat", "kitten", "kitty", "feline",
    "dog", "puppy", "puppies", "pup", "canine",
    "horse", "pony", "ponies", "foal", "stallion", "mare",
    "sheep", "lamb", "goat", "ram",
    "cow", "cattle", "bull", "calf", "calves", "ox", "oxen",
    "elephant", "bear", "zebra", "giraffe",
    "deer", "monkey", "lion", "tiger", "animal", "wildlife", "pet",
]
SAFE_PHRASES   =  [
    "teddy bears",
    "teddy bear",
    "teddybear",
    "hot dogs",
    "hot dog",
    "hotdogs",
    "hotdog",
    "corn dogs",
    "corn dog",
    "chili dog",
]
ANIMAL_RE = re.compile(r"\b(?:" + "|".join(ANIMAL_WORDS) + r")(?:s|es)?\b", re.IGNORECASE)   

def mentions_animal(text):
    cleaned = text.lower()
    for phrase in SAFE_PHRASES:
        cleaned = cleaned.replace(phrase, " ")
    return ANIMAL_RE.search(cleaned) is not None

def subset(coco, image_ids, drop_animal_text):
    wanted = set(image_ids)
    images   =   []
    for img in coco["images"]:
        if img["id"] in wanted:
            images.append(img)
    annotations  =  []
    for ann in coco["annotations"]:
        if ann["image_id"] not in wanted:
            continue
        if drop_animal_text:
            if mentions_animal(ann["caption"]):
                continue
            if mentions_animal(ann["updated_caption"]):
                continue
        annotations.append(ann)
    return {"info": coco["info"], "licenses": coco["licenses"], "images": images, "annotations": annotations}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--instances", default=None)
    parser.add_argument("--out_dir", default="splits")
    parser.add_argument("--num_images", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.captions, encoding="utf-8") as f:
        coco = json.load(f)
    with open(args.benchmark, encoding="utf-8") as f:
        benchmark = json.load(f)
    file_to_id = {}
    for img in coco["images"]:
        file_to_id[img["file_name"]] = img["id"]
    benchmark_files = set()
    for item in benchmark:
        benchmark_files.add(item["image"])
    benchmark_ids = set()
    for name in benchmark_files:
        if name in file_to_id:
            benchmark_ids.add(file_to_id[name])
        else:
            print(f"WARNING: benchmark image not found in captions file: {name}")
    animal_ids = set()
    from_categories = 0
    if args.instances:
        with open(args.instances, encoding="utf-8") as f:
            instances = json.load(f)
        for ann in instances["annotations"]:
            if ann["category_id"] in ANIMAL_CATEGORY_IDS:
                animal_ids.add(ann["image_id"])
        from_categories = len(animal_ids)
        del instances
    else:
        print("no --instances file. Using caption keywords only.")

    for ann in coco["annotations"]:
        if mentions_animal(ann["caption"]) or mentions_animal(ann["updated_caption"]):
            animal_ids.add(ann["image_id"])
    all_ids = [img["id"] for img in coco["images"]]
    pool_clean = []
    pool_animal = []
    for image_id in all_ids:
        if image_id in benchmark_ids:
            continue
        if image_id in animal_ids:
            pool_animal.append(image_id)
        else:
            pool_clean.append(image_id)
    animal_share = len(animal_ids) / len(all_ids)
    n = args.num_images
    k = round(n * animal_share)
    pool_clean.sort()
    pool_animal.sort()
    heldout_ids = random.sample(pool_clean, n)
    swap_in = random.sample(pool_animal, k)
    control_ids = heldout_ids[: n - k] + swap_in
    heldout = subset(coco, heldout_ids, drop_animal_text=True)
    control = subset(coco, control_ids, drop_animal_text=False)
    with open(out_dir / "train_heldout.json", "w", encoding="utf-8") as f:
        json.dump(heldout, f)
    with open(out_dir / "train_control.json", "w", encoding="utf-8") as f:
        json.dump(control, f)
    id_to_file = {}
    for img in coco["images"]:
        id_to_file[img["id"]] = img["file_name"]
    needed = set()
    for image_id in heldout_ids:
        needed.add(id_to_file[image_id])
    for image_id in control_ids:
        needed.add(id_to_file[image_id])
    for name in benchmark_files:
        needed.add(name)
    with open(out_dir / "images_needed.txt", "w", encoding="utf-8") as f:
        for name in sorted(needed):
            f.write(name + "\n")
    leaked = 0
    for ann in heldout["annotations"]:
        if mentions_animal(ann["caption"]) or mentions_animal(ann["updated_caption"]):
            leaked += 1
    control_animal_captions = 0
    for ann in control["annotations"]:
        if mentions_animal(ann["caption"]) or mentions_animal(ann["updated_caption"]):
            control_animal_captions += 1
    heldout_animal_images = len(set(heldout_ids) & animal_ids)
    lines = [
        f"All train2014 images: {len(all_ids)}",
        f"Animal images (categories: {from_categories}, categories+keywords: {len(animal_ids)}): {len(animal_ids) / len(all_ids):.1%}",
        f"Benchmark images excluded: {len(benchmark_ids)}",
        f"Held-out set: {len(heldout_ids)} images, {len(heldout['annotations'])} captions",
        f"  animal images in held-out: {heldout_animal_images}  (must be 0)",
        f"  captions mentioning animals in held-out: {leaked}  (must be 0)",
        f"Control set: {len(control_ids)} images, {len(control['annotations'])} captions",
        f"  animal images swapped in: {k}",
        f"  captions mentioning animals in control: {control_animal_captions}",
        f"Images to download: {len(needed)}",
    ]
    report = "\n".join(lines)
    print(report)
    with open(out_dir / "stats.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")


main()
