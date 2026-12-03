import csv
import json
import sys

def read_labels(csv_path):
    keep = []
    dropped = []
    unresolved = []
    candidates = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row:
                continue
            if not row[0].strip().isdigit():
                continue
            idx = int(row[0])
            candidates.add(idx)
            label = ""
            if len(row) > 4:
                label = row[4].strip().lower()
            first = ""
            if label:
                first = label.split()[0]
            if first == "y":
                keep.append(idx)
            elif first == "check":
                unresolved.append(idx)
            elif first == "n":
                dropped.append(idx)
            else:
                print(f"item {idx} has no y/n label ({label!r}); treated as dropped")
                dropped.append(idx)
    return keep, dropped, unresolved, candidates


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    bench_path = sys.argv[1]
    csv_path = sys.argv[2]
    include_check = "--include-check" in sys.argv
    with open(bench_path, encoding="utf-8") as f:
        bench = json.load(f)
    keep, dropped, unresolved, candidates = read_labels(csv_path)
    if include_check:
        keep = keep + unresolved
    elif unresolved:
        print(f"{len(unresolved)} unresolved 'check' items excluded: {sorted(unresolved)}")
    animals = [bench[i] for i in sorted(keep)]
    others = [b for i, b in enumerate(bench) if i not in candidates]
    with open("NegRefCOCOg_animals.json", "w", encoding="utf-8") as f:
        json.dump(animals, f, indent=1)
    with open("NegRefCOCOg_nonanimals.json", "w", encoding="utf-8") as f:
        json.dump(others, f, indent=1)
    print(f"Animal items kept: {len(animals)}")
    print(f"Dropped as not-an-animal-referent: {len(dropped)}")
    print(f"Non-animal sanity-check items: {len(others)}")

main()