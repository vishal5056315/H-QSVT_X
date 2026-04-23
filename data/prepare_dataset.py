import argparse, shutil, random, json, sys
from pathlib import Path

CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]
EXTS        = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def collect_images(raw_root, cls):
    candidates = []
    search_name = cls.lower().replace("_","")
    for folder in raw_root.rglob("*"):
        if folder.is_dir():
            fname = folder.name.lower().replace("_","").replace(" ","")
            if search_name in fname or fname in search_name:
                for f in folder.iterdir():
                    if f.suffix.lower() in EXTS:
                        candidates.append(f)
    return candidates

def split_and_copy(images, out_root, cls,
                   n_train=700, n_val=150, n_test=150, seed=42):
    random.seed(seed)
    pool = images[:n_train + n_val + n_test]
    random.shuffle(pool)
    splits = {
        "train": pool[:n_train],
        "val"  : pool[n_train:n_train+n_val],
        "test" : pool[n_train+n_val:n_train+n_val+n_test],
    }
    counts = {}
    for split, files in splits.items():
        dest = out_root / split / cls
        dest.mkdir(parents=True, exist_ok=True)
        for src_f in files:
            shutil.copy2(src_f, dest / src_f.name)
        counts[split] = len(files)
    return counts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root",  required=True)
    parser.add_argument("--out_root",  required=True)
    parser.add_argument("--n_train",   type=int, default=700)
    parser.add_argument("--n_val",     type=int, default=150)
    parser.add_argument("--n_test",    type=int, default=150)
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        print(f"\n❌ Dataset not found at: {raw_root}")
        print("   Please download LC25000 first:")
        print("   kaggle datasets download -d andrewmvd/lung-and-colon-cancer-histopathological-images")
        sys.exit(1)

    print("=" * 58)
    print("  H-QSVT-X — Dataset Preparation  (Section 3.1)")
    print("=" * 58)
    print(f"  Source : {raw_root}")
    print(f"  Output : {out_root}")
    print(f"  Split  : {args.n_train} train / {args.n_val} val / {args.n_test} test")
    print()

    manifest = {}
    total    = 0
    for cls in CLASS_NAMES:
        images = collect_images(raw_root, cls)
        needed = args.n_train + args.n_val + args.n_test
        if len(images) == 0:
            print(f"  ❌ {cls}: 0 images found! Check folder names in {raw_root}")
            continue
        if len(images) < needed:
            print(f"  ⚠️  {cls}: only {len(images)} found (need {needed}), using all")
        counts   = split_and_copy(images, out_root, cls,
                                  args.n_train, args.n_val, args.n_test, args.seed)
        manifest[cls] = counts
        row_total     = sum(counts.values())
        total        += row_total
        print(f"  ✅ {cls:<15} "
              f"train:{counts['train']:>4}  "
              f"val:{counts['val']:>4}  "
              f"test:{counts['test']:>4}  "
              f"total:{row_total}")

    # Save manifest
    mdir = out_root / "manifests"
    mdir.mkdir(exist_ok=True)
    with open(mdir / "split_manifest.json", "w") as jf:
        json.dump(manifest, jf, indent=2)

    print()
    print(f"  Total images : {total:,}")
    print(f"  Manifest     : {mdir}/split_manifest.json")
    print()
    for split in ["train","val","test"]:
        n = sum(manifest[c][split] for c in manifest)
        print(f"  data/processed/{split}/ — {n} images across {len(manifest)} classes")
    print()
    print("=" * 58)
    print("  ✅  Dataset ready — proceed to Step 2: train_qgan.py")
    print("=" * 58)

if __name__ == "__main__":
    main()