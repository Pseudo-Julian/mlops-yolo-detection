import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}


def collect_pairs(src_root: Path, split: str) -> list[tuple[Path, Path]]:
    img_dir = src_root / "images" / split
    lbl_dir = src_root / "labels" / split
    if not img_dir.exists() or not lbl_dir.exists():
        return []
    pairs = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))
    return pairs


def copy_pairs(pairs: list[tuple[Path, Path]], dst_root: Path, split: str) -> None:
    dst_img_dir = dst_root / "images" / split
    dst_lbl_dir = dst_root / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    for img_path, lbl_path in pairs:
        shutil.copy2(img_path, dst_img_dir / img_path.name)
        shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)


def write_data_yaml(dst_root: Path) -> None:
    lines = [
        f"path: {dst_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for idx, name in CLASS_NAMES.items():
        lines.append(f"  {idx}: {name}")
    (dst_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a small Construction-PPE YOLO subset.")
    parser.add_argument("--source", type=Path, default=Path("datasets/construction-ppe"))
    parser.add_argument("--dest", type=Path, default=Path("datasets/construction-ppe-small"))
    parser.add_argument("--train", type=int, default=100)
    parser.add_argument("--val", type=int, default=30)
    parser.add_argument("--test", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.dest.exists():
        if args.overwrite:
            shutil.rmtree(args.dest)
        else:
            raise FileExistsError(f"{args.dest} вже існує. Використай --overwrite для перезапису.")

    rng = random.Random(args.seed)

    train_pairs = collect_pairs(args.source, "train")
    val_pairs = collect_pairs(args.source, "val")
    test_pairs = collect_pairs(args.source, "test")

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    selected_train = train_pairs[: args.train]
    if test_pairs:
        rng.shuffle(test_pairs)
        selected_val = val_pairs[: args.val]
        selected_test = test_pairs[: args.test]
    else:
        selected_val = val_pairs[: args.val]
        selected_test = val_pairs[args.val : args.val + args.test]

    copy_pairs(selected_train, args.dest, "train")
    copy_pairs(selected_val, args.dest, "val")
    copy_pairs(selected_test, args.dest, "test")
    write_data_yaml(args.dest)

    print(
        f"Subset created at {args.dest}: "
        f"train={len(selected_train)}, val={len(selected_val)}, test={len(selected_test)}"
    )


if __name__ == "__main__":
    main()
