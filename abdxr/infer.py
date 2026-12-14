"""Pose-aware inference: position classifier -> erect or supine diagnostic model.

Usage:
  python -m abdxr.infer --weights weights/ --input path/to/images_or_dicoms --out predictions.csv
  python -m abdxr.infer --weights weights/ --input img.dcm --pose erect   # skip the position classifier

Input may be a file or a directory (searched recursively) of DICOM files or 16-bit PNG exports.
Output CSV columns: file, pose_pred, p_erect, p_supine, model, pred_label, p_<class>...
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

from .model import build_transforms, load_checkpoint
from .preprocess import load_image

WEIGHT_FILES = {"pose": "resnet50_pose_v4.pth", "erect": "resnet50_erect_v4.pth", "supine": "resnet50_supine_v4.pth"}


def iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".dcm", ".dicom", ".png", ".tif", ".tiff", ""):
            yield p


@torch.no_grad()
def predict(model, x):
    return torch.softmax(model(x).float(), dim=1)[0].cpu().tolist()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="directory with the three released .pth files")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--pose", choices=["auto", "erect", "supine"], default="auto")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    wd = Path(args.weights)
    models = {k: load_checkpoint(wd / v, args.device) for k, v in WEIGHT_FILES.items() if args.pose == "auto" or k != "pose"}
    tf = build_transforms(512, augment=False)
    all_classes = ["free_air", "normal", "obstruction"]

    rows = []
    for f in iter_files(Path(args.input)):
        try:
            x = tf(load_image(f)).unsqueeze(0).to(args.device)
        except Exception as e:  # unreadable file: record and continue
            print(f"skip {f}: {e}", file=sys.stderr)
            continue
        row = {"file": str(f)}
        if args.pose == "auto":
            pm, pc = models["pose"]
            pp = predict(pm, x)
            row["p_erect"], row["p_supine"] = pp[pc.index("erect")], pp[pc.index("supine")]
            pose = pc[max(range(len(pp)), key=pp.__getitem__)]
        else:
            row["p_erect"] = row["p_supine"] = ""
            pose = args.pose
        row["pose_pred"] = pose
        m, cls = models[pose]
        p = predict(m, x)
        row["model"] = pose
        row["pred_label"] = cls[max(range(len(p)), key=p.__getitem__)]
        for c in all_classes:
            row[f"p_{c}"] = p[cls.index(c)] if c in cls else ""
        rows.append(row)
        print(f"{f.name}\t{pose}\t{row['pred_label']}")

    cols = ["file", "pose_pred", "p_erect", "p_supine", "model", "pred_label"] + [f"p_{c}" for c in all_classes]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
