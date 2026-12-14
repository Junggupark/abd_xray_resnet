#!/usr/bin/env python
"""evaluate_from_manifest.py — re-run a checkpoint on one split of a manifest and write
predictions.csv (filename, true_label, pred_label, prob_<class>...), a classification report
and a confusion matrix. Feed predictions.csv to scripts/compute_paper_stats.py for Wilson CIs
and bootstrap AUROC CIs.

  python scripts/evaluate_from_manifest.py --ckpt weights/resnet50_erect_v4.pth --manifest manifests/stage2_erect.csv --split val
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from abdxr.model import build_model, build_transforms
from train_from_manifest import load_manifest


def load_checkpoint(ckpt_path, device):
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def main():
    ap = argparse.ArgumentParser(description="re-infer a checkpoint on a manifest split")
    ap.add_argument("--ckpt", required=True, help="checkpoint (.pth)")
    ap.add_argument("--manifest", required=True, help="manifest CSV (path,label,split)")
    ap.add_argument("--split", default="val", help="split to evaluate (default val)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0, help="dataloader workers")
    ap.add_argument("--out_dir", default=None, help="output dir (default: checkpoint dir)")
    ap.add_argument("--expect_acc", type=float, default=None, help="expected accuracy for a consistency check")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[i] device = {device}")

    ckpt = load_checkpoint(ckpt_path, device)
    saved_args = ckpt.get("args", {}) or {}
    class_names = ckpt.get("class_names", None)
    arch = saved_args.get("arch", "resnet50")
    image_size = saved_args.get("image_size", 512)
    print(f"[i] arch={arch} image_size={image_size} epoch={ckpt.get('epoch','?')}")
    print(f"[i] class_names(ckpt) = {class_names}")
    if class_names is None:
        raise SystemExit("checkpoint has no class_names")
    class_names = list(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    with open(out_dir / "config_recovered.json", "w", encoding="utf-8") as f:
        json.dump(saved_args, f, indent=2, ensure_ascii=False)

    df = load_manifest(args.manifest)          # columns: abspath, label, split
    sub = df[df["split"].astype(str).str.lower() == args.split.lower()].copy()
  
    sub = sub[sub["label"].isin(class_names)]
    exists = sub["abspath"].map(lambda p: isinstance(p, str) and os.path.exists(p))
    n_missing = int((~exists).sum())
    sub = sub[exists].reset_index(drop=True)
    print(f"[i] manifest={Path(args.manifest).name} split='{args.split}' "
          f"n={len(sub)} missing_file={n_missing}")
    if len(sub) == 0:
        raise SystemExit("no rows to evaluate: check manifest/split")

    model = build_model(len(class_names), arch, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    val_tf = build_transforms(image_size, augment=False)

    paths, labels, probs = [], [], []
    with torch.no_grad():
        batch_imgs, batch_idx = [], []
        rows = list(sub.itertuples(index=False))
        for k, r in enumerate(rows):
            img = Image.open(r.abspath).convert("RGB")
            batch_imgs.append(val_tf(img))
            batch_idx.append(k)
            if len(batch_imgs) == args.batch_size or k == len(rows) - 1:
                x = torch.stack(batch_imgs).to(device)
                p = F.softmax(model(x), dim=1).cpu().numpy()
                probs.append(p)
                batch_imgs = []
        probs = np.concatenate(probs, axis=0)
    for r in rows:
        paths.append(os.path.basename(r.abspath))
        labels.append(cls_to_idx[r.label])
    labels = np.array(labels)
    preds = probs.argmax(axis=1)
    acc = float((preds == labels).mean())
    print(f"[i] accuracy = {acc*100:.2f}%")
    if args.expect_acc is not None:
        diff = abs(acc - args.expect_acc)
        flag = "OK" if diff < 0.003 else "MISMATCH"
        print(f"[check] expected {args.expect_acc*100:.2f}% vs observed {acc*100:.2f}% -> {flag}")

    import csv
    prob_cols = [f"prob_{c}" for c in class_names]
    csv_path = out_dir / "predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["filename", "true_label", "pred_label"] + prob_cols)
        for pth, t, p, pr in zip(paths, labels, preds, probs):
            w.writerow([pth, class_names[t], class_names[p]] + [f"{x:.6f}" for x in pr])
    print(f"[saved] {csv_path}")

    report = classification_report(labels, preds, target_names=class_names, digits=4)
    with open(out_dir / "classification_report_recovered.txt", "w", encoding="utf-8") as f:
        f.write(f"[RECOVERED from {ckpt_path.name} via manifest {Path(args.manifest).name}]\n")
        f.write(f"Best Epoch: {ckpt.get('epoch','?')}\n{args.split} Acc: {acc:.4f}\n\n{report}")
    print(report)
    cm = confusion_matrix(labels, preds)
    print("[confusion matrix] rows=true, cols=pred, order=", class_names)
    print(cm)

    fig, ax = plt.subplots(figsize=(len(class_names) + 2, len(class_names) + 1))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix ({args.split}, manifest)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_recovered.png", dpi=150)
    plt.close()

    print("\nnext: Wilson CI + AUROC:")
    print(f"  python compute_paper_stats.py --csv \"{csv_path}\" \\")
    print(f"      --classes {','.join(class_names)} \\")
    print(f"      --probs {','.join(prob_cols)} --out singletask_{out_dir.name}")


if __name__ == "__main__":
    main()
