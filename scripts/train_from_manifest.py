#!/usr/bin/env python
"""train_from_manifest.py — train one ResNet-50 classifier from a patient-level split manifest.

Manifest CSV columns: path (absolute path to a preprocessed 512x512 PNG, see abdxr/preprocess.py),
label (class string), split (train|val). Class order = sorted label strings:
  pose  : ['erect', 'supine']
  erect : ['free_air', 'normal', 'obstruction']
  supine: ['normal', 'obstruction']
Recipe used for the released weights (configs/*.json): ImageNet-pretrained ResNet-50, 512 px,
AdamW lr 1e-4 wd 1e-4, cosine schedule, class-balanced cross-entropy, AMP, batch 16,
60 epochs (pose: 40) with early stopping (patience 15 / pose 10), checkpoint = best val macro-F1.

  python scripts/train_from_manifest.py --manifest manifests/stage2_erect.csv --out_dir runs --tag erect
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from abdxr.model import build_transforms, build_model
from sklearn.metrics import confusion_matrix as _cm

def save_confusion_matrix(preds, labels, class_names, out_dir, tag="val"):
    cm = _cm(labels, preds)
    fig, ax = plt.subplots(figsize=(len(class_names) + 2, len(class_names) + 1))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion Matrix ({tag})")
    plt.tight_layout(); plt.savefig(out_dir / f"confusion_matrix_{tag}.png", dpi=150); plt.close()

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)


class ManifestDataset(Dataset):
    """매니페스트 CSV(중복 path 헤더 → path,path.1)에서 split 행만 로드."""
    def __init__(self, df_split, class_names, transform):
        self.transform = transform
        self.class_names = class_names
        self.cls_to_idx = {c: i for i, c in enumerate(class_names)}
        self.samples = []  # (abspath, idx)
        for _, r in df_split.iterrows():
            self.samples.append((r["abspath"], self.cls_to_idx[r["label"]]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y


def load_manifest(csv_path):
    df = pd.read_csv(csv_path)
    abs_col = "abspath" if "abspath" in df.columns else ("path.1" if "path.1" in df.columns else "path")
    df = df.rename(columns={abs_col: "abspath"})
    df["label"] = df["label"].astype(str)
    return df[["abspath", "label", "split"]]


@torch.no_grad()
def evaluate(model, loader, criterion, device, class_names):
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    for imgs, y in loader:
        imgs, y = imgs.to(device), y.to(device)
        logits = model(imgs)
        total_loss += criterion(logits, y).item() * imgs.size(0)
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())
    preds, labels = np.array(preds), np.array(labels)
    acc = (preds == labels).mean()
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    fa_recall = None
    if "free_air" in class_names:
        rec = recall_score(labels, preds, average=None, zero_division=0)
        fa_recall = float(rec[class_names.index("free_air")])
    return total_loss / len(labels), acc, macro_f1, preds, labels, fa_recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--tag", default=None, help="pose|erect|supine (inferred from the label set if omitted)")
    args = ap.parse_args()

    df = load_manifest(args.manifest)
    class_names = sorted(df["label"].unique())                       if args.tag:
        tag = args.tag
    elif set(class_names) == {"erect", "supine"}:
        tag = "pose"
    elif "free_air" in class_names:
        tag = "erect"
    else:
        tag = "supine"
    logger.info(f"manifest: {args.manifest}")
    logger.info(f"classes: {class_names} | tag={tag}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / f"{args.arch}_{tag}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "class_names": class_names, "tag": tag,
                   "selection": "macro_f1"}, f, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]
    logger.info(f"train {len(train_df)} / val {len(val_df)}")

    train_tf = build_transforms(args.image_size, augment=True)
    val_tf = build_transforms(args.image_size, augment=False)
    train_ds = ManifestDataset(train_df, class_names, train_tf)
    val_ds = ManifestDataset(val_df, class_names, val_tf)

        y_train = [s[1] for s in train_ds.samples]
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_train)
    w_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    logger.info(f"class weights: {dict(zip(class_names, weights.round(3)))}")
    criterion = nn.CrossEntropyLoss(weight=w_tensor)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = build_model(len(class_names), args.arch).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "val_macro_f1": [], "free_air_recall": []}
    best_f1, best_acc, no_improve = -1.0, -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for imgs, y in train_loader:
            imgs, y = imgs.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                logits = model(imgs)
                loss = criterion(logits, y)
            if scaler:
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else:
                loss.backward(); optimizer.step()
            tl += loss.item() * imgs.size(0)
            tc += (logits.argmax(1) == y).sum().item(); tn += imgs.size(0)
        scheduler.step()
        tr_loss, tr_acc = tl / tn, tc / tn

        v_loss, v_acc, v_f1, v_preds, v_labels, fa = evaluate(
            model, val_loader, criterion, device, class_names)
        history["train_loss"].append(tr_loss); history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_acc); history["val_acc"].append(v_acc)
        history["val_macro_f1"].append(v_f1); history["free_air_recall"].append(fa)

        fa_s = f"{fa:.4f}" if fa is not None else "N/A"
        logger.info(f"[Ep {epoch:3d}/{args.epochs}] tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                    f"val_acc={v_acc:.4f} macroF1={v_f1:.4f} fa_recall={fa_s}")

        # ★ best 선택: macro-F1 기준
        if v_f1 > best_f1 + 1e-4:
            best_f1, best_acc, no_improve = v_f1, v_acc, 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_acc": v_acc, "val_macro_f1": v_f1, "free_air_recall": fa,
                        "class_names": class_names,
                        "args": {**vars(args), "data_dir": args.manifest, "tag": tag}},
                       out_dir / "best_model.pth")
            logger.info(f"  saved best (macroF1={v_f1:.4f}, val_acc={v_acc:.4f})")
            save_confusion_matrix(v_preds, v_labels, class_names, out_dir, tag="best")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                logger.info(f"early stopping ({args.patience} epochs without improvement)"); break

    # 최종: best 재로드 후 리포트
    ckpt = torch.load(out_dir / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    _, f_acc, f_f1, f_preds, f_labels, f_fa = evaluate(model, val_loader, criterion, device, class_names)
    report = classification_report(f_labels, f_preds, target_names=class_names, digits=4)
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Epoch: {ckpt['epoch']}\nVal Acc: {f_acc:.4f}\nMacro-F1: {f_f1:.4f}\n")
        f.write(f"Free_air Recall: {f_fa}\n\n{report}")
    logger.info(f"\n{report}")
    save_confusion_matrix(f_preds, f_labels, class_names, out_dir, tag="final")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"done: {out_dir} | best macroF1={best_f1:.4f} val_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
