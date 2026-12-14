#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compute_paper_stats.py
======================
복부 X-ray AI 논문 Results 섹션용 진단 성능 통계 스크립트.

예측 CSV 한 개를 입력받아 다음을 계산/출력합니다.
  - 혼동행렬 (counts)
  - 클래스별 one-vs-rest 지표: Sensitivity, Specificity, PPV, NPV, F1, Accuracy
    (각 비율 지표에 Wilson score 95% CI)
  - 전체 지표: Overall Accuracy(+CI), Balanced Accuracy, Macro-F1, Weighted-F1,
    Cohen's kappa, Matthews CC
  - 클래스별 AUROC (one-vs-rest) + macro AUROC, 각각 stratified bootstrap 95% CI
    (확률 컬럼이 있을 때만)
  - 위 결과를 (1) 콘솔 표, (2) Markdown 표(논문 붙여넣기용), (3) CSV 로 저장

통계 선택 근거
  - Wilson score interval: 비율의 표준 신뢰구간. 정규근사(Wald)와 달리
    n이 작거나 비율이 0/1에 가까울 때도 붕괴하지 않음.
    freeair 같은 소규모 양성 클래스에 특히 적절 (KJR 통계 관행과 일치).
  - AUROC CI: 다중분류 one-vs-rest에서는 DeLong이 까다로워, 층화 부트스트랩
    백분위수 CI를 기본값으로 사용 (재현 가능하도록 seed 고정).

사용 예
  # 확률 컬럼 포함 (AUC까지 계산)
  python compute_paper_stats.py \
      --csv predictions_erect.csv \
      --true true_label --pred pred_label \
      --classes normal,obstruction,freeair \
      --probs prob_normal,prob_obstruction,prob_freeair \
      --out results_erect --n-boot 2000

  # 확률 컬럼 없음 (AUC 생략)
  python compute_paper_stats.py \
      --csv predictions_supine.csv \
      --true true_label --pred pred_label \
      --classes normal,obstruction \
      --out results_supine
"""

import argparse
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    confusion_matrix,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_auc_score,
)


# ----------------------------------------------------------------------
# 비율 신뢰구간
# ----------------------------------------------------------------------
def wilson_ci(k, n, conf=0.95):
    """k/n 비율에 대한 Wilson score 신뢰구간. (point, low, high) 반환."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def fmt_pct(triplet, digits=1):
    """(p, low, high) -> '86.7 (69.3-96.2)' 형태 문자열."""
    p, lo, hi = triplet
    if np.isnan(p):
        return "NA"
    f = f"{{:.{digits}f}}"
    return f"{f.format(p*100)} ({f.format(lo*100)}\u2013{f.format(hi*100)})"


# ----------------------------------------------------------------------
# one-vs-rest 분할표 -> 지표
# ----------------------------------------------------------------------
def ovr_counts(y_true, y_pred, positive):
    """클래스 'positive' 기준 one-vs-rest 의 TP/FP/TN/FN."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    is_pos_true = yt == positive
    is_pos_pred = yp == positive
    tp = int(np.sum(is_pos_true & is_pos_pred))
    fp = int(np.sum(~is_pos_true & is_pos_pred))
    fn = int(np.sum(is_pos_true & ~is_pos_pred))
    tn = int(np.sum(~is_pos_true & ~is_pos_pred))
    return tp, fp, tn, fn


def per_class_metrics(y_true, y_pred, classes, conf=0.95):
    rows = []
    for c in classes:
        tp, fp, tn, fn = ovr_counts(y_true, y_pred, c)
        sens = wilson_ci(tp, tp + fn, conf)          # TP/(TP+FN)
        spec = wilson_ci(tn, tn + fp, conf)          # TN/(TN+FP)
        ppv = wilson_ci(tp, tp + fp, conf)           # TP/(TP+FP)
        npv = wilson_ci(tn, tn + fn, conf)           # TN/(TN+FN)
        # F1 (점추정만; 비율이 아니라 조화평균이라 Wilson 부적합)
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else float("nan")
        rows.append({
            "class": c,
            "n_pos": tp + fn,
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "Sensitivity": fmt_pct(sens),
            "Specificity": fmt_pct(spec),
            "PPV": fmt_pct(ppv),
            "NPV": fmt_pct(npv),
            "F1": f"{f1*100:.1f}" if not np.isnan(f1) else "NA",
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# AUROC + bootstrap CI
# ----------------------------------------------------------------------
def auc_bootstrap(y_true, classes, proba, n_boot=2000, conf=0.95, seed=42):
    """클래스별 one-vs-rest AUROC 와 macro AUROC, 층화 부트스트랩 CI."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    N = len(yt)
    idx_by_class = {c: np.where(yt == c)[0] for c in classes}

    def auc_for(c, sample_idx):
        bin_true = (yt[sample_idx] == c).astype(int)
        if bin_true.sum() == 0 or bin_true.sum() == len(bin_true):
            return np.nan
        return roc_auc_score(bin_true, proba[c].values[sample_idx])

    point = {c: auc_for(c, np.arange(N)) for c in classes}
    point["macro"] = float(np.nanmean([point[c] for c in classes]))

    boot = {c: [] for c in classes}
    boot["macro"] = []
    for _ in range(n_boot):
        # 층화 리샘플: 각 클래스 내에서 복원추출 -> 희귀 클래스 소실 방지
        s = np.concatenate([
            rng.choice(idx_by_class[c], size=len(idx_by_class[c]), replace=True)
            for c in classes if len(idx_by_class[c]) > 0
        ])
        per = [auc_for(c, s) for c in classes]
        for c, v in zip(classes, per):
            boot[c].append(v)
        boot["macro"].append(np.nanmean(per))

    alpha = (1 - conf) / 2
    rows = []
    for key in list(classes) + ["macro"]:
        arr = np.array(boot[key], dtype=float)
        arr = arr[~np.isnan(arr)]
        lo, hi = (np.percentile(arr, [alpha*100, (1-alpha)*100])
                  if len(arr) else (np.nan, np.nan))
        rows.append({
            "class": key,
            "AUROC": f"{point[key]:.3f} ({lo:.3f}\u2013{hi:.3f})"
            if not np.isnan(point[key]) else "NA",
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 전체 요약 지표
# ----------------------------------------------------------------------
def overall_metrics(y_true, y_pred, conf=0.95):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    correct = int(np.sum(yt == yp))
    acc = wilson_ci(correct, n, conf)
    return {
        "N": n,
        "Overall accuracy": fmt_pct(acc),
        "Balanced accuracy": f"{balanced_accuracy_score(yt, yp)*100:.1f}",
        "Macro-F1": f"{f1_score(yt, yp, average='macro')*100:.1f}",
        "Weighted-F1": f"{f1_score(yt, yp, average='weighted')*100:.1f}",
        "Cohen kappa": f"{cohen_kappa_score(yt, yp):.3f}",
        "Matthews CC": f"{matthews_corrcoef(yt, yp):.3f}",
    }


# ----------------------------------------------------------------------
# 출력 헬퍼
# ----------------------------------------------------------------------
def df_to_md(df):
    cols = list(df.columns)
    out = "| " + " | ".join(cols) + " |\n"
    out += "| " + " | ".join("---" for _ in cols) + " |\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(str(r[c]) for c in cols) + " |\n"
    return out


def main():
    ap = argparse.ArgumentParser(description="복부 X-ray AI 진단 성능 통계")
    ap.add_argument("--csv", required=True, help="예측 결과 CSV 경로")
    ap.add_argument("--true", default="true_label", help="정답 라벨 컬럼명")
    ap.add_argument("--pred", default="pred_label", help="예측 라벨 컬럼명")
    ap.add_argument("--classes", required=True,
                    help="클래스 순서 (콤마구분). 예: normal,obstruction,freeair")
    ap.add_argument("--probs", default="",
                    help="확률 컬럼 (콤마구분, classes 와 동일 순서). 없으면 AUC 생략")
    ap.add_argument("--out", default="paper_stats",
                    help="출력 파일 prefix (.md / .csv 생성)")
    ap.add_argument("--n-boot", type=int, default=2000, help="부트스트랩 반복수")
    ap.add_argument("--conf", type=float, default=0.95, help="신뢰수준")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",")]
    df = pd.read_csv(args.csv)
    for col in (args.true, args.pred):
        if col not in df.columns:
            sys.exit(f"[오류] 컬럼 '{col}' 없음. 가용 컬럼: {list(df.columns)}")

    y_true = df[args.true].astype(str).values
    y_pred = df[args.pred].astype(str).values
    classes = [str(c) for c in classes]

    # 라벨 정합성 점검
    unknown = set(y_true) - set(classes)
    if unknown:
        print(f"[경고] --classes 에 없는 정답 라벨이 있습니다: {unknown}")

    # 1) 혼동행렬
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm,
                         index=[f"true:{c}" for c in classes],
                         columns=[f"pred:{c}" for c in classes])

    # 2) 클래스별 지표
    pc = per_class_metrics(y_true, y_pred, classes, args.conf)

    # 3) 전체 지표
    ov = overall_metrics(y_true, y_pred, args.conf)

    # 4) AUROC (확률 있을 때)
    auc_df = None
    if args.probs.strip():
        prob_cols = [c.strip() for c in args.probs.split(",")]
        if len(prob_cols) != len(classes):
            sys.exit("[오류] --probs 개수가 --classes 개수와 다릅니다.")
        missing = [c for c in prob_cols if c not in df.columns]
        if missing:
            sys.exit(f"[오류] 확률 컬럼 없음: {missing}")
        proba = {cls: df[pcol] for cls, pcol in zip(classes, prob_cols)}
        auc_df = auc_bootstrap(y_true, classes, proba,
                               n_boot=args.n_boot, conf=args.conf)

    # ---- 콘솔 출력 ----
    print("\n" + "=" * 60)
    print(f"입력: {args.csv}   (N={ov['N']})")
    print("=" * 60)
    print("\n[혼동행렬]")
    print(cm_df.to_string())
    print("\n[클래스별 지표]  값 = point (95% CI), 단위 %")
    print(pc.to_string(index=False))
    if auc_df is not None:
        print("\n[AUROC one-vs-rest]  point (95% CI)")
        print(auc_df.to_string(index=False))
    print("\n[전체 지표]")
    for k, v in ov.items():
        print(f"  {k:20s}: {v}")

    # ---- 파일 출력 ----
    md = [f"# 진단 성능 결과 — {args.csv}", f"\nN = {ov['N']}",
          "\n## 혼동행렬\n", df_to_md(cm_df.reset_index().rename(columns={"index": ""})),
          "\n## 클래스별 지표 (point, 95% CI, %)\n", df_to_md(pc)]
    if auc_df is not None:
        md += ["\n## AUROC (one-vs-rest)\n", df_to_md(auc_df)]
    md += ["\n## 전체 지표\n",
           df_to_md(pd.DataFrame([ov]).T.reset_index()
                    .rename(columns={"index": "metric", 0: "value"}))]
    with open(f"{args.out}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    pc.to_csv(f"{args.out}_per_class.csv", index=False, encoding="utf-8-sig")
    cm_df.to_csv(f"{args.out}_confusion.csv", encoding="utf-8-sig")
    if auc_df is not None:
        auc_df.to_csv(f"{args.out}_auc.csv", index=False, encoding="utf-8-sig")

    print(f"\n저장 완료: {args.out}.md / {args.out}_per_class.csv / "
          f"{args.out}_confusion.csv" + (f" / {args.out}_auc.csv" if auc_df is not None else ""))


if __name__ == "__main__":
    main()
