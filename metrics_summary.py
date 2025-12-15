from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_float(x: float) -> float:
    if x is None:
        return float("nan")
    try:
        return float(x)
    except Exception:
        return float("nan")


def summarize_predictions(
    data_path: Path,
    predictions_path: Path,
    id_col: str = "customerID",
    label_col: str = "churn_label",
    proba_col: str = "churn_probability",
    pred_col: str = "churn_prediction",
) -> dict:
    df = pd.read_csv(data_path)
    pred = pd.read_csv(predictions_path)

    missing_cols = [c for c in [id_col, proba_col, pred_col] if c not in pred.columns]
    if missing_cols:
        raise ValueError(
            f"{predictions_path.name} missing required columns: {missing_cols}. Found: {list(pred.columns)}"
        )

    joined = df[[id_col, label_col]].merge(pred[[id_col, proba_col, pred_col]], on=id_col, how="inner")
    if joined.empty:
        raise ValueError(f"No rows joined for {predictions_path.name}. Check {id_col} values.")

    y_true = joined[label_col].astype(int)
    y_pred = joined[pred_col].astype(int)
    y_proba = joined[proba_col].astype(float)

    # Ensure probabilities are in [0, 1] where possible
    y_proba = y_proba.clip(lower=0.0, upper=1.0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Some metrics require both classes present
    has_both_classes = y_true.nunique() == 2

    return {
        "model_file": predictions_path.name,
        "n": int(len(joined)),
        "positive_rate": _safe_float(y_true.mean()),
        "accuracy": _safe_float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": _safe_float(balanced_accuracy_score(y_true, y_pred)),
        "precision_pos": _safe_float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_pos": _safe_float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_pos": _safe_float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": _safe_float(roc_auc_score(y_true, y_proba)) if has_both_classes else float("nan"),
        "pr_auc": _safe_float(average_precision_score(y_true, y_proba)) if has_both_classes else float("nan"),
        "logloss": _safe_float(log_loss(y_true, y_proba, labels=[0, 1])) if has_both_classes else float("nan"),
        "brier": _safe_float(brier_score_loss(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _fmt(x: float, digits: int = 4) -> str:
    if x is None:
        return "-"
    try:
        if isinstance(x, (int,)):
            return str(x)
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return "-"
        return f"{float(x):.{digits}f}"
    except Exception:
        return "-"


def write_markdown_report(out_path: Path, metrics_df: pd.DataFrame) -> None:
    best_auc = metrics_df.sort_values(["roc_auc", "pr_auc"], ascending=False, na_position="last").head(1)
    best_f1 = metrics_df.sort_values(["f1_pos", "roc_auc"], ascending=False, na_position="last").head(1)

    lines: list[str] = []
    lines.append("# Ringkasan Metrik Model Churn\n")
    lines.append("Sumber label: `csv/churn_cleaned.csv` kolom `churn_label` (1 = churn, 0 = tidak).\n")
    lines.append("Sumber prediksi: file `csv/churn_predictions*.csv` (kolom `churn_probability`, `churn_prediction`).\n")

    if not best_auc.empty:
        lines.append("## Terbaik (berdasarkan ROC-AUC)\n")
        r = best_auc.iloc[0].to_dict()
        lines.append(
            f"- Model: **{r['model_file']}** | ROC-AUC: **{_fmt(r['roc_auc'])}** | PR-AUC: {_fmt(r['pr_auc'])} | F1(churn): {_fmt(r['f1_pos'])}\n"
        )

    if not best_f1.empty:
        lines.append("## Terbaik (berdasarkan F1 kelas churn)\n")
        r = best_f1.iloc[0].to_dict()
        lines.append(
            f"- Model: **{r['model_file']}** | F1(churn): **{_fmt(r['f1_pos'])}** | Precision: {_fmt(r['precision_pos'])} | Recall: {_fmt(r['recall_pos'])}\n"
        )

    lines.append("## Tabel Metrik (semua model)\n")

    cols = [
        "model_file",
        "n",
        "positive_rate",
        "accuracy",
        "balanced_accuracy",
        "precision_pos",
        "recall_pos",
        "f1_pos",
        "roc_auc",
        "pr_auc",
        "logloss",
        "brier",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    table = metrics_df[cols].copy()
    for c in [
        "positive_rate",
        "accuracy",
        "balanced_accuracy",
        "precision_pos",
        "recall_pos",
        "f1_pos",
        "roc_auc",
        "pr_auc",
        "logloss",
        "brier",
    ]:
        table[c] = table[c].map(lambda v: _fmt(v))

    lines.append(table.to_markdown(index=False))
    lines.append("\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    base = Path(__file__).resolve().parent
    data_path = base / "csv" / "churn_cleaned.csv"
    preds_dir = base / "csv"

    pred_files = sorted(preds_dir.glob("churn_predictions*.csv"))
    if not pred_files:
        raise SystemExit(f"No prediction files found under {preds_dir}")

    rows = [summarize_predictions(data_path, p) for p in pred_files]
    metrics_df = pd.DataFrame(rows)

    out_csv = base / "csv" / "model_metrics_summary.csv"
    metrics_df.to_csv(out_csv, index=False)

    out_md = base / "reports" / "model_metrics_summary.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    write_markdown_report(out_md, metrics_df)

    # Also print a compact view for terminal
    view = metrics_df[["model_file", "roc_auc", "pr_auc", "f1_pos", "precision_pos", "recall_pos", "accuracy"]].copy()
    print(view.sort_values("roc_auc", ascending=False, na_position="last").to_string(index=False))
    print(f"\nWrote: {out_md}")
    print(f"Wrote: {out_csv}")


if __name__ == "__main__":
    main()
