from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
CLEAN_OUTPUT = "churn_cleaned.csv"
REPORT_OUTPUT = "eda_report.md"
PLOTS_DIR = "plots"


def load_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.copy()

    # Coerce TotalCharges to numeric and impute missing values with median.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Binary target label (1 = churn).
    y = (df[TARGET_COLUMN].str.lower() == "yes").astype(int)
    df["churn_label"] = y

    return df, y


def generate_plots(df: pd.DataFrame, output_dir: Path) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_files = []

    # Set style
    sns.set_theme(style="whitegrid")

    # 1. Target Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x="churn_label", data=df)
    plt.title("Churn Distribution (0=No, 1=Yes)")
    target_path = output_dir / "target_distribution.png"
    plt.savefig(target_path)
    plt.close()
    plot_files.append(target_path.name)

    # 2. Numeric Distributions by Churn
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(numeric_cols, 1):
        plt.subplot(1, 3, i)
        sns.boxplot(x="churn_label", y=col, data=df)
        plt.title(f"{col} by Churn")
    plt.tight_layout()
    num_path = output_dir / "numeric_distributions.png"
    plt.savefig(num_path)
    plt.close()
    plot_files.append(num_path.name)

    # 3. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=["number"])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Feature Correlation")
    corr_path = output_dir / "correlation_heatmap.png"
    plt.savefig(corr_path)
    plt.close()
    plot_files.append(corr_path.name)

    # 4. Key Categorical Features
    cat_cols = ["Contract", "InternetService", "PaymentMethod"]
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(cat_cols, 1):
        plt.subplot(1, 3, i)
        sns.countplot(x=col, hue="churn_label", data=df)
        plt.title(f"{col} Churn Split")
        plt.xticks(rotation=45)
    plt.tight_layout()
    cat_path = output_dir / "categorical_churn.png"
    plt.savefig(cat_path)
    plt.close()
    plot_files.append(cat_path.name)

    print(f"Generated {len(plot_files)} plots in {output_dir}")
    return plot_files


def summarize(df: pd.DataFrame, y: pd.Series, plot_files: List[str] = None, plots_dir: Path = None) -> List[str]:
    lines: List[str] = []
    lines.append("# Telco Customer Churn - EDA\n")
    lines.append(f"Rows: {len(df)}, Columns: {df.shape[1]}")

    if plot_files and plots_dir:
        lines.append("\n## Visualizations")
        for plot_file in plot_files:
            # Markdown image link relative to the report file
            rel_path = plots_dir / plot_file
            lines.append(f"\n### {plot_file}")
            lines.append(f"![{plot_file}]({rel_path.as_posix()})")

    lines.append("\n## Dtypes")
    dtype_table = df.dtypes.to_frame(name="dtype")
    lines.append(dtype_table.to_markdown())

    lines.append("\n## Missing Values")
    missing = df.isna().sum()
    lines.append(missing.to_frame(name="missing_count").to_markdown())

    lines.append("\n## Target Distribution")
    counts = y.value_counts().sort_index()
    lines.append(counts.to_frame(name="count").to_markdown())
    lines.append("\nProportion:")
    lines.append((counts / len(y)).to_frame(name="share").to_markdown())

    lines.append("\n## Numeric Summary")
    numeric_cols = df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        lines.append(df[numeric_cols].describe().transpose().to_markdown())
    else:
        lines.append("No numeric columns detected.")

    lines.append("\n## Categorical Top Categories (up to 5)")
    cat_cols = df.select_dtypes(include=["object"]).columns
    if len(cat_cols) == 0:
        lines.append("No categorical columns detected.")
    else:
        for col in cat_cols:
            vc = df[col].value_counts().head(5)
            lines.append(f"\n### {col}")
            lines.append(vc.to_frame(name="count").to_markdown())

    lines.append("\n## Correlation with Churn (numeric features)")
    corr_lines = []
    for col in numeric_cols:
        if col == "churn_label":
            continue
        corr = df[col].corr(y)
        corr_lines.append((col, corr))
    if corr_lines:
        corr_df = pd.DataFrame(corr_lines, columns=["feature", "pearson_corr_with_churn"])
        corr_df = corr_df.sort_values(by="pearson_corr_with_churn", key=lambda s: s.abs(), ascending=False)
        lines.append(corr_df.to_markdown(index=False))
    else:
        lines.append("No numeric features for correlation.")

    return lines


def write_report(lines: List[str], path: Path) -> None:
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote EDA report to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDA and preprocessing for churn dataset.")
    parser.add_argument("--data", type=Path, default=Path(DATA_FILE), help="Path to raw churn CSV.")
    parser.add_argument("--clean_out", type=Path, default=Path(CLEAN_OUTPUT), help="Where to save cleaned CSV.")
    parser.add_argument("--report_out", type=Path, default=Path(REPORT_OUTPUT), help="Where to save EDA markdown report.")
    parser.add_argument("--plots_dir", type=Path, default=Path(PLOTS_DIR), help="Directory to save plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_df = load_raw(args.data)
    cleaned_df, y = clean(raw_df)

    cleaned_df.to_csv(args.clean_out, index=False)
    print(f"Wrote cleaned data to {args.clean_out}")

    plot_files = generate_plots(cleaned_df, args.plots_dir)
    report_lines = summarize(cleaned_df, y, plot_files, args.plots_dir)
    write_report(report_lines, args.report_out)


if __name__ == "__main__":
    main()
