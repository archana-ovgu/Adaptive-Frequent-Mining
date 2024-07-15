"""
adaptive_frequent_mining.py

Adaptive frequent itemset mining with automatic dataset download + extraction.

- If you pass a FIMI dataset name (retail/kosarak/T10I4D100K), the script will:
  1) download the .dat.gz
  2) extract it to .dat
  3) run your adaptive FP-Growth pipeline on the extracted .dat

- If you pass a local file path, it will use that directly.

Example:
  python adaptive_frequent_mining.py --dataset retail
  python adaptive_frequent_mining.py --dataset kosarak
  python adaptive_frequent_mining.py --dataset T10I4D100K
  python adaptive_frequent_mining.py --file_path ./data/retail.dat
"""

from __future__ import annotations

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

import argparse
import gzip
import statistics
import time
import warnings
from math import sqrt
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import skew

warnings.filterwarnings("ignore")


# -------------------------
# Download helpers
# -------------------------
FIMI_BASES = [
    "https://fimi.uantwerpen.be/data/",
    "http://fimi.uantwerpen.be/data/",
    "https://fimi.ua.ac.be/data/",
    "http://fimi.ua.ac.be/data/",
]

FIMI_DATASETS = {
    # name you pass      filename on server
    "retail": "retail.dat.gz",
    "kosarak": "kosarak.dat.gz",
    "T10I4D100K": "T10I4D100K.dat.gz",
    "t10i4d100k": "T10I4D100K.dat.gz",
}


def _download(url: str, dst: Path, user_agent: str = "Mozilla/5.0") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": user_agent})
    with urlopen(req) as r, open(dst, "wb") as f:
        f.write(r.read())


def download_and_extract_fimi(dataset: str, data_dir: Path) -> Path:
    """
    Downloads a FIMI dataset (.dat.gz) and extracts it to (.dat).
    Returns the extracted .dat path.
    """
    if dataset not in FIMI_DATASETS:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Choose from: {sorted(FIMI_DATASETS.keys())}"
        )

    gz_name = FIMI_DATASETS[dataset]
    gz_path = data_dir / gz_name
    dat_path = data_dir / gz_name.replace(".gz", "")

    # If already extracted, use it
    if dat_path.exists() and dat_path.stat().st_size > 0:
        return dat_path

    # Download if needed
    if not gz_path.exists() or gz_path.stat().st_size == 0:
        last_err = None
        for base in FIMI_BASES:
            url = base + gz_name
            try:
                print(f"[download] {dataset} from {url}")
                _download(url, gz_path)
                print(f"[download] saved -> {gz_path}")
                break
            except Exception as e:
                last_err = e
                print(f"  failed: {e}")
        else:
            raise RuntimeError(
                f"Could not download dataset '{dataset}'. Last error: {last_err}"
            )

    # Extract
    print(f"[extract] {gz_path} -> {dat_path}")
    with gzip.open(gz_path, "rb") as fin, open(dat_path, "wb") as fout:
        fout.write(fin.read())

    return dat_path


# -------------------------
# Core logic (your algorithm)
# -------------------------
def load_transactions(file_path: Path) -> list[list[int]]:
    """
    Loads transactions in format:
      each line: space-separated integers
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        data = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            # some .dat files might have multiple spaces/tabs
            parts = line.split()
            data.append(list(map(int, parts)))
    return data


def run_adaptive_fpgrowth(
    data: list[list[int]],
    fixed_min_support: float = 1e-25,
    multiplier: float = 0.05,
    rule_confidence_threshold: float = 0.9,
    rule_lift_threshold: float = 1.0,
    rule_output_csv: Path | None = None,
) -> pd.DataFrame:
    te = TransactionEncoder()
    te_ary = te.fit(data).transform(data)
    df = pd.DataFrame(te_ary, columns=te.columns_)

    # initial frequent itemsets
    frequent_itemsets = fpgrowth(df, min_support=fixed_min_support, use_colnames=True)
    if frequent_itemsets.empty:
        raise RuntimeError(
            "No itemsets found with the fixed_min_support. Try increasing it."
        )

    max_level = frequent_itemsets["itemsets"].apply(len).max()
    print(f"[info] max itemset size (level): {max_level}")

    start = time.time()
    frequent_itemsets_end = []
    infrequent_itemsets_end = []
    frequent_items_rules = []

    for level in range(1, int(max_level) + 1):
        frequent_itemsets = fpgrowth(df, min_support=fixed_min_support, use_colnames=True)
        level_1_itemsets = frequent_itemsets[
            frequent_itemsets["itemsets"].apply(lambda x: len(x)) == level
        ]

        if level_1_itemsets.empty:
            continue

        print(f"\n[level {level}] candidates: {len(level_1_itemsets)}")
        support_values = level_1_itemsets.support
        skewness = skew(support_values)

        # decide mean vs median based thresholding
        if -1 < skewness < 1:
            central_value = statistics.mean(support_values)
            std_dev_value = sqrt(
                sum((x - central_value) ** 2 for x in support_values) / len(support_values)
            )
            min_support_threshold = central_value - multiplier * std_dev_value
            print("[threshold] using mean")
        else:
            central_value = statistics.median(support_values)
            q75, q25 = np.percentile(list(support_values), [75, 25])
            iqr = q75 - q25
            min_support_threshold = central_value - multiplier * iqr
            print("[threshold] using median")

        # safety clamp: support cannot be negative
        min_support_threshold = max(float(min_support_threshold), 0.0)
        print(f"[threshold] min_support_threshold={min_support_threshold}")

        frequent_itemsets_after = fpgrowth(
            df, min_support=min_support_threshold, use_colnames=True
        )
        level_itemsets = frequent_itemsets_after[
            frequent_itemsets_after["itemsets"].apply(lambda x: len(x)) == level
        ]
        print(f"[level {level}] kept: {len(level_itemsets)}")

        # find which were filtered out
        series1_tuples = level_1_itemsets.itemsets.apply(tuple)
        series2_tuples = level_itemsets.itemsets.apply(tuple)
        difference_lists = level_1_itemsets.itemsets[~series1_tuples.isin(series2_tuples)]

        to_remove = []
        for itemset in difference_lists:
            itemset_list = list(itemset)
            to_remove.append(itemset_list)
            infrequent_itemsets_end.append(itemset_list)

        # remove infrequent patterns from dataframe (as you did)
        for itemset_list in to_remove:
            cols = itemset_list
            # This loop is expensive for large datasets; kept to match your logic.
            for idx, row in df.iterrows():
                if all(row[c] for c in cols):
                    df.loc[idx, cols] = 0

        frequent_itemsets_end.append(level_itemsets.itemsets)
        frequent_items_rules.append(level_itemsets)

    if not frequent_items_rules:
        raise RuntimeError("No frequent itemsets remained after adaptive filtering.")

    result_df = pd.concat(frequent_items_rules, ignore_index=True)
    end = time.time()

    print("\n[done] result frequent itemsets (all levels):", len(result_df))
    print("[done] time taken (s):", end - start)
    print("[done] infrequent itemsets removed:", len(infrequent_itemsets_end))

    # Optional: rules (keep but don’t assume CSV exists)
    try:
        rules = association_rules(result_df, metric="confidence", min_threshold=0.75)
        rules = rules[(rules["confidence"] >= rule_confidence_threshold) & (rules["lift"] > rule_lift_threshold)]
        print("[rules] number of rules generated:", len(rules))
        if rule_output_csv is not None:
            rule_output_csv.parent.mkdir(parents=True, exist_ok=True)
            rules.to_csv(rule_output_csv, index=False)
            print(f"[rules] saved -> {rule_output_csv}")
    except Exception as e:
        print(f"[rules] skipped (reason: {e})")

    return result_df


def main():
    print("SCRIPT STARTED")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Auto-download FIMI dataset: retail | kosarak | T10I4D100K",
    )
    parser.add_argument(
        "--file_path",
        type=str,
        default=None,
        help="Use a local transaction file instead of downloading (space-separated ints).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Where to store downloaded/extracted datasets (default: ./data)",
    )
    parser.add_argument(
        "--fixed_min_support",
        type=float,
        default=1e-25,
        help="Initial (very low) min support for candidate generation.",
    )
    parser.add_argument(
        "--multiplier",
        type=float,
        default=0.05,
        help="Multiplier used in adaptive threshold computation.",
    )
    parser.add_argument(
        "--save_rules_csv",
        action="store_true",
        help="If set, saves association rules to ./outputs/association_rules.csv",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if args.file_path:
        tx_path = Path(args.file_path)
        if not tx_path.exists():
            raise FileNotFoundError(f"file_path not found: {tx_path}")
    elif args.dataset:
        tx_path = download_and_extract_fimi(args.dataset, data_dir)
    else:
        raise ValueError("Provide either --dataset or --file_path")

    print(f"[input] using transactions file: {tx_path.resolve()}")

    data = load_transactions(tx_path)

    rule_csv = Path("outputs/association_rules.csv") if args.save_rules_csv else None

    run_adaptive_fpgrowth(
        data=data,
        fixed_min_support=args.fixed_min_support,
        multiplier=args.multiplier,
        rule_output_csv=rule_csv,
    )


if __name__ == "__main__":
    main()
