"""Validate AI4I data, create the fixed split, and write the data card."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import (
    FAILURE_COLUMNS,
    MODEL_LABEL_COLUMNS,
    NUMERIC_SOURCE_COLUMNS,
    RAW_FEATURE_COLUMNS,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = ["UDI", "Product ID", *RAW_FEATURE_COLUMNS, *FAILURE_COLUMNS]
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if data.empty:
        raise ValueError("The dataset is empty.")
    if data[required].isna().any().any():
        raise ValueError("The dataset contains missing values in required columns.")
    if data["UDI"].duplicated().any():
        raise ValueError("UDI must be unique.")
    if not set(data["Type"].astype(str).unique()).issubset({"L", "M", "H"}):
        raise ValueError("Type contains values outside L/M/H.")
    if (data[NUMERIC_SOURCE_COLUMNS] < 0).any().any():
        raise ValueError("Numeric source columns must be non-negative.")
    invalid_labels = [
        column
        for column in FAILURE_COLUMNS
        if not set(pd.unique(data[column])).issubset({0, 1})
    ]
    if invalid_labels:
        raise ValueError(f"Labels are not binary: {invalid_labels}")
    return data.reset_index(drop=True)


def normalize_failure_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Define overall failure as the logical OR of the five failure modes."""

    corrected = data.copy()
    mode_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    corrected["Machine failure"] = (
        corrected[mode_columns].max(axis=1).astype(int)
    )
    return corrected


def iterative_train_test_split(
    label_frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic iterative-stratified multilabel split."""

    observed_labels = label_frame.to_numpy(dtype=np.int8)
    # Treat the all-negative combination as its own stratification group.
    # Without it, the large remainder of the test set would be filled randomly
    # and could over-sample positive rows.
    normal_group = (observed_labels.sum(axis=1) == 0).astype(np.int8).reshape(-1, 1)
    labels = np.column_stack([observed_labels, normal_group])
    n_rows, n_labels = labels.shape
    test_count = int(round(n_rows * test_size))
    rng = np.random.default_rng(random_state)

    desired_test = np.rint(labels.sum(axis=0) * test_size).astype(int)
    desired_test = np.minimum(desired_test, labels.sum(axis=0))

    unassigned = set(range(n_rows))
    test_indices: list[int] = []
    label_order = np.argsort(labels.sum(axis=0), kind="stable")

    for label_index in label_order:
        candidates = np.array(
            [
                index
                for index in unassigned
                if labels[index, label_index] == 1
            ],
            dtype=int,
        )
        current_test = sum(
            1 for index in test_indices if labels[index, label_index] == 1
        )
        needed = int(desired_test[label_index] - current_test)
        if needed <= 0 or candidates.size == 0:
            continue
        take = min(needed, candidates.size)
        chosen = rng.choice(candidates, size=take, replace=False)
        for index in chosen:
            index_int = int(index)
            test_indices.append(index_int)
            unassigned.remove(index_int)

    remaining_needed = test_count - len(test_indices)
    if remaining_needed > 0:
        pool = np.array(sorted(unassigned), dtype=int)
        chosen = rng.choice(pool, size=remaining_needed, replace=False)
        for index in chosen:
            index_int = int(index)
            test_indices.append(index_int)
            unassigned.remove(index_int)

    train_indices = np.array(sorted(unassigned), dtype=int)
    test_indices_array = np.array(sorted(test_indices), dtype=int)
    if len(train_indices) + len(test_indices_array) != n_rows:
        raise RuntimeError("The split does not cover every row exactly once.")
    if np.intersect1d(train_indices, test_indices_array).size:
        raise RuntimeError("Train and test indices overlap.")
    return train_indices, test_indices_array


def summarize_dataset(data: pd.DataFrame) -> dict[str, Any]:
    label_counts = {
        column: int(data[column].sum()) for column in FAILURE_COLUMNS
    }
    mode_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    any_mode = data[mode_columns].max(axis=1)
    inconsistencies = {
        "overall_zero_but_any_mode_one": int(
            ((data["Machine failure"] == 0) & (any_mode == 1)).sum()
        ),
        "overall_one_but_all_modes_zero": int(
            ((data["Machine failure"] == 1) & (any_mode == 0)).sum()
        ),
    }
    ranges = {
        column: {
            "min": float(data[column].min()),
            "max": float(data[column].max()),
            "mean": float(data[column].mean()),
        }
        for column in NUMERIC_SOURCE_COLUMNS
    }
    combinations = (
        data[["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]]
        .astype(str)
        .agg("".join, axis=1)
        .value_counts()
        .sort_index()
    )
    return {
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "type_counts": {
            str(key): int(value) for key, value in data["Type"].value_counts().items()
        },
        "label_counts": label_counts,
        "label_rate": {
            key: round(value / len(data), 6) for key, value in label_counts.items()
        },
        "label_combinations": {
            str(key): int(value) for key, value in combinations.items()
        },
        "label_inconsistencies": inconsistencies,
        "numeric_ranges": ranges,
    }


def split_summary(
    data: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for column in MODEL_LABEL_COLUMNS:
        train_positive = int(data.iloc[train_indices][column].sum())
        test_positive = int(data.iloc[test_indices][column].sum())
        rows.append(
            {
                "label": column,
                "total_positive": int(data[column].sum()),
                "train_positive": train_positive,
                "test_positive": test_positive,
                "train_rate": train_positive / len(train_indices),
                "test_rate": test_positive / len(test_indices),
            }
        )
    return pd.DataFrame(rows)


def write_data_card(
    path: Path,
    raw_summary: dict[str, Any],
    summary: dict[str, Any],
    split_table: pd.DataFrame,
    checksum: str,
) -> None:
    label_lines = "\n".join(
        f"| `{key}` | {value} | {summary['label_rate'][key]:.2%} |"
        for key, value in summary["label_counts"].items()
    )
    split_lines = "\n".join(
        f"| `{row.label}` | {row.train_positive} | {row.test_positive} |"
        for row in split_table.itertuples(index=False)
    )
    card = f"""# AI4I 2020 数据卡

## 来源与许可

- 数据集：AI4I 2020 Predictive Maintenance Dataset
- 来源：UCI Machine Learning Repository，数据集编号 601
- 许可：CC BY 4.0
- 原始文件：`data/raw/ai4i2020.csv`
- SHA256：`{checksum}`
- 数据性质：模拟数据，不是工厂真实采集的时序记录

## 数据概况

- 行数：{summary['rows']}
- 列数：{summary['columns']}
- 缺失值：{summary['missing_values']}
- 完全重复行：{summary['duplicate_rows']}
- 产品类型分布：{summary['type_counts']}

## 标签分布

| 标签 | 正样本数 | 比例 |
|---|---:|---:|
{label_lines}

故障模式可以重叠，因此各模式正样本数之和不必等于总体故障数。

## 标签修正规则

- 原始数据中 `Machine failure=0` 但任一分项为 1：{raw_summary['label_inconsistencies']['overall_zero_but_any_mode_one']} 条，将总体标签从 0 改为 1。
- 原始数据中 `Machine failure=1` 但五个分项均为 0：{raw_summary['label_inconsistencies']['overall_one_but_all_modes_zero']} 条，将总体标签从 1 改为 0。
- 修正后统一使用 `Machine failure = max(TWF, HDF, PWF, OSF, RNF)`。
- 修正后仍不一致的记录：{summary['label_inconsistencies']['overall_zero_but_any_mode_one'] + summary['label_inconsistencies']['overall_one_but_all_modes_zero']} 条。

原始 CSV 不修改，修正后的数据保存在 `data/processed/ai4i_label_corrected.csv`。后续划分、训练和评估只使用修正数据。由于总体标签现在包含随机故障 `RNF`，总体模型仍可能漏掉无法由传感器特征预测的随机故障。

## 固定数据划分

使用多标签迭代分层，测试集比例为 20%，随机种子为 42。

| 标签 | 训练集正样本 | 测试集正样本 |
|---|---:|---:|
{split_lines}

测试集从划分后冻结，不参与过采样、参数选择、概率校准或阈值选择。

## 特征处理

删除 `UDI` 和 `Product ID`。保留产品类型和五项传感器数据，并增加温差、功率及刀具磨损与扭矩的乘积。产品类型采用独热编码。

## 已知限制

- `RNF` 是随机故障，不建立部署预测模型。
- 数据不是时间序列，不能识别设备退化和故障演化趋势。
- 数据为模拟数据，模型结论不能直接等同于真实工厂诊断。
- 部分标签组合样本极少，测试指标存在较大抽样波动。
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(card, encoding="utf-8")


def prepare_dataset(
    input_csv: Path,
    processed_dir: Path,
    docs_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    raw_data = load_and_validate(input_csv)
    raw_summary = summarize_dataset(raw_data)
    data = normalize_failure_labels(raw_data)
    labels = data[MODEL_LABEL_COLUMNS]
    train_indices, test_indices = iterative_train_test_split(
        labels,
        test_size=test_size,
        random_state=random_state,
    )
    split_table = split_summary(data, train_indices, test_indices)
    summary = summarize_dataset(data)
    checksum = sha256_file(input_csv)

    processed_dir.mkdir(parents=True, exist_ok=True)
    assignments = pd.DataFrame(
        {
            "row_index": np.arange(len(data), dtype=int),
            "UDI": data["UDI"].astype(int),
            "split": np.where(
                np.isin(np.arange(len(data)), train_indices),
                "train",
                "test",
            ),
        }
    )
    assignments.to_csv(processed_dir / "split_assignments.csv", index=False)
    data.to_csv(processed_dir / "ai4i_label_corrected.csv", index=False)
    split_table.to_csv(processed_dir / "split_label_counts.csv", index=False)
    (processed_dir / "data_summary.json").write_text(
        json.dumps(
            {
                **summary,
                "raw_label_inconsistencies": raw_summary[
                    "label_inconsistencies"
                ],
                "sha256": checksum,
                "random_state": random_state,
                "test_size": test_size,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_data_card(
        docs_dir / "DATA_CARD.md",
        raw_summary,
        summary,
        split_table,
        checksum,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/ai4i2020.csv"),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("docs"),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    prepare_dataset(
        args.input,
        args.processed_dir,
        args.docs_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"Prepared data split in {args.processed_dir}")


if __name__ == "__main__":
    main()
