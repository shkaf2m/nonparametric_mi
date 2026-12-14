"""Графики ROC-AUC по размерности при фиксированном объёме выборки для Curse и custom."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from independ_visualize_split import load_benchmark_tables, draw_split_auc_figures, split_auc_tables


def calculate_auc_tables(score_tables, sample_size):
    auc_tables = {}
    available_sizes = set()
    for mi, distributions in score_tables.items():
        for distribution, table in distributions.items():
            missing = {"dim_count", "estimator", "sample_size", "label", "score"} - set(table.columns)
            if missing:
                columns = ", ".join(sorted(missing))
                raise ValueError(f"{distribution}, MI={mi:g}: в результатах нет столбцов {columns}")

            available_sizes.update(table["sample_size"].dropna().unique())
            selected = table.loc[table["sample_size"] == sample_size]
            auc_rows = []
            for (estimator, dimension), rows in selected.groupby(["estimator", "dim_count"]):
                labels = rows["label"]
                if set(labels) != {0, 1}:
                    raise ValueError(
                        f"{distribution}, MI={mi:g}, d={dimension}, N={sample_size}, {estimator}: "
                        "для ROC-AUC нужны метки обоих классов (0 и 1)"
                    )
                auc_rows.append({
                    "estimator": estimator,
                    "dim_count": dimension,
                    "roc_auc": roc_auc_score(labels, rows["score"]),
                })
            if auc_rows:
                auc_tables.setdefault(mi, {})[distribution] = pd.DataFrame(auc_rows)

    if not auc_tables:
        sizes = ", ".join(f"{size:g}" for size in sorted(available_sizes)) or "нет данных"
        raise ValueError(f"Нет результатов для N={sample_size}. Доступные объёмы выборки: {sizes}")
    return auc_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/new_independ"),
                        help="директория с исходными CSV-файлами *_results.csv")
    parser.add_argument("--sample-size", type=int, required=True, help="объём выборки N")
    parser.add_argument("--out", type=Path, help="директория для PDF (по умолчанию показать графики)")
    args = parser.parse_args()

    score_tables = load_benchmark_tables(args.results, "results")
    if not score_tables:
        parser.error(f"В {args.results} не найдены результаты бенчмарков (*_results.csv)")
    try:
        tables = calculate_auc_tables(score_tables, args.sample_size)
    except ValueError as error:
        parser.error(str(error))
    groups_by_mi = split_auc_tables(tables)
    if not groups_by_mi:
        parser.error(f"В {args.results} не найдены результаты для распределений Curse или custom при N={args.sample_size}")

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    for filename, figure in draw_split_auc_figures(groups_by_mi, sample_size=args.sample_size):
        if args.out is not None:
            figure.savefig(args.out / filename)
            plt.close(figure)
    if args.out is None:
        plt.show()


if __name__ == "__main__":
    main()
