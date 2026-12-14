"""Средняя оценка MI, MSE и MAE с 95% ДИ по размерности при фиксированном N."""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt

from validate_visualize_split import draw_metric_figure, split_figures, load_validation_tables

def add_dimensions(rows, benchmark_dir, benchmark, size):
    if "dim_count" in rows and rows["dim_count"].notna().all():
        return rows

    path = benchmark_dir / f"{benchmark}_samplesize_{size}.pkl"
    if not path.exists():
        path = benchmark_dir / f"{benchmark}.pkl"
    if not path.exists():
        raise ValueError(f"В {benchmark_dir} отсутствует бенчмарк {benchmark} для N={size}")

    with path.open("rb") as source:
        samples = pickle.load(source).get(size)
    if samples is None:
        raise ValueError(f"В {path} отсутствуют данные для N={size}")
    # run_estimators_validate.py присваивает sample_id через enumerate(samples).
    dimensions = {i: sample["X"].shape[1] for i, sample in enumerate(samples)}
    dimension = rows["sample_id"].map(dimensions)
    if dimension.isna().any():
        raise ValueError(f"В {path} отсутствуют sample_id из таблицы результатов для N={size}")
    return rows.assign(dim_count=dimension)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        help="директория с CSV-файлами результатов")
    parser.add_argument("--benchmarks", type=Path,
                        help="директория с исходными бенчмарками для восстановления размерностей")
    parser.add_argument("--type", choices=("curse", "custom"), required=True,
                        help="curse — пять стандартных бенчмарков, custom — доступные пользовательские бенчмарки")
    parser.add_argument("--sample-size", type=int, help="показать только выбранное N")
    parser.add_argument("--out", type=Path, help="директория для PDF (по умолчанию показать графики)")
    args = parser.parse_args()

    try:
        groups = split_figures(load_validation_tables(args.results), args.type)
        sizes = sorted({size for _, group in groups for _, _, table in group
                        for size in table["sample_size"].unique()})
        if args.sample_size is not None:
            if args.sample_size not in sizes:
                parser.error(f"Нет результатов для N={args.sample_size}. Доступны: {', '.join(map(str, sizes))}")
            sizes = [args.sample_size]

        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
        for size in sizes:
            for filename, group in groups:
                panels = []
                for distribution, benchmark, table in group:
                    rows = table.loc[table["sample_size"] == size]
                    if not rows.empty:
                        rows = add_dimensions(rows, args.benchmarks, benchmark, size)
                        panels.append((distribution, benchmark, rows))
                if not panels:
                    continue
                figure = draw_metric_figure(panels, x_column="dim_count")
                figure.suptitle(f"N = {size}")
                if args.out is not None:
                    figure.savefig(args.out / f"{Path(filename).stem}_dimension_n{size}.pdf")
                    plt.close(figure)
    except ValueError as error:
        parser.error(str(error))

    if args.out is None:
        plt.show()


if __name__ == "__main__":
    main()
