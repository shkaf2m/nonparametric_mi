import argparse
from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.stats import t

def load_validation_tables(results_dir):
    grouped_tables = {}
    for path in sorted(results_dir.glob("*_results.csv")):
        benchmark = path.stem.removesuffix("_results")
        split_name = re.fullmatch(r"(.+)_samplesize_(\d+)", benchmark)
        if split_name:
            benchmark, sample_size = split_name.groups()
            sample_size = int(sample_size)
        else:
            sample_size = None
        table = pd.read_csv(path)
        if "score" not in table.columns:
            table = table.rename(columns={"hat_mi": "score"})
        grouped_tables.setdefault(benchmark, {})[sample_size] = table

    tables = []
    for benchmark, by_size in grouped_tables.items():
        legacy_table = by_size.pop(None, None)
        parts = list(by_size.values())
        if legacy_table is not None:
            # Если есть оба формата, используем новый файл для совпадающего N.
            remaining = legacy_table.loc[~legacy_table["sample_size"].isin(by_size)]
            if not remaining.empty or not parts:
                parts.append(remaining)
        table = pd.concat(parts, ignore_index=True)
        distribution = next(
            (name for name in sorted(DISTRIBUTION_TITLES, key=len, reverse=True)
             if benchmark == name or benchmark.startswith(f"{name}_")),
            benchmark,
        )
        if distribution == "normal" and table["true_mi"].eq(0).all():
            distribution = "normal_uncorrelated"
        if distribution not in ("normal", "normal_uncorrelated"):
            table = table.loc[table["estimator"] != "CCA"]
        tables.append((distribution, benchmark, table))

    order = {name: index for index, name in enumerate(DISTRIBUTION_TITLES)}
    return sorted(tables, key=lambda item: (order.get(item[0], len(order)), item[1]))


DISTRIBUTION_TITLES = {
    "normal": "Correlated Normal",
    "normal_uncorrelated": "Uncorrelated Normal",
    "uniform": "Correlated Uniform",
    "smooth_uniform": "Smoothed Uniform",
    "loggammaexpon": "Log-Gamma-Exponential",
    "rotate_loggammaexpon": "Transformed Log-Gamma-Exponential",
    "spiral_normal": "Spiral Normal",
    "quadratic_gamma": "Quadratic Gamma",
}

ESTIMATOR_STYLES = {
    "KSG": {"color": "#222222", "marker": "o"},
    "1-SMI": {"color": "#d55e00", "marker": "s"},
    "KL": {"color": "#0072b2", "marker": "^"},
    "CCA": {"color": "#009e73", "marker": "D"},
}

def draw_metric_figure(tables, *, x_column="sample_size"):
    by_dimension = x_column == "dim_count"
    fig, axes = plt.subplots(
        3, len(tables), sharex="col", sharey="row", squeeze=False,
        figsize=(3.5 * len(tables), 9), layout="constrained",
    )
    fig.supxlabel("Dimension d" if by_dimension else "Sample size")
    axes[0, 0].set_ylabel("Mean estimated MI (nat)")
    axes[1, 0].set_ylabel("MSE (nat²)")
    axes[2, 0].set_ylabel("MAE (nat)")

    handles = {}
    for (mean_ax, mse_ax, mae_ax), (distribution, benchmark, table) in zip(axes.T, tables):
        error = table["score"] - table["true_mi"]
        samples = table.assign(squared_error=error.pow(2), absolute_error=error.abs())
        for estimator, rows in samples.groupby("estimator"):
            grouped = rows.groupby(x_column)
            for ax, column in ((mean_ax, "score"), (mse_ax, "squared_error"), (mae_ax, "absolute_error")):
                stats = grouped[column].agg(["mean", "sem", "count"])
                # Поточечный 95%-й интервал Стьюдента по повторам в каждой точке.
                margin = t.ppf(0.975, stats["count"] - 1) * stats["sem"]
                lower = stats["mean"] - margin
                if column != "score":
                    lower = lower.clip(lower=0)
                style = ESTIMATOR_STYLES.get(estimator, {"marker": "o"})
                line, = ax.plot(stats.index, stats["mean"], **style)
                ax.fill_between(stats.index, lower, stats["mean"] + margin,
                                color=line.get_color(), alpha=0.2, linewidth=0)
                handles.setdefault(estimator, line)

        true_mi = table.groupby(x_column)["true_mi"].mean()
        line, = mean_ax.plot(true_mi.index, true_mi, color="0.45", linestyle="--")
        handles.setdefault("True MI", line)
        title = DISTRIBUTION_TITLES.get(distribution, benchmark)
        if sum(item[0] == distribution for item in tables) > 1:
            title = f"{title}\n{benchmark}"
        mean_ax.set_title(title)
        if not by_dimension:
            mae_ax.set_xscale("log")
        mae_ax.set_xticks(true_mi.index)
        mae_ax.xaxis.set_major_formatter(ScalarFormatter())
        for ax in (mean_ax, mse_ax, mae_ax):
            ax.grid(axis="y", alpha=0.25)

    axes[1, 0].set_ylim(bottom=0)
    axes[2, 0].set_ylim(bottom=0)
    order = [name for name in ESTIMATOR_STYLES if name in handles]
    order.extend(sorted(handles.keys() - ESTIMATOR_STYLES.keys()))
    axes[0, 0].legend([handles[name] for name in order], order)
    return fig


def split_figures(raw_tables, plot_type):
    custom_prefixes = ("spiral", "rotate", "quadratic_gamma")
    if plot_type == "curse":
        tables = [table for table in raw_tables if not table[0].startswith(custom_prefixes)]
        if len(tables) != 5:
            raise ValueError(f"Для curse ожидается 5 наборов, найдено {len(tables)}")
        return [
            ("mi_validation_part_1.pdf", tables[:3]),
            ("mi_validation_part_2.pdf", tables[3:]),
        ]

    tables = [table for table in raw_tables if table[0].startswith(custom_prefixes)]
    if not tables:
        raise ValueError("Для custom не найдены результаты пользовательских бенчмарков")
    return [("mi_validation_custom.pdf", tables)]


def main():
    parser = argparse.ArgumentParser(
        description="Построить графики средней оценки MI, MSE и MAE с 95%-ми доверительными интервалами",
    )
    parser.add_argument("--results", type=Path,
                        help="директория с CSV-файлами *_results.csv")
    parser.add_argument("--out", type=Path,
                        help="сохранить графики в PDF в указанную директорию")
    parser.add_argument("--type", choices=("curse", "custom"), required=True,
                        help="curse — две фигуры (3 + 2), custom — все доступные пользовательские бенчмарки на одной фигуре")
    args = parser.parse_args()

    raw_tables = load_validation_tables(args.results)
    try:
        figures = split_figures(raw_tables, args.type)
    except ValueError as error:
        parser.error(str(error))

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    for filename, group in figures:
        figure = draw_metric_figure(group)
        if args.out is not None:
            figure.savefig(args.out / filename)
            plt.close(figure)
    if args.out is None:
        plt.show()


if __name__ == "__main__":
    main()
