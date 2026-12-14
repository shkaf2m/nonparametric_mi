"""Отдельные графики ROC-AUC для наборов Curse и custom."""

import argparse
import re
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pandas as pd
from independ_visualize import draw_auc_figure, load_auc_tables
from validate_visualize_split import DISTRIBUTION_TITLES, ESTIMATOR_STYLES

def load_benchmark_tables(results_dir, suffix):
    grouped_tables = {}
    for path in sorted(results_dir.glob(f"*_{suffix}.csv")):
        benchmark = path.stem.removesuffix(f"_{suffix}")
        match = re.fullmatch(
            r"(.+)_mi_(\d+(?:\.\d+)?)(?:_samplesize_(\d+))?",
            benchmark,
        )
        if match is None:
            continue
        distribution, mi, sample_size = match.groups()
        size = int(sample_size) if sample_size is not None else None
        grouped_tables.setdefault((float(mi), distribution), {})[size] = pd.read_csv(path)

    tables = {}
    for (mi, distribution), by_size in grouped_tables.items():
        legacy_table = by_size.pop(None, None)
        parts = list(by_size.values())
        if legacy_table is not None:
            # Для размера с отдельным CSV берём значения из него.
            remaining = legacy_table.loc[~legacy_table["sample_size"].isin(by_size)]
            if not remaining.empty or not parts:
                parts.append(remaining)
        tables.setdefault(mi, {})[distribution] = pd.concat(parts, ignore_index=True)
    return tables


def load_auc_tables(results_dir):
    return load_benchmark_tables(results_dir, "auc")


def draw_auc_figure(mi, tables, *, dimension=None, sample_size=None, lowest_auc=None):
    by_dimension = sample_size is not None
    x_column = "dim_count" if by_dimension else "sample_size"
    distributions = [name for name in DISTRIBUTION_TITLES if name in tables]
    distributions.extend(sorted(tables.keys() - DISTRIBUTION_TITLES.keys()))
    fig, axes = plt.subplots(
        1, len(distributions), sharey=True, squeeze=False,
        figsize=(2.33 * len(distributions), 2.4), layout="constrained",
        # figsize=(3.5 * len(distributions), 3.6), layout="constrained",
    )
    title = f"Independence testing · MI = {mi:g} nat"
    if by_dimension:
        title += f" · N = {sample_size}"
    elif dimension is not None:
        title += f" · d = {dimension}"
    fig.suptitle(title)
    fig.supxlabel("Dimension d" if by_dimension else "Sample size")
    fig.supylabel("ROC-AUC")

    if lowest_auc is None:
        lowest_auc = min(table["roc_auc"].min() for table in tables.values())
    legend_handles = {}
    for ax, distribution in zip(axes[0], distributions):
        table = tables[distribution]
        for estimator, rows in table.groupby("estimator"):
            rows = rows.sort_values(x_column)
            line, = ax.plot(
                rows[x_column], rows["roc_auc"], label=estimator,
                **ESTIMATOR_STYLES.get(estimator, {"marker": "o"}),
            )
            legend_handles.setdefault(estimator, line)

        distribution_title = DISTRIBUTION_TITLES.get(distribution, distribution)
        ax.set_title(fill(distribution_title, width=25, break_long_words=False, break_on_hyphens=False))
        if not by_dimension:
            ax.set_xscale("log")
        ax.set_xticks(sorted(table[x_column].unique()))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylim(max(0, min(0.5, lowest_auc - 0.02)), 1.02)
        ax.axhline(0.5, color="0.5", linestyle=":", linewidth=1)
        ax.grid(axis="y", alpha=0.25)

    order = [name for name in ESTIMATOR_STYLES if name in legend_handles]
    order.extend(sorted(legend_handles.keys() - ESTIMATOR_STYLES.keys()))
    axes[0, 0].legend(
        [legend_handles[name] for name in order], order,
        loc="best", frameon=True, framealpha=0.3
    )
    return fig


DISTRIBUTION_GROUPS = {
    "curse": ("normal", "uniform", "smooth_uniform", "loggammaexpon"),
    "custom": ("rotate_loggammaexpon", "spiral_normal", "quadratic_gamma"),
}


def split_auc_tables(tables):
    groups_by_mi = {}
    for mi, distributions in sorted(tables.items()):
        for name, members in DISTRIBUTION_GROUPS.items():
            group = {member: distributions[member] for member in members if member in distributions}
            if group:
                groups_by_mi.setdefault(mi, {})[name] = group
    return groups_by_mi


def draw_split_auc_figures(groups_by_mi, *, sample_size=None):
    suffix = f"_dimension_n{sample_size}" if sample_size is not None else ""
    for mi, groups in groups_by_mi.items():
        lowest_auc = min(table["roc_auc"].min() for group in groups.values() for table in group.values())
        for name, group in groups.items():
            filename = f"roc_auc_mi_{mi:g}_{name}{suffix}.pdf"
            figure = draw_auc_figure(mi, group, sample_size=sample_size, lowest_auc=lowest_auc)
            yield filename, figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/new_independ"),
                        help="директория с CSV-файлами *_auc.csv")
    parser.add_argument("--out", type=Path, help="директория для PDF (по умолчанию показать графики)")
    args = parser.parse_args()

    tables = load_auc_tables(args.results)
    if not tables:
        parser.error(f"В {args.results} не найдены сводки ROC-AUC (*_auc.csv)")
    groups_by_mi = split_auc_tables(tables)
    if not groups_by_mi:
        parser.error(f"В {args.results} не найдены результаты для распределений Curse или custom")

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    for filename, figure in draw_split_auc_figures(groups_by_mi):
        if args.out is not None:
            figure.savefig(args.out / filename)
            plt.close(figure)
    if args.out is None:
        plt.show()


if __name__ == "__main__":
    main()
