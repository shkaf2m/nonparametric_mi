import argparse
import pickle
import os
import platform
import numpy as np
import pandas as pd
from pathlib import Path
import tqdm

import scipy.stats as sps
from generate_sample import generate_loggammaexpon_sample, generate_normal_sample, generate_smooth_uniform_sample, generate_uniform_sample, generate_quadratic_gamma_sample
from generate_benchmark_validate import non_linear_radial, non_linear_spiral
"""
Создаём бенчмарки для оценки качества критерия независимости
"""

SAMPLE_SIZE_GRID = [110, 250, 500, 1000]
DIM_GRID = [2, 10, 20, 30]
SAMPLES_COUNT = 300
MI_GRID = [1, 2]

# по MI понимаем значение параметра
EPS_GRID = {
    (1, 2):  0.5,
    (1, 10): 2.5,
    (1, 20): 5.0,
    (1, 30): 7.5,
    (2, 2):  0.231960952987,
    (2, 10): 1.25,
    (2, 20): 2.5,
    (2, 30): 3.75,
}

THETA_GRID = {
    (1, 2):  0.816115506864,
    (1, 10): 4.82812619484,
    (1, 20): 9.83063655378,
    (1, 30): 14.8315164905,
    (2, 2):  0.316399748648,
    (2, 10): 2.32376478882,
    (2, 20): 4.82812619484,
    (2, 30): 7.32977742383,
}

# Решения gamma_mi(alpha, dim_count) = mi: зависимы все координаты.
ALPHA_GRID = {
    (1, 2):  0.780028367389,
    (1, 10): 2.880734102761,
    (1, 20): 5.398495448975,
    (1, 30): 7.904551809553,
    (2, 2):  0.466203971073,
    (2, 10): 1.598613749888,
    (2, 20): 2.880734102761,
    (2, 30): 4.142488207250,
}

GENERATORS = {
    "normal": generate_normal_sample,
    "uniform": generate_uniform_sample,
    "smooth_uniform": generate_smooth_uniform_sample,
    "loggammaexpon": generate_loggammaexpon_sample,
    "rotate_loggammaexpon": generate_loggammaexpon_sample,
    "spiral_normal": generate_normal_sample,
    "quadratic_gamma": generate_quadratic_gamma_sample
}

# у каждого генератора первый параметр - либо mi, либо внутренний параметр
# пишем универсальную функцию
def get_parameter(distribution_label, mi, dim_count):
    """Параметр генератора для заданной СУММАРНОЙ MI > 0."""

    if distribution_label in ("normal", "uniform", "spiral_normal"):
        # уже принимают mi
        return mi

    # предпосчитанная сетка 
    if distribution_label == "smooth_uniform":
        eps = EPS_GRID[(mi, dim_count)]
        return eps

    # if distribution_label == "loggammaexpon":
    if distribution_label in ("loggammaexpon", "rotate_loggammaexpon"):
        theta = THETA_GRID[(mi, dim_count)]
        return theta 

    if distribution_label == "quadratic_gamma":
        return ALPHA_GRID[(mi, dim_count)]

    raise ValueError(f"Unknown distribution: {distribution_label}")


def generate_benchmark(
    distribution_label,
    mi,
    seed=0,
    sample_sizes=SAMPLE_SIZE_GRID,
    dims=DIM_GRID,
    repeats=SAMPLES_COUNT,
):
    return dict(iter_benchmark_samples(distribution_label, mi, seed, sample_sizes, dims, repeats))


def iter_benchmark_samples(
    distribution_label,
    mi,
    seed=0,
    sample_sizes=SAMPLE_SIZE_GRID,
    dims=DIM_GRID,
    repeats=SAMPLES_COUNT,
):
    """
    На каждый (n, d) генерируются положительные датасеты.
    Из каждого получается один отрицательный датасет перестановкой Y.
    """

    rng = np.random.default_rng(seed)
    generator = GENERATORS[distribution_label]
    parameters = {d: get_parameter(distribution_label, mi, d) for d in dims}

    for sample_size in tqdm.tqdm(sample_sizes, desc=f"label = {distribution_label}"):
        sample_benchmark = []

        for dim_count in dims:
            parameter = parameters[dim_count]

            for _ in range(repeats):
                sample_seed = int(rng.integers(0, 2**63, dtype=np.int64))
                sample = generator(
                    parameter,
                    sample_size,
                    dim_count,
                    depends_dim_count=dim_count,
                    seed=sample_seed,
                )

                X, Y = sample["X"], sample["Y"]

                # делаем диффеоморфизмы если нужно
                if distribution_label == "rotate_loggammaexpon":
                    X = non_linear_radial(X)

                if distribution_label == "spiral_normal":
                    X = non_linear_spiral(X)

                # исходная зависимая выборка.
                sample_benchmark.append({
                    **sample,
                    "X": X,
                    "label": 1,
                    "dim_count": dim_count,
                })

                # получение независимых выборок через перестановку
                permutation = rng.permutation(sample_size)
                sample_benchmark.append({
                    "X": X,
                    "Y": Y[permutation],
                    "label": 0,
                    "MI": 0,
                    "seed": sample_seed,
                    "dim_count": dim_count,
                })

        yield sample_size, sample_benchmark

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Сгенерировать и сохранить бенчмарк")
    ap.add_argument("--out", required=True, help="папка для бенчмарка, например bench_v1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    seed = args.seed

    out_dir.mkdir(parents=True, exist_ok=True)

    for distribution_id, label in enumerate(GENERATORS):
        for mi in MI_GRID:
            benchmark_seed = np.random.SeedSequence([seed, distribution_id, mi]).generate_state(1)[0]
            for sample_size, samples in iter_benchmark_samples(label, mi, benchmark_seed):
                out_file = out_dir / f"{label}_mi_{mi}_samplesize_{sample_size}.pkl"
                with out_file.open("wb") as f:
                    pickle.dump({sample_size: samples}, f)
                del samples
        
        print(f"Generate {label}")
