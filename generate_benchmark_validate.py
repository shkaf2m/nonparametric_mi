"""Бенчмарки валидации со смесью размерностей для каждого распределения."""

import argparse
from pathlib import Path

import pickle
import pandas as pd
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, lambertw
import scipy.stats as sps
import os
import platform

from generate_sample import (
    generate_loggammaexpon_sample,
    generate_normal_sample,
    generate_smooth_uniform_sample,
    generate_uniform_sample,
    generate_quadratic_gamma_sample,
    gamma_mi
)
"""
Создаём бенчмарки для сравнения оценок взаимной информации
"""

SAMPLE_SIZE_GRID = [110, 250, 500, 1000]
DIM_GRID = [2, 5, 10, 12]


def save_sample_size(out_dir, benchmark_name, sample_size, samples):
    path = Path(out_dir) / f"{benchmark_name}_samplesize_{sample_size}.pkl"
    with path.open("wb") as f:
        pickle.dump({sample_size: samples}, f)

# радиальный диффеоморфизм
def non_linear_radial(X, alpha=0.5):
    norm_sq = np.sum(X ** 2, axis=1, keepdims=True)

    X_new = X * np.sqrt(1 + alpha * norm_sq)

    return X_new

# спиральный диффеоморфизм
def non_linear_spiral(X, alpha=2):
    n = X.shape[1]
    m = n - n % 2

    U = X[:, :m:2]
    V = X[:, 1:m:2]

    norm_sq = U ** 2 + V ** 2
    theta = 4 * alpha * np.arctan(norm_sq)

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    X_new = X.astype(float).copy()

    X_new[:, :m:2] = U * cos_theta - V * sin_theta
    X_new[:, 1:m:2] = U * sin_theta + V * cos_theta

    return X_new

SCENARIOS = [
    ("normal_uncorrelated", generate_normal_sample, 0),
    ("normal", generate_normal_sample, 2),
    ("uniform", generate_uniform_sample, 2),
    ("loggammaexpon", generate_loggammaexpon_sample, 2),
    ("smooth_uniform", generate_smooth_uniform_sample, 2),
    ("rotate_loggammaexpon", generate_loggammaexpon_sample, 2),
    ("spiral_normal", generate_normal_sample, 2),
    ("quadratic_gamma", generate_quadratic_gamma_sample, 2)
]

def iter_benchmark_samples(label, generator, mi, rng, repeats):
    parameters = {}
    for dim in DIM_GRID:
        depends_dim = min(4, dim) if mi else 0
        parameter = mi
        if generator is generate_loggammaexpon_sample:
            # Подбираем theta по аналитической MI на одну зависимую координату.
            mi_per_dim = mi / depends_dim
            parameter = brentq(
                lambda theta: digamma(theta + 1) - np.log(theta) - mi_per_dim,
                0.01, 1 / mi_per_dim,
            )
        elif generator is generate_smooth_uniform_sample:
            mi_per_dim = mi / depends_dim
            if mi_per_dim <= 0.5:
                parameter = 1 / (4 * mi_per_dim)
            else:
                # При eps < 1/2 решаем eps - ln(2 eps) = mi_per_dim.
                parameter = float(-lambertw(-0.5 * np.exp(-mi_per_dim)).real)
        elif generator is generate_quadratic_gamma_sample:
            mi_per_dim = mi / depends_dim
            parameter = brentq(
                lambda alpha: gamma_mi(alpha, 1) - mi_per_dim,
                0.01, 1e4
            )
        parameters[dim] = (depends_dim, parameter)

    for sample_size in SAMPLE_SIZE_GRID:
        samples = []
        for dim in rng.permutation(np.repeat(DIM_GRID, repeats)):
            dim = int(dim)
            depends_dim, parameter = parameters[dim]
            seed = int(rng.integers(0, 2**63, dtype=np.int64))
            sample = generator(parameter, sample_size, dim, depends_dim, seed)
            if label == "rotate_loggammaexpon":
                sample["X"] = non_linear_radial(sample["X"])
            elif label == "spiral_normal":
                sample["X"] = non_linear_spiral(sample["X"])
            sample.update(label=label, dim_count=dim, depends_dim_count=depends_dim)
            samples.append(sample)
        yield sample_size, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Папка для бенчмарков")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=300, help="Число выборок на каждую размерность")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должно быть положительным")

    args.out.mkdir(parents=True, exist_ok=True)
    for scenario_id, (label, generator, mi) in enumerate(SCENARIOS):
        rng = np.random.default_rng([args.seed, scenario_id])
        name = f"{label}_mixed_mi_{mi}"
        for size, samples in iter_benchmark_samples(label, generator, mi, rng, args.repeats):
            save_sample_size(args.out, name, size, samples)
            del samples
