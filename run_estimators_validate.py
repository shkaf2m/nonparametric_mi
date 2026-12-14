import sys
from pathlib import Path
from mutinfo.estimators.knn import KSG, WKL
from sklearn.cross_decomposition import CCA
from estimators import KL
import scipy.stats as sps
import pickle
import tqdm
import numpy as np
import pandas as pd
import argparse

import os
from joblib import Parallel, delayed, parallel_config

import warnings
warnings.filterwarnings("ignore")

def estimate_cca_normal(X, Y):
    cca = CCA(
        n_components=min(
            X.shape[1],
            Y.shape[1],
            X.shape[0] - 1
        )
    )

    X_c, Y_c = cca.fit_transform(X, Y)

    rho = np.array([
        np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
        for i in range(cca.n_components)
    ])

    rho_squared = np.clip(rho ** 2, 0, 1 - 1e-10)

    return -0.5 * np.log1p(-rho_squared).sum()

def process_sample(sample, sample_size, sample_id, is_normal_sample):

    estimators = {
        "KSG": KSG(k_neighbors=1),
        "KL": KL(
            k_neighbors=1, tree_kwargs={}
        )
    }

    if is_normal_sample:
        estimators["CCA"] = estimate_cca_normal
    
    results = []

    for name, estimator in estimators.items():
        results.append({
            "estimator": name,
            "sample_size": sample_size,
            "sample_id": sample_id,
            "label": sample["label"],
            "true_mi": sample["MI"],
            "score": float(estimator(sample["X"], sample["Y"])),
        })

    return results

def run_on_benchmark(benchmark_path, out_dir, n_jobs=-1):
    if not benchmark_path.name.startswith("quadratic_gamma_mixed"):
        return
    
    print(benchmark_path.name)
    with benchmark_path.open("rb") as f:
        benchmark = pickle.load(f)
    
    is_normal = benchmark_path.name.startswith("normal")

    results = []

    with parallel_config(
        backend="loky",
        inner_max_num_threads=1
    ):
        with Parallel(
            n_jobs=n_jobs,
            return_as="generator_unordered"
        ) as parallel:
            for sample_size, samples in sorted(benchmark.items()):

                desc = f"{benchmark_path.stem}, N={sample_size}"

                tasks = parallel(
                    delayed(process_sample)(
                        sample,
                        sample_size,
                        sample_id,
                        is_normal
                    )
                    for sample_id, sample in enumerate(samples)
                )
                for sample_results in tqdm.tqdm(
                    tasks,
                    total=len(samples),
                    desc=desc
                ):
                    results.extend(sample_results)

    scores = pd.DataFrame(results).sort_values(
        ["sample_size", "sample_id", "estimator"]
    )

    scores.to_csv(
        out_dir / f"{benchmark_path.stem}_results.csv",
        index=False
    )

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Сгенерировать и сохранить бенчмарк")
    ap.add_argument("--benchmarks", required=True, help="папка с бенчмарками", type=Path)
    ap.add_argument("--out", required=True, help="директория для результатов", type=Path)
    ap.add_argument("--n-jobs", type=int, default=-1, help="Количество процессов (-1 — все доступные CPU)")
    args = ap.parse_args()

    paths = sorted(args.benchmarks.glob("*.pkl"))
    if args.benchmarks.is_file() and args.benchmarks.suffix == ".pkl":
        paths = [args.benchmarks]
    if not paths:
        parser.error(f"Не найдены бенчмарки .pkl: {args.benchmarks}")

    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        run_on_benchmark(path, args.out, n_jobs=args.n_jobs)