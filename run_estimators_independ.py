import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from mutinfo.estimators.knn import KSG, WKL
from kl_estimator import KL
from mutinfo.estimators.smi import SMI
from sklearn.cross_decomposition import CCA
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from joblib import Parallel, delayed, parallel_config

def estimate_cca_correlation(X, Y):
    n_components = min(X.shape[1], Y.shape[1], X.shape[0] - 1)
    cca = CCA(n_components=n_components)
    X_c, Y_c = cca.fit_transform(X, Y)

    rho = np.array([
        np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
        for i in range(cca.n_components)
    ])

    rho_squared = np.clip(rho ** 2, 0, 1 - 1e-12)
    return -0.5 * np.log1p(-rho_squared).sum()

def process_sample(sample, sample_size, sample_id, full_dims, n_projections, seed):
    sample_seed = np.random.SeedSequence(
        [seed, sample_size, sample_id]
    )
    np.random.seed(sample_seed.generate_state(4))

    estimators = {
        "KSG": SMI(
            KSG(k_neighbors=1, tree_kwargs={}),
            full_dims,
            n_projections
        ),
        "1-SMI": SMI(
            KSG(k_neighbors=1, tree_kwargs={}),
            1,
            n_projections
        ),
        "KL": KL(
            k_neighbors=1, tree_kwargs={}
        ),
        "CCA": estimate_cca_correlation
    }

    results = []

    for name, estimator in estimators.items():
        results.append({
            "estimator": name,
            "sample_size": sample_size,
            "sample_id": sample_id,
            "seed": sample.get("seed"),
            "dim_count": sample["dim_count"],
            "label": sample["label"],
            "true_mi": sample["MI"],
            "score": float(estimator(sample["X"], sample["Y"])),
        })

    return results

def run_on_benchmark(
    benchmark_path,
    out_dir,
    n_projections,
    n_jobs=-1,
    seed=0
):
    if (out_dir / f"{benchmark_path.stem}_results.csv").is_file():
        print(f"{benchmark_path} уже обработан")
        return

    print(f"Начал {benchmark_path}")
    with benchmark_path.open("rb") as f:
        benchmark = pickle.load(f)
    # В H.2 статьи KSG усредняется по полным вращениям, а 1-SMI — по проекциям.
    # RandomSlicing ограничивает размер проекции размерностью входа.
    full_dims = tuple(
        max(sample[key].shape[1] for samples in benchmark.values() for sample in samples)
        for key in ("X", "Y")
    )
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
                        full_dims,
                        n_projections,
                        seed
                    )
                    for sample_id, sample in enumerate(samples)
                )

                for sample_results in tqdm(
                    tasks,
                    total=len(samples),
                    desc=desc
                ):
                    results.extend(sample_results)



    scores = pd.DataFrame(results).sort_values(
        ["sample_size", "sample_id", "estimator"]
    )
    auc_rows = []
    # ROC-AUC по всем размерностям внутри одного файла, отдельно для каждого N.
    for (estimator, sample_size), group in scores.groupby(["estimator", "sample_size"]):
        labels = group["label"]
        auc_rows.append({
            "estimator": estimator,
            "sample_size": sample_size,
            "roc_auc": roc_auc_score(labels, group["score"]),
            "n_positive": int((labels == 1).sum()),
            "n_negative": int((labels == 0).sum()),
        })

    scores.to_csv(out_dir / f"{benchmark_path.stem}_results.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(out_dir / f"{benchmark_path.stem}_auc.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description="Оценить ROC-AUC на бенчмарках независимости")
    ap.add_argument("--benchmarks", type=Path,
                        help="директория с .pkl или путь к одному .pkl")
    ap.add_argument("--out", type=Path, required=True, help="директория для результатов")
    ap.add_argument("--n-projections", type=int, default=128,
                        help="число вращений KSG и проекций SMI (по умолчанию 128)")
    ap.add_argument("--seed", type=int, default=0, help="seed вращений и проекций")
    ap.add_argument("--n-jobs", type=int, default=-1, help="Количество процессов (-1 — все доступные CPU)")
    args = ap.parse_args()

    if args.n_projections < 1:
        ap.error("--n-projections должен быть положительным")
    if not 0 <= args.seed < 2**32:
        ap.error("--seed должен быть в диапазоне [0, 2**32)")

    paths = sorted(args.benchmarks.glob("*.pkl"))
    if args.benchmarks.is_file() and args.benchmarks.suffix == ".pkl":
        paths = [args.benchmarks]
    if not paths:
        ap.error(f"Не найдены бенчмарки .pkl: {args.benchmarks}")

    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        # mutinfo использует глобальный numpy.random для генерации проекций.
        np.random.seed(args.seed)
        run_on_benchmark(
            path,
            args.out,
            args.n_projections,
            n_jobs=args.n_jobs,
            seed=args.seed
        )

if __name__ == "__main__":
    main()
