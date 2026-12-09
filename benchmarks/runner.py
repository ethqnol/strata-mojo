#!/usr/bin/env python3
"""Strata vs. Scikit-Learn Benchmarking Harness & Report Generator.

Mathematically rigorous benchmarking framework comparing Strata (Mojo/SIMD/LAPACK)
against scikit-learn / NumPy / SciPy (Python/Cython/C/BLAS) on identical shared
datasets and matched estimator configurations.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "benchmarks" / "sklearn"))

from bench_utils import (
    make_synthetic_blobs,
    make_synthetic_classification,
    make_synthetic_counts,
    make_synthetic_dense,
    make_synthetic_regression,
    make_synthetic_sparse,
    make_synthetic_sparse_counts,
    make_synthetic_vector,
    save_csr_f64,
    save_matrix_f64,
    save_vector_f64,
    save_vector_i32,
)

# Suite definitions: (param1, param2, warmups, iters)
SUITES = {
    "linear": {
        "name": "Linear Models",
        "mojo": "benchmarks/mojo/bench_linear_models.mojo",
        "sklearn": "benchmarks/sklearn/bench_linear_models.py",
        "scale_params": {
            "quick": (2000, 10, 2, 5),
            "small": (10000, 20, 2, 5),
            "medium": (50000, 30, 2, 5),
            "large": (200000, 50, 3, 5),
        },
    },
    "trees": {
        "name": "Trees & Ensembles",
        "mojo": "benchmarks/mojo/bench_trees_ensembles.mojo",
        "sklearn": "benchmarks/sklearn/bench_trees_ensembles.py",
        "scale_params": {
            "quick": (2000, 10, 2, 5),
            "small": (10000, 15, 1, 3),
            "medium": (30000, 20, 2, 3),
            "large": (100000, 30, 2, 3),
        },
    },
    "clustering": {
        "name": "Clustering & Decomposition",
        "mojo": "benchmarks/mojo/bench_clustering.mojo",
        "sklearn": "benchmarks/sklearn/bench_clustering.py",
        "scale_params": {
            "quick": (2000, 10, 2, 5),
            "small": (10000, 20, 1, 3),
            "medium": (50000, 30, 2, 4),
            "large": (150000, 40, 2, 4),
        },
    },
    "neighbors": {
        "name": "Nearest Neighbors",
        "mojo": "benchmarks/mojo/bench_neighbors.mojo",
        "sklearn": "benchmarks/sklearn/bench_neighbors.py",
        "scale_params": {
            "quick": (2000, 10, 2, 5),
            "small": (5000, 15, 1, 3),
            "medium": (20000, 20, 1, 3),
            "large": (50000, 30, 2, 3),
        },
    },
    "preprocessing": {
        "name": "Preprocessing & Scalers",
        "mojo": "benchmarks/mojo/bench_preprocessing.mojo",
        "sklearn": "benchmarks/sklearn/bench_preprocessing.py",
        "scale_params": {
            "quick": (5000, 10, 2, 5),
            "small": (50000, 30, 2, 5),
            "medium": (200000, 40, 2, 5),
            "large": (1000000, 50, 3, 5),
        },
    },
    "linalg": {
        "name": "Linear Algebra & Kernels",
        "mojo": "benchmarks/mojo/bench_linalg_kernels.mojo",
        "sklearn": "benchmarks/sklearn/bench_linalg_kernels.py",
        "scale_params": {
            "quick": (256, 10000, 2, 5),
            "small": (512, 50000, 2, 5),
            "medium": (1024, 150000, 2, 5),
            "large": (2048, 500000, 3, 5),
        },
    },
    "naive_bayes": {
        "name": "Naive Bayes Classifiers",
        "mojo": "benchmarks/mojo/bench_naive_bayes.mojo",
        "sklearn": "benchmarks/sklearn/bench_naive_bayes.py",
        "scale_params": {
            "quick": (2000, 15, 2, 5),
            "small": (20000, 30, 2, 5),
            "medium": (100000, 50, 2, 5),
            "large": (500000, 100, 3, 5),
        },
    },
}

# ANSI Color Codes
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def format_ms(val_ms: float) -> str:
    if val_ms < 0.001:
        return f"{val_ms * 1000000.0:.1f} ns"
    elif val_ms < 1.0:
        return f"{val_ms * 1000.0:.1f} µs"
    elif val_ms < 1000.0:
        return f"{val_ms:.2f} ms"
    else:
        return f"{val_ms / 1000.0:.2f} s"


def format_speedup(speedup: float) -> str:
    if speedup >= 1.5:
        return f"{GREEN}{BOLD}{speedup:.2f}x faster{RESET}"
    elif speedup >= 1.05:
        return f"{GREEN}{speedup:.2f}x faster{RESET}"
    elif speedup >= 0.95:
        return f"{YELLOW}≈ parity ({speedup:.2f}x){RESET}"
    else:
        return f"{RED}{speedup:.2f}x (slower){RESET}"


def prepare_suite_datasets(suite_key: str, samples: int, features: int, data_dir: Path):
    if suite_key in ("linear", "trees"):
        reg_X, reg_y = make_synthetic_regression(samples, features, seed=42)
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=2, seed=42)
        save_matrix_f64(data_dir / "reg_X.f64", reg_X)
        save_vector_f64(data_dir / "reg_y.f64", reg_y)
        save_matrix_f64(data_dir / "clf_X.f64", clf_X)
        save_vector_i32(data_dir / "clf_y.i32", clf_y)
    elif suite_key == "clustering":
        blobs_k8 = make_synthetic_blobs(samples, features, n_clusters=8, seed=42)
        blobs_k5 = make_synthetic_blobs(samples, features, n_clusters=5, seed=43)
        n_dbscan = min(samples, 5000)
        dbscan_X = make_synthetic_blobs(n_dbscan, features, n_clusters=5, seed=44)
        svd_csr = make_synthetic_sparse(
            samples, features, nnz_per_row=min(10, features), seed=45
        )
        save_matrix_f64(data_dir / "blobs_k8_X.f64", blobs_k8)
        save_matrix_f64(data_dir / "blobs_k5_X.f64", blobs_k5)
        save_matrix_f64(data_dir / "dbscan_X.f64", dbscan_X)
        save_csr_f64(data_dir / "svd_X.csr", svd_csr)
    elif suite_key == "neighbors":
        blobs_X = make_synthetic_blobs(samples, features, n_clusters=5, seed=42)
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=2, seed=42)
        reg_X, reg_y = make_synthetic_regression(samples, features, seed=42)
        save_matrix_f64(data_dir / "blobs_X.f64", blobs_X)
        save_matrix_f64(data_dir / "clf_X.f64", clf_X)
        save_vector_i32(data_dir / "clf_y.i32", clf_y)
        save_matrix_f64(data_dir / "reg_X.f64", reg_X)
        save_vector_f64(data_dir / "reg_y.f64", reg_y)
    elif suite_key == "preprocessing":
        blobs_X = make_synthetic_blobs(samples, features, n_clusters=5, seed=42)
        poly_X = make_synthetic_blobs(samples, min(features, 10), n_clusters=3, seed=43)
        save_matrix_f64(data_dir / "blobs_X.f64", blobs_X)
        save_matrix_f64(data_dir / "poly_X.f64", poly_X)
    elif suite_key == "linalg":
        gemm_size = samples
        dense_rows = features
        cols = 50
        sparse_dim = 10000
        spmm_dim = min(sparse_dim, 2000)

        save_matrix_f64(data_dir / "gemm_A.f64", make_synthetic_dense(gemm_size, gemm_size, seed=42))
        save_matrix_f64(data_dir / "gemm_B.f64", make_synthetic_dense(gemm_size, gemm_size, seed=43))
        save_matrix_f64(data_dir / "dot_A.f64", make_synthetic_dense(dense_rows, cols, seed=44))
        save_vector_f64(data_dir / "dot_x.f64", make_synthetic_vector(cols, seed=45))
        save_csr_f64(data_dir / "spmv_A.csr", make_synthetic_sparse(sparse_dim, sparse_dim, nnz_per_row=20, seed=46))
        save_vector_f64(data_dir / "spmv_x.f64", make_synthetic_vector(sparse_dim, seed=47))
        save_csr_f64(data_dir / "spmm_A.csr", make_synthetic_sparse(spmm_dim, spmm_dim, nnz_per_row=20, seed=48))
        save_matrix_f64(data_dir / "spmm_B.f64", make_synthetic_dense(spmm_dim, 64, seed=49))
        save_csr_f64(data_dir / "spgemm_A.csr", make_synthetic_sparse(spmm_dim, spmm_dim, nnz_per_row=10, seed=50))
        save_csr_f64(data_dir / "spgemm_B.csr", make_synthetic_sparse(spmm_dim, spmm_dim, nnz_per_row=10, seed=51))
    elif suite_key == "naive_bayes":
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=3, seed=42)
        cnt_X, cnt_y = make_synthetic_counts(samples, features, n_classes=3, seed=42)
        nnz = max(2, features // 4)
        cnt_csr_X, cnt_csr_y = make_synthetic_sparse_counts(
            samples, features, n_classes=3, nnz_per_row=nnz, seed=42
        )
        save_matrix_f64(data_dir / "clf_X.f64", clf_X)
        save_vector_i32(data_dir / "clf_y.i32", clf_y)
        save_matrix_f64(data_dir / "cnt_X.f64", cnt_X)
        save_vector_i32(data_dir / "cnt_y.i32", cnt_y)
        save_csr_f64(data_dir / "cnt_csr_X.csr", cnt_csr_X)
        save_vector_i32(data_dir / "cnt_csr_y.i32", cnt_csr_y)


def run_command(cmd, env):
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        print(f"{RED}Error running command: {' '.join(cmd)}{RESET}", file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        return None

    results = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                results.append(json.loads(line))
            except Exception as exc:
                print(f"{RED}Failed to parse JSON line: {line} ({exc}){RESET}", file=sys.stderr)
                return None
    if not results:
        print(f"{RED}Command produced no benchmark JSON output: {' '.join(cmd)}{RESET}", file=sys.stderr)
        return None
    return results


def run_benchmark_suite(suite_key, scale, env, pixi_prefix):
    suite_info = SUITES[suite_key]
    params = suite_info["scale_params"][scale]
    samples, features, warmups, iters = params

    mojo_script = suite_info["mojo"]
    sklearn_script = suite_info["sklearn"]

    print(
        f"\n{BOLD}{CYAN}▶ Running {suite_info['name']} Suite "
        f"({scale.upper()}: {samples:,} x {features}, warmups={warmups}, iters={iters})...{RESET}"
    )

    with tempfile.TemporaryDirectory(prefix=f"strata_bench_{suite_key}_") as tmp_dir:
        data_dir = Path(tmp_dir)
        prepare_suite_datasets(suite_key, samples, features, data_dir)

        mojo_cmd = [
            "mojo",
            "run",
            "-I",
            ".",
            "-Xlinker",
            f"-L{pixi_prefix}/lib",
            "-Xlinker",
            "-llapack",
            "-Xlinker",
            "-lblas",
            mojo_script,
            str(samples),
            str(features),
            str(warmups),
            str(iters),
            str(data_dir),
        ]

        sklearn_cmd = [
            sys.executable,
            sklearn_script,
            str(samples),
            str(features),
            str(warmups),
            str(iters),
            str(data_dir),
        ]

        mojo_results = run_command(mojo_cmd, env)
        if mojo_results is None:
            return None

        sklearn_results = run_command(sklearn_cmd, env)
        if sklearn_results is None:
            return None

    merged = []
    mojo_map = {(r["benchmark"], r["phase"]): r for r in mojo_results}
    sklearn_map = {(r["benchmark"], r["phase"]): r for r in sklearn_results}

    missing_keys = set(mojo_map.keys()) ^ set(sklearn_map.keys())
    if missing_keys:
        print(f"{RED}Mismatched benchmark keys in suite '{suite_key}': {sorted(missing_keys)}{RESET}", file=sys.stderr)
        return None

    for k in mojo_map.keys():
        m = mojo_map[k]
        s = sklearn_map[k]
        speedup = s["median_ms"] / m["median_ms"] if m["median_ms"] > 0 else 0.0
        s_metric = float(s.get("metric_val", 0.0))
        m_metric = float(m.get("metric_val", 0.0))
        metric_diff = abs(m_metric - s_metric)
        rel_diff = metric_diff / max(1.0, abs(s_metric))
        merged.append({
            "suite": suite_key,
            "benchmark": k[0],
            "phase": k[1],
            "samples": m["samples"],
            "features": m["features"],
            "strata_median_ms": m["median_ms"],
            "strata_min_ms": m["min_ms"],
            "strata_max_ms": m["max_ms"],
            "strata_std_ms": m["std_ms"],
            "strata_throughput": m["throughput_samples_per_sec"],
            "sklearn_median_ms": s["median_ms"],
            "sklearn_min_ms": s["min_ms"],
            "sklearn_max_ms": s["max_ms"],
            "sklearn_std_ms": s["std_ms"],
            "sklearn_throughput": s["throughput_samples_per_sec"],
            "speedup": speedup,
            "metric_name": m.get("metric_name", "none"),
            "strata_metric": m_metric,
            "sklearn_metric": s_metric,
            "metric_diff": metric_diff,
            "metric_rel_diff": rel_diff,
        })

    return merged


def format_parity_cell(r) -> str:
    m_name = r["metric_name"]
    if m_name == "none":
        return "—"
    if r["metric_rel_diff"] < 1e-5:
        return f"{m_name}: {r['strata_metric']:.4f} (Exact)"
    return (
        f"{m_name}: {r['strata_metric']:.4f} vs {r['sklearn_metric']:.4f}"
        f" (Δ={r['metric_diff']:.1e})"
    )


def render_table(results):
    if not results:
        print("No results collected.")
        return

    header = f"{'Benchmark':<30} | {'Phase':<10} | {'Strata (Mojo)':<14} | {'Scikit-Learn':<14} | {'Speedup':<22} | {'Parity (Metric)'}"
    divider = "-" * 120
    print(divider)
    print(f"{BOLD}{header}{RESET}")
    print(divider)

    for r in results:
        bench_label = f"{r['benchmark']}"
        phase_label = f"{r['phase']}"
        strata_time = format_ms(r["strata_median_ms"])
        sklearn_time = format_ms(r["sklearn_median_ms"])
        speedup_str = format_speedup(r["speedup"])
        metric_str = format_parity_cell(r)

        print(f"{bench_label:<30} | {phase_label:<10} | {strata_time:<14} | {sklearn_time:<14} | {speedup_str:<31} | {metric_str}")
    print(divider)


def generate_markdown_report(all_results, output_path, scale, threads):
    lines = []
    lines.append("# Strata vs. Scikit-Learn Benchmark Suite")
    lines.append("")
    lines.append(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append(f"**Workload Scale**: `{scale.upper()}`  ")
    lines.append(f"**Threads**: {threads} (BLAS / OpenMP baseline)  ")
    lines.append(
        "**Methodology**: Identical shared binary datasets generated once per suite, "
        "matched hyperparameters and solver choices, dedicated warmup iterations, "
        "nanosecond monotonic timing (`perf_counter_ns`), median execution time across iterations, "
        "and real output parity checks (accuracy, $R^2$, inertia, explained variance, mean neighbor distance, or Frobenius/L2 norm)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    speedups = [r["speedup"] for r in all_results]
    faster_count = sum(1 for s in speedups if s >= 1.05)
    parity_count = sum(1 for s in speedups if 0.95 <= s < 1.05)
    slower_count = sum(1 for s in speedups if s < 0.95)
    geomean_speedup = 1.0
    for s in speedups:
        geomean_speedup *= s ** (1.0 / len(speedups))

    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- **Total Benchmarks Evaluated**: {len(all_results)}")
    lines.append(f"- **Overall Geometric Mean Speedup**: **{geomean_speedup:.2f}x**")
    lines.append(f"- **Strata Faster (≥ 1.05x)**: **{faster_count}** ({faster_count/len(all_results)*100:.1f}%)")
    lines.append(f"- **Equivalent / Parity (0.95x - 1.05x)**: **{parity_count}**")
    lines.append(f"- **Scikit-Learn Faster (< 0.95x)**: **{slower_count}**")
    lines.append("")

    fit_items = [r for r in all_results if r["phase"] == "fit"]
    inference_items = [r for r in all_results if r["phase"] in ("predict", "transform", "kneighbors")]
    kernel_items = [r for r in all_results if r["phase"] in ("matmul", "matvec")]

    def render_section(title, items):
        lines.append(f"## {title}")
        lines.append("")
        if not items:
            lines.append("*No benchmarks in this category.*")
            lines.append("")
            return

        cat_speedups = [r["speedup"] for r in items]
        cat_geomean = 1.0
        for s in cat_speedups:
            cat_geomean *= s ** (1.0 / len(cat_speedups))
        cat_faster = sum(1 for s in cat_speedups if s >= 1.05)

        lines.append(
            f"> **Category Summary**: Geometric Mean Speedup = **{cat_geomean:.2f}x** "
            f"({cat_faster}/{len(items)} benchmarks faster in Strata)"
        )
        lines.append("")
        lines.append("| Estimator / Component | Phase | Workload (N x D) | Strata Median | Scikit-Learn Median | Speedup | Throughput (Strata) | Parity / Quality Metric |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")

        for r in items:
            b_name = f"`{r['benchmark']}`"
            p_name = f"`{r['phase']}`"
            shape = f"{r['samples']:,} x {r['features']}"
            strata_time = format_ms(r["strata_median_ms"])
            sklearn_time = format_ms(r["sklearn_median_ms"])
            if r["speedup"] >= 1.05:
                speedup_val = f"**{r['speedup']:.2f}x**"
            elif r["speedup"] >= 0.95:
                speedup_val = f"{r['speedup']:.2f}x (parity)"
            else:
                speedup_val = f"{r['speedup']:.2f}x"

            tput = f"{r['strata_throughput']:,.0f} samples/s"
            parity = format_parity_cell(r)

            lines.append(f"| {b_name} | {p_name} | {shape} | {strata_time} | {sklearn_time} | {speedup_val} | {tput} | {parity} |")
        lines.append("")

    render_section("1. Model Training & Fitting Performance (`fit`)", fit_items)
    render_section("2. Model Inference & Transformation Throughput (`predict`, `transform`, `query`)", inference_items)
    render_section("3. Low-Level Linear Algebra & Sparse Kernels (`gemm`, `spmv`, `spmm`)", kernel_items)

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n{GREEN}✔ Markdown benchmark report written to {output_path}{RESET}")


def main():
    parser = argparse.ArgumentParser(description="Strata vs Scikit-Learn Benchmark Runner")
    parser.add_argument(
        "--suite",
        choices=["all", "linear", "trees", "clustering", "neighbors", "preprocessing", "linalg", "naive_bayes"],
        default="all",
        help="Benchmark suite to execute (default: all)",
    )
    parser.add_argument(
        "--scale",
        choices=["quick", "small", "medium", "large"],
        default="small",
        help="Workload scale profile (default: small)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of threads for BLAS / OpenMP baseline (default: 1)",
    )
    parser.add_argument(
        "--output-json",
        default="benchmarks/results/benchmark_data.json",
        help="Path to output raw JSON results",
    )
    parser.add_argument(
        "--output-md",
        default="benchmarks/results/BENCHMARK_REPORT.md",
        help="Path to output markdown report",
    )

    args = parser.parse_args()

    env = os.environ.copy()
    default_prefix = str(ROOT_DIR / ".pixi" / "envs" / "bench")
    if not Path(default_prefix).exists():
        default_prefix = str(ROOT_DIR / ".pixi" / "envs" / "default")
    pixi_prefix = env.get("CONDA_PREFIX", default_prefix)
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.threads)
    env["NUMEXPR_NUM_THREADS"] = str(args.threads)

    suites_to_run = list(SUITES.keys()) if args.suite == "all" else [args.suite]

    print(f"{BOLD}========================================================================{RESET}")
    print(f"{BOLD}           Strata vs. Scikit-Learn High-Performance Benchmark Suite     {RESET}")
    print(f"{BOLD}========================================================================{RESET}")
    print(f"• Scale: {BOLD}{args.scale.upper()}{RESET}")
    print(f"• Thread Baseline: {BOLD}{args.threads} thread(s){RESET}")
    print(f"• Pixi Prefix: {DIM}{pixi_prefix}{RESET}")

    all_results = []
    failed_suites = []
    for s_key in suites_to_run:
        suite_results = run_benchmark_suite(s_key, args.scale, env, pixi_prefix)
        if suite_results is None:
            failed_suites.append(s_key)
            continue
        render_table(suite_results)
        all_results.extend(suite_results)

    if failed_suites or not all_results:
        print(
            f"\n{RED}✖ Benchmark run aborted: failed suites = {failed_suites}. "
            f"Existing report files were NOT overwritten.{RESET}",
            file=sys.stderr,
        )
        sys.exit(1)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{GREEN}✔ Raw JSON saved to {args.output_json}{RESET}")

    generate_markdown_report(all_results, args.output_md, args.scale, args.threads)


if __name__ == "__main__":
    main()
