"""Command-line entry point: run all experiments, write figures and a summary.

Usage::

    python -m ucb_vs_linucb [--seeds 20] [--rounds 5000] [--data-dir data]
                            [--output-dir .] [--skip-movielens] [--no-figures]
                            [--save-arrays] [--quiet]

Figures go to ``<output-dir>/figures/`` and the summary to
``<output-dir>/results/summary.json``. Matplotlib stamps a creation date into
each PDF; set ``SOURCE_DATE_EPOCH=0`` for byte-reproducible files.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence

import matplotlib

from .experiments import (
    final_value_stats,
    results_to_arrays,
    run_contextual_experiment,
    run_movielens_experiment,
    run_noncontextual_experiment,
)
from .movielens import load_movielens, positive_rate_by_arm
from .simulation import make_synthetic_problem

N_ARMS = 20
DIM = 30
PROBLEM_SEED = 42
MOVIELENS_TOP_K = 20


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ucb_vs_linucb", description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=20, help="number of seeds (0..seeds-1), default 20")
    parser.add_argument("--rounds", type=int, default=5000, help="rounds per synthetic run, default 5000")
    parser.add_argument("--data-dir", default="data", help="directory with MovieLens 1M ratings.dat and users.dat")
    parser.add_argument("--output-dir", default=".", help="where figures/ and results/ are written, default .")
    parser.add_argument("--skip-movielens", action="store_true", help="run only the synthetic experiments")
    parser.add_argument("--no-figures", action="store_true", help="do not draw figures (no LaTeX needed)")
    parser.add_argument("--save-arrays", action="store_true", help="also write all curves to results/results.npz")
    parser.add_argument("--quiet", action="store_true", help="no progress bars")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    args = _parse_args(argv)
    progress = not args.quiet
    fig_dir = os.path.join(args.output_dir, "figures")
    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    draw = not args.no_figures
    if draw:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from . import plotting

        os.makedirs(fig_dir, exist_ok=True)
        plotting.init_style()

        def save(plot_function, *plot_args, filename, **plot_kwargs):
            path = os.path.join(fig_dir, filename)
            plt.close(plot_function(*plot_args, filename=path, show=False, **plot_kwargs))
            print(f"wrote {path}")

    start = time.perf_counter()
    problem = make_synthetic_problem(n_arms=N_ARMS, dim=DIM, seed=PROBLEM_SEED)

    print(f"Non-contextual synthetic experiment ({args.seeds} seeds x {args.rounds} rounds)")
    results_noncontextual = run_noncontextual_experiment(problem, args.seeds, args.rounds, progress=progress)
    print(f"Contextual synthetic experiment ({args.seeds} seeds x {args.rounds} rounds)")
    results_contextual, beta_histories = run_contextual_experiment(problem, args.seeds, args.rounds,
                                                                   progress=progress)
    if draw:
        save(plotting.plot_results, results_noncontextual, "Regret on Non-Contextual Data", "$R_n$",
             filename="exp_no_context.pdf")
        save(plotting.plot_results, results_contextual, "Regret on Contextual Data", "$R_n$",
             filename="exp_context.pdf")
        save(plotting.plot_combined_results, results_noncontextual, results_contextual,
             "Non-Contextual", "Contextual", r"$R_n$", filename="exp_combined.pdf", ylim=(0.0, 1500))
        save(plotting.plot_beta_t, beta_histories[0], filename="beta_t_plot.pdf")

    summary = {
        "config": {
            "seeds": args.seeds,
            "rounds": args.rounds,
            "n_arms": N_ARMS,
            "dim": DIM,
            "problem_seed": PROBLEM_SEED,
            "best_arm": int(problem.best_arm),
        },
        "noncontextual": {
            "metric": "cumulative regret after the last round; mean and std over seeds",
            **final_value_stats(results_noncontextual),
        },
        "contextual": {
            "metric": "cumulative regret after the last round; mean and std over seeds",
            **final_value_stats(results_contextual),
        },
        "beta_t_seed0": {
            "first": float(beta_histories[0][0]),
            "last": float(beta_histories[0][-1]),
        },
    }

    results_movielens = None
    if not args.skip_movielens:
        df, feature_cols = load_movielens(args.data_dir, top_k=MOVIELENS_TOP_K)
        print(f"MovieLens 1M offline replay ({args.seeds} seeds, {len(df)} logged ratings)")
        results_movielens = run_movielens_experiment(df, feature_cols, args.seeds, n_arms=MOVIELENS_TOP_K,
                                                     progress=progress)
        if draw:
            save(plotting.plot_results, results_movielens, "MovieLens 1M Offline Replay Evaluation",
                 "Cumulative Average Reward", filename="exp_movielens.pdf",
                 xlabel="Retained interactions $m$", ylim=(0.65, 0.95))
            save(plotting.plot_movie_baselines, df, filename="fig_3_movie_baselines.pdf")

        per_arm = positive_rate_by_arm(df)
        movielens = {
            "metric": "cumulative average reward over the retained events after the last event; "
                      "mean and std over seeds",
            **final_value_stats(results_movielens),
        }
        for algorithm, runs in results_movielens.items():
            lengths = [len(run) for run in runs]
            movielens[algorithm]["retained_events"] = {
                "mean": float(sum(lengths) / len(lengths)), "min": min(lengths), "max": max(lengths)}
        movielens["data"] = {
            "logged_ratings": int(len(df)),
            "features": len(feature_cols),
            "global_positive_rate": float(df["Reward"].mean()),
            "best_movie_positive_rate": float(per_arm["mean"].max()),
            "worst_movie_positive_rate": float(per_arm["mean"].min()),
            "ratings_per_movie": {"min": int(per_arm["count"].min()), "max": int(per_arm["count"].max())},
        }
        summary["movielens"] = movielens

    summary["runtime_seconds"] = round(time.perf_counter() - start, 1)

    summary_path = os.path.join(results_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"wrote {summary_path}")

    if args.save_arrays:
        import numpy as np

        arrays_path = os.path.join(results_dir, "results.npz")
        np.savez(arrays_path, **results_to_arrays(problem, results_noncontextual, results_contextual,
                                                  beta_histories, results_movielens))
        print(f"wrote {arrays_path}")
    return summary


if __name__ == "__main__":
    main()
