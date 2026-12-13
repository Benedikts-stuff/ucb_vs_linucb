<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="UCB vs. LinUCB — Context-free vs. contextual bandits on synthetic and real data" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/NumPy-2.1-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy 2.1">
  <img src="https://img.shields.io/badge/pandas-2.2-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas 2.2">
  <img src="https://img.shields.io/badge/Jupyter-notebook-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter notebook">
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License MIT">
</p>

<p align="center"><b>When does context pay off? A reproducible head-to-head of UCB and disjoint LinUCB on synthetic and MovieLens 1M bandit problems.</b></p>

Classic UCB ignores side information, while LinUCB fits a linear reward model per arm, which only helps if rewards really depend on the context. This repo runs both algorithms from scratch in NumPy on a synthetic task without context dependence, a synthetic task with linear contextual rewards (20 arms, 30-dimensional contexts, 20 seeds × 5000 rounds) and an offline replay on MovieLens 1M. With linear contextual rewards LinUCB ends at 0.56× the regret of UCB; without context dependence it falls far behind, and on MovieLens both end level at about 0.83 average reward.

<p align="center"><img src=".github/assets/regret-synthetic.png" alt="Cumulative regret of UCB and LinUCB over 5000 rounds: left without context dependence, where LinUCB's regret grows linearly; right with linear contextual rewards, where LinUCB stays below UCB" width="85%"></p>
<p align="center"><i>Cumulative regret, mean ± std over 20 seeds (20 arms, d = 30). Left: rewards independent of the context. Right: linear contextual rewards. The y-axis is capped at 1500; LinUCB reaches ≈1709 on the left at t = 5000.</i></p>

## Highlights

- **Three settings, one pipeline:** non-contextual synthetic, linear-contextual synthetic and an offline replay on 52,041 MovieLens 1M ratings of the 20 most-rated movies, run by `python -m ucb_vs_linucb` or the notebook.
- **From-scratch NumPy implementations** of UCB and disjoint LinUCB (ridge λ = 1, one design matrix per arm), plus the theoretical confidence radius β<sub>t</sub>, which is tracked over time.
- **Offline replay evaluation** (rejection sampling): a logged rating only counts when the policy picks the logged movie, with 30 binary user features (one-hot gender, age group and occupation) as context.
- **Deterministic and guarded:** fixed seeds; with the pinned environment the committed figures are reproduced pixel for pixel, and a golden-master test recorded from the original notebook code checks the synthetic curves bit for bit.
- **Paper-ready figures:** LaTeX-typeset PDFs in [`figures/`](figures/), numbers in [`results/summary.json`](results/summary.json).

## Quickstart

```bash
git clone https://github.com/Benedikts-stuff/ucb_vs_linucb.git
cd ucb_vs_linucb
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Quick check, needs neither the dataset nor LaTeX:

```bash
python -m unittest discover -s tests -v
python -m ucb_vs_linucb --seeds 3 --rounds 1000 --skip-movielens --no-figures --output-dir /tmp/ucb-smoke
```

Full reproduction: download `ml-1m.zip` from [grouplens.org/datasets/movielens/1m](https://grouplens.org/datasets/movielens/1m/), put `ratings.dat` and `users.dat` into `data/`, and have a LaTeX installation for the figures.

```bash
# 20 seeds x 5000 rounds: figures/*.pdf + results/summary.json (about 3 min)
python -m ucb_vs_linucb
# or run the same pipeline as a notebook
jupyter nbconvert --to notebook --execute experiment.ipynb --output /tmp/experiment-run.ipynb
```

Rerunning overwrites `figures/` and `results/summary.json`. Plots and numbers stay the same; only the PDF creation dates and `runtime_seconds` change. Pass `--output-dir <dir>` to write somewhere else and keep the committed files untouched. With `SOURCE_DATE_EPOCH=0` the PDFs are byte-identical from one rerun to the next, though not to the committed ones, which carry their original creation dates. The golden-master tests were recorded with Python 3.12, NumPy 2.1.0 and Apple Accelerate on macOS; other BLAS builds can differ in the last bits and flip a LinUCB decision.

## How it works

```mermaid
flowchart LR
  subgraph S["Synthetic (20 arms, d = 30)"]
    C["context x_t uniform on the unit sphere"] --> NC["non-contextual: fixed mean mu_a"]
    C --> CT["contextual: (x_t . theta_a + 1) / 2"]
  end
  subgraph M["MovieLens 1M"]
    D["ratings + user profiles"] --> P["top-20 movies = arms, 30 binary user features, reward = rating >= 4"]
    P --> R["replay: keep event only if policy picks the logged movie"]
  end
  NC --> A{"UCB / LinUCB"}
  CT --> A
  R --> A
  A --> O["cumulative regret / cumulative average reward"]
  O --> F["figures/*.pdf + results/summary.json"]
```

UCB pulls every arm once and then picks the largest `mean + sqrt(2 log(1/δ) / n)`, with δ = 1/T² on synthetic data and δ = 0.01 on MovieLens. LinUCB keeps `V_a = λI + Σ x xᵀ` and `b_a = Σ r x` per arm and picks the largest `xᵀ V_a⁻¹ b_a + α sqrt(xᵀ V_a⁻¹ x)`. Synthetic arm means are drawn from U(0.1, 0.8) with one arm raised to 0.95, the θ<sub>a</sub> are normalised Gaussian vectors (seed 42), and observed rewards carry N(0, 0.1²) noise. Each seed reseeds NumPy's global random state, and within a seed the algorithms run in a fixed order ([`ucb_vs_linucb/experiments.py`](ucb_vs_linucb/experiments.py)).

**Note on LinUCB's exploration weight:** arm selection uses the constant α = 1 in all experiments. The theoretical radius β<sub>t</sub> (5.13 at t = 1 to 37.10 at t = 5000 for seed 0, [`figures/beta_t_plot.pdf`](figures/beta_t_plot.pdf)) is computed and plotted for reference only; it does not enter the scores, so LinUCB's δ and S have no effect on the chosen arms or on any regret or reward curve; they only change the plotted β<sub>t</sub>.

## Results

Mean ± std over 20 seeds at the end of each run, from [`results/summary.json`](results/summary.json):

| Setting | Metric | UCB | LinUCB |
|---|---|---|---|
| Non-contextual synthetic | cumulative regret at t = 5000 | **893.3 ± 8.9** | 1709.0 ± 12.1 |
| Contextual synthetic | cumulative regret at t = 5000 | 838.7 ± 6.5 | **469.6 ± 21.3** |
| MovieLens 1M replay | cumulative average reward | 0.834 ± 0.007 | 0.832 ± 0.006 |

- **Linear contextual rewards:** LinUCB's regret is 0.56× that of UCB. UCB ignores the context, cannot follow the context-dependent best arm and its regret grows linearly.
- **No context dependence:** LinUCB's regret grows linearly. Most likely this is because the disjoint model has no intercept: the contexts have zero mean, so `xᵀθ` cannot represent a constant arm mean.
- **MovieLens replay:** both end at about 0.83, close to the global share of ratings ≥ 4 (0.807) and well below the best single movie (0.899, see [`figures/fig_3_movie_baselines.pdf`](figures/fig_3_movie_baselines.pdf)). The user features give no measurable gain here. About 2,600 of the 52,041 logged ratings are retained per run (2,573 for UCB, 2,626 for LinUCB on average). The logged movies were chosen by the users rather than uniformly at random, so the replay estimate is a proxy, not an unbiased estimate of online performance.

<p align="center"><img src=".github/assets/movielens-replay.png" alt="Cumulative average reward of UCB and LinUCB in the MovieLens 1M offline replay; both curves settle around 0.83" width="70%"></p>

## Project structure

```text
ucb_vs_linucb/
  bandits.py       UCB and disjoint LinUCB
  simulation.py    synthetic problems, synthetic runner, offline replay
  movielens.py     MovieLens 1M -> logged bandit dataset
  experiments.py   the three experiments (seeds, call order, hyperparameters)
  plotting.py      LaTeX-typeset figures
  cli.py           python -m ucb_vs_linucb
experiment.ipynb   the same pipeline as a notebook
figures/           paper figures (PDF); archive/ holds two earlier variants the code no longer produces
results/           summary.json of the full run
tests/             golden-master, unit, CLI and MovieLens regression tests
data/              MovieLens 1M (not included, see Quickstart)
```

## Background

A small study project from 2026 comparing a context-free and a contextual bandit algorithm on the same problems. The figures are typeset with LaTeX (Computer Modern) so they can go straight into a paper.

Uses the MovieLens 1M dataset by GroupLens Research ("The MovieLens Datasets: History and Context", ACM TiiS 5(4), 2015, [doi:10.1145/2827872](https://doi.org/10.1145/2827872)). The data is not redistributed here, and this project is not affiliated with or endorsed by GroupLens.

## License

Released under the MIT license — see [LICENSE](LICENSE).

<p align="center"><sub>Built by <a href="https://github.com/Benedikts-stuff">Benedikt Engel</a></sub></p>
