# Less is more? Memory length in sequential estimation

How does the number of previous estimates a rater sees (memory length k) affect
individual and crowd accuracy? We simulate a Copy & Integrate model and compare
it with the data of Simoiu et al. (2019): Control (k=0), Most recent (k=3) and
Consensus (k = all previous).

## Model: Copy & Integrate (after Kontalexi et al.)
Rater n sees x_n, the median of the last k estimates, and has a private belief p_n:

    y_n = x_n                            with probability c
    y_n = alpha*x_n + (1 - alpha)*p_n    otherwise

Errors are normalised by the robust SD of private beliefs:
- individual error: median |y_n - T|
- crowd error: |x_{N+1} - T| (for k=0, |median(y) - T|)

### Alternative: expertise model (Mayer & Heck)
Copying depends on how close the signal is to the truth (base rate C), and
expertise E controls reliance on the signal and dispersion. It is a secondary
analysis: see `model_mh.py` and `data_fit_mh.py`.

## Requirements
Python >= 3.12 (nested quotes in f-strings).

    pip install numpy pandas scipy matplotlib seaborn tabulate jinja2

## Data
Put `answers.csv`, `tasks.csv`, `domains.csv` and `users.csv` from Simoiu et al.
in the raw data folder (`RAW_DIR` in `utils.py`).

## Pipeline
Run in this order:

    python data_clean.py                  # clean answers, build social signals
    python data_fit.py                    # errors and c/alpha fits (see note)
    python run_model_base.py ci           # synthetic simulations
    python run_model_empirical.py         # simulations with control answers as beliefs
    python vis_single_chain.py
    python vis_model_sims.py ci
    python vis_model_data_comparison.py ci
    python vis_sanitychecks_fit.py ci     # audit, copy tolerance, recovery

Note: set `run = True` in `data_fit.py` on the first run and after any change to
cleaning or fitting. With `run = False` it loads cached fits.

Optional expertise model:

    python data_fit_mh.py
    python run_model_base.py mh

`vis_model_data_comparison.py` currently supports `ci` only.

## Files
| File | Purpose |
|---|---|
| `utils.py` | paths, constants, error metrics, plot settings |
| `data_clean.py` | year and log transforms, plausibility bounds, cues |
| `data_fit.py` | empirical errors, copy audit, c and alpha fits |
| `model.py`, `model_mh.py` | simulation models |
| `run_model_*.py` | simulation runs |
| `vis_*.py` | figures and diagnostics |

## Manuscript outputs
| Output | Script |
|---|---|
| `typicalChain.png` | `vis_single_chain.py` |
| `grid_results_N127_CI.png` | `vis_model_sims.py` |
| `grid_results_CI_tasks10132-10130.png` | `vis_model_sims.py` |
| `phase_CI_3v127_withSimoiuFits_crowd_diff.png` | `vis_model_data_comparison.py` |
| parameter table, two-task error table | `data_fit.py` |

## Fitting defaults (`data_fit.py`)
- Rows more than 10 robust SDs from the control median are dropped
  (control answers, signals and responses).
- Copy: |y - x| <= 0.001 control SD, median cue only.
- A task needs >= 20 control and >= 100 social-condition answers;
  alpha needs >= 20 non-copiers.
- alpha lies in [0, 0.98] and minimises the Wasserstein-1 distance between
  inferred and control beliefs.