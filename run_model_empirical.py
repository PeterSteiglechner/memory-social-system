"""CI model with the real control answers as private beliefs (MH has no belief input -> CI only)."""
#%%
import numpy as np
import pandas as pd
import model
from utils import ANSWERS_CSV, memory_sizes, robust_sigma, sim_path

TASKS, N_SEEDS = [10132, 10130], 1000

if __name__ == "__main__":
    answers = pd.read_csv(ANSWERS_CSV)
    for tid in TASKS:
        ctrl = answers[(answers.task_id == tid) & (answers.cond == "Control")]
        beliefs = ctrl["answer_clean"].dropna().to_numpy(float)
        T, n = float(ctrl["correct_answer_clean"].iloc[0]), len(beliefs)
        sigma = robust_sigma(beliefs)        # FIX: same sigma as the empirical errors (was np.std of the resample)
        print(f"task {tid}: n={n}, truth={T:.2f}, median={np.median(beliefs):.2f}, sigma={sigma:.2f}")
        for kind in ("examples", "grid"):
            rng = np.random.default_rng(0)
            B = model.draw_beliefs(rng, N_SEEDS, n, empirical=beliefs)
            u = rng.random((N_SEEDS, n))
            out = model.run_grid(B, u, T, sigma, memory_sizes(n, kind), model.default_params(kind))
            out.to_csv(sim_path("ci", kind, n, task_id=tid), index=False)
            print(sim_path("ci", kind, n, task_id=tid))
            
    