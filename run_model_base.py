"""Synthetic simulations.   python run_model_base.py [ci|mh]"""
import numpy as np
import model, model_mh
from utils import get_model, memory_sizes, sim_path

MODEL = get_model()
N, N_SEEDS = 127, 1000
mod = {"ci": model, "mh": model_mh}[MODEL]

if __name__ == "__main__":
    for kind in ("examples", "grid"):
        rng = np.random.default_rng(0)                 # same noise for both runs
        out = mod.run(rng, N, N_SEEDS, mod.default_params(kind), memory_sizes(N, kind))
        out.to_csv(sim_path(MODEL, kind, N), index=False)
        print(sim_path(MODEL, kind, N))