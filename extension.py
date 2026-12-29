"""Extension: how does the PINN perform with fewer training flights?

    python extension.py            # 5 seeds
    python extension.py --quick    # 1 seed

For each of 5 folds, 7 flights are kept for testing. The model is trained on
5, 10, 20 or 28 of the other flights. Smaller sets are subsets of larger ones.

Two models are compared: the PINN, and the same network without the physics
loss (lam_phys = 0). Everything else is equal: start weights, flights, order
and number of training steps, and random draws of the test embeddings.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import torch

from climb_pinn import plots
from climb_pinn.config import Config
from climb_pinn.data import load_flights
from climb_pinn.train import Batch, HybridPINN
from run_all import CSV, OUT, ROOT, metrics

SIZES = (5, 10, 20, 28)
FOLDS = 5
EPOCHS = 100             # selected in epoch_study.py for a full training set
DRAWS = 10               # embedding draws per test flight; errors are averaged
MODELS = {"PINN": 0.75, "No physics loss": 0.0}


def split(seed: int, fold: int, n_train: int, n_flights: int = 35):
    """Test ids of one fold, and n_train training ids (nested over n_train)."""
    order = np.random.default_rng(seed).permutation(n_flights)
    test = np.array_split(order, FOLDS)[fold]
    rest = np.setdiff1d(order, test)
    return test, np.random.default_rng([seed, fold]).permutation(rest)[:n_train]


def run(job) -> list[dict]:
    """Train one model and test it on the unseen flights of its fold."""
    seed, fold, n_train, model_name, budget = job
    # "steps":  2800 training steps for every size (100 epochs x 28 flights)
    # "epochs": 100 epochs for every size, so small sets get fewer steps
    epochs = EPOCHS if budget == "epochs" else round(EPOCHS * max(SIZES) / n_train)
    cfg = replace(Config(), seed=seed, lam_phys=MODELS[model_name], epochs=epochs)
    flights = load_flights(CSV, cfg)
    test_ids, train_ids = split(seed, fold, n_train)
    train = [Batch(flights[i]) for i in train_ids]
    model = HybridPINN(n_train, cfg)
    model.fit(train)
    mu = torch.stack([b.eta_mu for b in train]).mean()
    sd = torch.stack([b.eta_sd for b in train]).mean()
    rng = np.random.default_rng([seed, fold, 1])
    rows = []
    for i in test_ids:
        for draw in range(DRAWS):
            z = model.sample_embeddings(rng)
            for scaler in ("training average", "own"):
                b = Batch(flights[i])
                if scaler == "training average":        # uses nothing from the test flight's eta
                    b.eta_mu, b.eta_sd = mu, sd
                out = model.predict(b, z=z)
                rows.append(dict(budget=budget, scaler=scaler, n_train=n_train, model=model_name,
                                 seed=seed, flight=flights[i].fid, **metrics(out.eta, b.eta),
                                 fuel=float(out.burned[-1])))
        b = Batch(flights[i])
        rows.append(dict(budget=budget, scaler="training average", n_train=n_train,
                         model="Constant (training mean)", seed=seed, flight=flights[i].fid,
                         **metrics(mu.expand(len(b.t)), b.eta), fuel=np.nan))
    return rows


def paired_gain(per_flight: pd.DataFrame, seed: int = 0) -> dict:
    """MSE(no physics) - MSE(PINN), with a 95% bootstrap interval over flights."""
    wide = per_flight.pivot(index="flight", columns="model", values="MSE")
    d = (wide["No physics loss"] - wide["PINN"]).to_numpy()
    draws = np.random.default_rng(seed).choice(d, (10_000, len(d))).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(gain=d.mean(), low=lo, high=hi, flights_better=int((d > 0).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed instead of 5")
    seeds = range(1 if ap.parse_args().quick else 5)
    OUT.mkdir(exist_ok=True)
    start = time.time()
    jobs = list(product(seeds, range(FOLDS), SIZES, MODELS, ("steps", "epochs")))
    rows = []
    with ProcessPoolExecutor() as pool:
        for k, r in enumerate(pool.map(run, jobs), 1):
            rows += r
            if k % 40 == 0:
                print(f"{k}/{len(jobs)} models, {time.time() - start:.0f} s", flush=True)
    df = pd.DataFrame(rows)

    keys = ["budget", "scaler", "n_train", "model"]
    paper = pd.read_csv(ROOT / "data" / "paper_table3.csv").set_index("flight").FC
    df["fuel_error"] = (df.fuel - df.flight.map(paper)) ** 2
    # average over draws and seeds first, so every flight counts once
    flight = df.groupby(keys + ["flight"])[["MSE", "RMSE", "MAE", "fuel", "fuel_error"]].mean()
    table = flight.groupby(keys).agg(["mean", lambda x: x.std(ddof=0)])
    table.columns = [f"{a}_{'mean' if b == 'mean' else 'std'}" for a, b in table.columns]
    table["fuel_rmse_vs_paper"] = table.pop("fuel_error_mean") ** 0.5
    table = table.drop(columns="fuel_error_std")
    by_seed = df.groupby(keys + ["seed"]).MSE.mean()
    table["MSE_std_over_seeds"] = by_seed.groupby(keys).std(ddof=0)
    table.round(3).to_csv(OUT / "extension_table.csv")

    gains = []
    for (budget, scaler, n), g in flight.reset_index().groupby(keys[:3]):
        gains.append(dict(budget=budget, scaler=scaler, n_train=n, **paired_gain(g)))
    gains = pd.DataFrame(gains)
    s = by_seed.unstack("model")
    better = (s["No physics loss"] > s["PINN"]).groupby(keys[:3]).sum().rename("seeds_better")
    gains = gains.merge(better.reset_index(), on=keys[:3])
    gains.round(3).to_csv(OUT / "extension_physics_gain.csv", index=False)

    plots.fewer_flights(table.reset_index(), gains, OUT / "extension_fewer_flights.png")
    print(table.round(2).to_string())
    print(gains.round(3).to_string(index=False))
    print(json.dumps(dict(seconds=round(time.time() - start), models=len(jobs))))


if __name__ == "__main__":
    main()
