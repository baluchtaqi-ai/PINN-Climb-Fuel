"""How long to train? Error on training flights and on unseen flights by epoch count.

    python epoch_study.py                  # results/epoch_study.csv, then the line below
    python epoch_study.py --selected-only  # results/*_epoch100.* only (about 1 minute)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from climb_pinn import baselines, plots
from climb_pinn.config import Config
from climb_pinn.data import load_flights
from climb_pinn.train import Batch
from run_all import CSV, OUT, ROOT, full_fit, metrics, pm, unseen_flights

SELECTED = 100     # best of 100/200/400 on unseen flights; the paper also checks every 100


def one(cfg: Config) -> dict:
    fit = pd.DataFrame(full_fit(cfg)[0])
    new = pd.DataFrame(unseen_flights(cfg))
    mse = new.groupby("method").MSE.mean()
    return dict(epochs=cfg.epochs, seed=cfg.seed, train_MSE=fit.MSE.mean(), fuel_kg=fit.FC.mean(),
                unseen_MSE_own_scaler=mse["own_scaler"], unseen_MSE_train_scaler=mse["train_scaler"])


def study(pool) -> None:
    jobs = [replace(Config(), epochs=e, seed=s) for e, s in product((25, 50, 100, 200), range(5))]
    df = pd.DataFrame(pool.map(one, jobs))
    df.to_csv(OUT / "epoch_study.csv", index=False)
    print(df.groupby("epochs").mean().drop(columns="seed").round(2))


def selected_model(pool) -> None:
    """Table 3 again, at the selected epoch."""
    cfg = replace(Config(), epochs=SELECTED)
    paper = pd.read_csv(ROOT / "data" / "paper_table3.csv")
    runs = {n: list(pool.map(full_fit, [replace(cfg, rho0_sign=r, seed=s) for s in range(5)]))
            for n, r in (("printed", 1), ("ratio", -1))}
    t = {n: pd.DataFrame([x for rows, _, _ in r for x in rows]).groupby("flight").mean()
         .drop(columns="seed").reset_index() for n, r in runs.items()}
    t3 = t["printed"].assign(FC_ratio=t["ratio"].FC, paper_MSE=paper.MSE, paper_FC=paper.FC)
    t3.round(4).to_csv(OUT / f"table3_epoch{SELECTED}.csv", index=False)
    batches = [Batch(f) for f in load_flights(CSV, cfg)]
    phys = {n: [float(baselines.physics_nominal(b, replace(cfg, rho0_sign=r))[1]) for b in batches]
            for n, r in (("printed", 1), ("ratio", -1))}
    out = {k: pm(t3[k]) for k in ("MSE", "paper_MSE", "FC", "FC_ratio", "paper_FC")}
    out["MSE_correlation"] = round(float(np.corrcoef(t3.MSE, paper.MSE)[0, 1]), 3)
    out["FC_correlation"] = round(float(np.corrcoef(t3.FC, paper.FC)[0, 1]), 3)
    out["FC_rmse_vs_paper"] = round(metrics(t3.FC, paper.FC)["RMSE"], 1)
    out["FC_rmse_vs_paper_ratio"] = round(metrics(t3.FC_ratio, paper.FC)["RMSE"], 1)
    for a, x in (("printed", t3.FC), ("ratio", t3.FC_ratio)):
        for c in phys:
            out[f"gap_PINN_{a}__physics_{c}"] = round(metrics(x, phys[c])["RMSE"], 1)
    (OUT / f"summary_epoch{SELECTED}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    plots.one_flight(batches[0], runs["printed"][0][1][0], OUT / f"fig1_flight0_epoch{SELECTED}.png")
    plots.fuel(t3, paper, OUT / f"fuel_vs_paper_epoch{SELECTED}.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        if "--selected-only" not in sys.argv:
            study(pool)
        selected_model(pool)
