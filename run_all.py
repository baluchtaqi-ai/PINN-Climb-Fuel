"""Run every experiment and write tables and figures to results/.

    python run_all.py            # 5 seeds, as reported in the README
    python run_all.py --quick    # 1 seed, for a live demo
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from climb_pinn import baselines, physics as ph, plots
from climb_pinn.config import Aircraft, Config
from climb_pinn.data import load_flights
from climb_pinn.train import Batch, HybridPINN

ROOT = Path(__file__).parent
CSV = ROOT / "data" / "opensky_35_flights.csv"
OUT = ROOT / "results"


def metrics(pred, ref) -> dict:
    """MSE, RMSE and MAE between two series."""
    d = np.asarray(pred) - np.asarray(ref)
    mse = float((d ** 2).mean())
    return dict(MSE=mse, RMSE=mse ** 0.5, MAE=float(np.abs(d).mean()))


def pm(x) -> str:
    """mean ± population standard deviation."""
    return f"{np.mean(x):.2f} ± {np.std(x):.2f}"


# ---------------------------------------------------------------- experiment 1
def full_fit(cfg: Config):
    """Train on all points of all 35 flights (paper: Table 3)."""
    batches = [Batch(f) for f in load_flights(CSV, cfg)]
    model = HybridPINN(len(batches), cfg)
    history = model.fit(batches)
    rows, curves = [], []
    for i, b in enumerate(batches):
        out = model.predict(b, i)
        rows.append(dict(seed=cfg.seed, flight=b.fid, N=len(b.t), **metrics(out.eta, b.eta),
                         m0=b.m0, FC=float(out.burned[-1]), FC_eq9=fuel_by_eq9(b, out, cfg),
                         gamma_deg=float(torch.rad2deg(out.gamma.mean())),
                         gamma_kinematic_deg=float(torch.rad2deg(torch.asin(b.eta / b.v).mean())),
                         cd0=float(out.cd0.mean())))
        curves.append(out.eta.numpy())
    return rows, curves, history


def fuel_by_eq9(b: Batch, out, cfg: Config) -> float:
    """Fuel from Eq. (9) exactly as printed (integral over eta), for comparison."""
    p = Aircraft()
    ff = ph.fuel_flow(out.eta, out.gamma, b.rho, b.a, p, cfg.rho0_sign)
    return float(torch.trapezoid(ff / (out.deta - out.residual), out.eta))


# ---------------------------------------------------------------- experiment 2
def split_fit(cfg: Config):
    """Train on the first 60% of each flight, predict all of it (Tables 6-7)."""
    batches = [Batch(f, int(cfg.train_fraction * len(f))) for f in load_flights(CSV, cfg)]
    model = HybridPINN(len(batches), cfg)
    model.fit(batches)
    return [model.predict(b, i).eta.numpy() for i, b in enumerate(batches)]


# ---------------------------------------------------------------- experiment 3
def unseen_flights(cfg: Config, k: int = 5) -> list[dict]:
    """k-fold test on whole unseen flights, using sampled embeddings.

    own_scaler:   the test flight's own mean/std of eta (what Algorithm 1 implies;
                  it uses the answer's level).
    train_scaler: average mean/std of the training flights (no leakage).
    """
    flights = load_flights(CSV, cfg)
    order = np.random.default_rng(cfg.seed).permutation(len(flights))
    rng, rows = np.random.default_rng(cfg.seed + 100), []
    for test_ids in np.array_split(order, k):
        train = [Batch(f) for i, f in enumerate(flights) if i not in test_ids]
        model = HybridPINN(len(train), cfg)
        model.fit(train)
        mu = torch.stack([b.eta_mu for b in train]).mean()
        sd = torch.stack([b.eta_sd for b in train]).mean()
        for i in test_ids:
            z = model.sample_embeddings(rng)
            for name in ("own_scaler", "train_scaler"):
                b = Batch(flights[i])
                if name == "train_scaler":
                    b.eta_mu, b.eta_sd = mu, sd
                rows.append(dict(seed=cfg.seed, flight=flights[i].fid, method=name,
                                 **metrics(model.predict(b, z=z).eta, b.eta)))
            for name, level in (("own_mean_line", b.eta.mean()), ("train_mean_line", mu)):
                rows.append(dict(seed=cfg.seed, flight=flights[i].fid, method=name,
                                 **metrics(level.expand(len(b.t)), b.eta)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed instead of 5")
    seeds = range(1 if ap.parse_args().quick else 5)
    OUT.mkdir(exist_ok=True)
    printed = Config()                         # thrust constant as printed in the paper
    ratio = replace(printed, rho0_sign=-1)     # usual density ratio
    no_phys = replace(printed, lam_phys=0.0)   # same network, data loss only
    paper = pd.read_csv(ROOT / "data" / "paper_table3.csv")
    seeded = lambda c: [replace(c, seed=s) for s in seeds]
    summary: dict = {"seeds": len(seeds)}

    with ProcessPoolExecutor() as pool:
        jobs_full = {n: pool.map(full_fit, seeded(c))
                     for n, c in dict(printed=printed, ratio=ratio, no_phys=no_phys).items()}
        jobs_split = {n: pool.map(split_fit, seeded(c))
                      for n, c in dict(pinn=printed, no_phys=no_phys).items()}
        job_unseen = pool.map(unseen_flights, seeded(printed))
        full, split = {}, {}
        for n, j in jobs_full.items():
            full[n] = list(j)
            print(f"done: full fit, {n}", flush=True)
        for n, j in jobs_split.items():
            split[n] = list(j)
            print(f"done: 60/40 split, {n}", flush=True)
        unseen = pd.DataFrame([r for rows in job_unseen for r in rows])

    # ---- Table 3: per flight, mean over seeds
    batches = [Batch(f) for f in load_flights(CSV, printed)]
    per = {n: pd.DataFrame([r for rows, _, _ in runs for r in rows]) for n, runs in full.items()}
    t3 = per["printed"].groupby("flight").mean().drop(columns="seed").reset_index()
    t3["N"] = t3["N"].astype(int)
    t3["FC_ratio"] = per["ratio"].groupby("flight")["FC"].mean().values
    assert (t3.N == paper.N).all() and np.allclose(t3.m0, paper.m0)
    for c in ("MSE", "RMSE", "MAE", "FC"):
        t3[f"paper_{c}"] = paper[c]
    t3.round(4).to_csv(OUT / "table3_training_flights.csv", index=False)
    seed_mean = lambda n, c: per[n].groupby("seed")[c].mean()
    summary["table3"] = {
        "paper_MSE": pm(paper.MSE), "ours_MSE": pm(t3.MSE),
        "ours_MSE_without_physics_loss": pm(per["no_phys"].groupby("flight").MSE.mean()),
        "flight_mean_line_MSE": pm([float(b.eta.var(correction=0)) for b in batches]),
        "ours_MSE_range_over_seeds": [round(seed_mean("printed", "MSE").min(), 3),
                                      round(seed_mean("printed", "MSE").max(), 3)],
        "paper_FC": pm(paper.FC), "ours_FC_printed": pm(t3.FC), "ours_FC_ratio": pm(t3.FC_ratio),
        "FC_seed_range_printed": [round(seed_mean("printed", "FC").min(), 1),
                                  round(seed_mean("printed", "FC").max(), 1)],
        "FC_rmse_vs_paper_printed": round(metrics(t3.FC, paper.FC)["RMSE"], 1),
        "FC_rmse_vs_paper_ratio": round(metrics(t3.FC_ratio, paper.FC)["RMSE"], 1),
        "FC_correlation_with_paper": round(float(np.corrcoef(t3.FC, paper.FC)[0, 1]), 3),
        "gamma_deg_mean": round(t3.gamma_deg.mean(), 2),
        "gamma_kinematic_deg_mean": round(t3.gamma_kinematic_deg.mean(), 2),
        "FC_eq9_literal_flights_within_10pct": int(
            (abs(t3.FC_eq9.abs() / t3.FC - 1) < 0.1).sum()),
        "FC_eq9_literal_min_max": [round(per["printed"].FC_eq9.min(), 1),
                                   round(per["printed"].FC_eq9.max(), 1)],
        "final_loss_data_phys": [round(full["printed"][0][2][-1][k], 5) for k in ("data", "phys")],
    }

    # ---- physics-only fuel, and its gap to the PINN (paper: 1285 +- 124 kg, 382 kg)
    fc_phys = {n: np.array([float(baselines.physics_nominal(b, c)[1]) for b in batches])
               for n, c in dict(printed=printed, ratio=ratio).items()}
    fc_pinn = dict(printed=t3.FC, ratio=t3.FC_ratio)
    summary["fuel_gap"] = {"paper": {"physics_FC": "1285.34 ± 124", "RMSE_to_PINN": 382}}
    for a in fc_pinn:
        for c in fc_phys:
            summary["fuel_gap"][f"PINN_{a}__physics_{c}"] = {
                "physics_FC": pm(fc_phys[c]),
                "RMSE_to_PINN": round(metrics(fc_pinn[a], fc_phys[c])["RMSE"], 1)}

    for c in fc_phys:
        summary["fuel_gap"][f"paper_PINN__our_physics_{c}"] = {
            "RMSE_to_PINN": round(metrics(paper.FC, fc_phys[c])["RMSE"], 1)}

    # ---- Tables 6 and 7
    sb = [Batch(f, int(printed.train_fraction * len(f))) for f in load_flights(CSV, printed)]
    methods = {
        "PINN": split["pinn"], "Same network, no physics loss": split["no_phys"],
        "Vanilla NN (one per flight)": [[baselines.fit_vanilla(b, s).numpy() for b in sb]
                                        for s in seeds],
        "Physics only (assumed cD0)": [[baselines.physics_nominal(b, printed)[0].numpy()
                                        for b in sb]],
        "Physics only (calibrated)": [[baselines.physics_calibrated(b, printed)[0].numpy()
                                       for b in sb]],
        "Mean of training points": [[b.eta_mu.expand(len(b.t)).numpy() for b in sb]],
    }
    rows = []
    for name, runs in methods.items():
        for part in ("train", "eval"):
            for ref in ("PINN", "data"):
                m = []
                for s, run in enumerate(split["pinn"]):
                    pred = runs[s if len(runs) > 1 else 0]
                    for i, b in enumerate(sb):
                        k = slice(0, b.n_fit) if part == "train" else slice(b.n_fit, None)
                        target = run[i] if ref == "PINN" else b.eta.numpy()
                        m.append(dict(flight=i, **metrics(pred[i][k], target[k])))
                m = pd.DataFrame(m).groupby("flight").mean()
                rows.append(dict(method=name, points=part, compared_with=ref,
                                 **{c: pm(m[c]) for c in ("MSE", "RMSE", "MAE")}))
    t67 = pd.DataFrame(rows)
    t67.to_csv(OUT / "table6_7_generalisation.csv", index=False)

    # does the physics loss help on held-out points? one number per seed
    summary["eval_MSE_vs_data_per_seed"] = {
        n: [round(float(np.mean([metrics(run[i][b.n_fit:], b.eta[b.n_fit:])["MSE"]
                                 for i, b in enumerate(sb)])), 2) for run in runs]
        for n, runs in split.items()}

    # ---- unseen flights
    g = unseen.groupby(["method", "flight"])[["MSE", "RMSE", "MAE"]].mean()
    tu = g.groupby("method").agg(pm)
    tu.to_csv(OUT / "unseen_flights.csv")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    # ---- figures (seed 0 for single curves)
    curves = full["printed"][0][1]
    plots.one_flight(batches[0], curves[0], OUT / "fig1_flight0.png")
    plots.all_flights(batches, curves, OUT / "appendixB_all_flights.png")
    plots.generalisation(sb[17], {n: r[0][17] for n, r in methods.items()
                                  if n in plots.FIG4_STYLE}, OUT / "fig4_flight17.png")
    plots.fuel(t3, paper, OUT / "fuel_vs_paper.png")
    plots.loss(full["printed"][0][2], OUT / "loss.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nTables 6-7\n", t67.to_string(index=False))
    print("\nUnseen flights (5-fold)\n", tu.to_string())


if __name__ == "__main__":
    main()
