# Hybrid PINN for aircraft climb fuel consumption: a reproduction

Python reproduction of

> F. Velásquez-SanMartín, M. Zárraga-Rodríguez, X. Insausti, R. Armañanzas, J. Gutiérrez-Gutiérrez,
> "A Physics-Informed Machine Learning Approach to the Jet Engine Aircraft Fuel Consumption Problem,"
> *2026 IEEE Aerospace Conference*, doi: 10.1109/AERO66936.2026.11519774

One network (eta-net) predicts the rate of climb. A second one (gamma-net) predicts the climb angle and
the zero-lift drag coefficient. They are trained together with a data loss and a physics loss (the ODE of
the climb). Fuel comes from integrating the fuel-flow equation.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                        # 7 checks, a few seconds
python epoch_study.py --selected-only   # main result (Table 3), about 1 minute on 2 cores
python run_all.py                       # all other tables and figures, about 20 minutes (--quick: 1 seed)
python extension.py                     # extension, about 17 minutes (--quick: 1 seed)
python epoch_study.py                   # adds the study of training length, about 7 minutes
```

`PINN_Climb_Fuel.ipynb` holds the whole project in one notebook (about 9 minutes, also on Colab): Table 3, all
35 flights, Figure 4 for every flight, and the extension. It uses 100 epochs throughout (1 seed, or 5 for Figure 4), so its
numbers differ slightly from the 5-seed and 400-epoch tables below.

| File | Contents |
|---|---|
| `docs/Code_Map.pdf` | diagrams, and a table of what each notebook cell does |
| `climb_pinn/config.py` | every constant, marked as "from the paper" or "our choice" |
| `climb_pinn/data.py` | loads the CSV, splits it into flights, altitude filter |
| `climb_pinn/physics.py` | Eqs. (1)-(11) and the standard atmosphere |
| `climb_pinn/models.py` | eta-net and gamma-net with flight embeddings |
| `climb_pinn/train.py` | Algorithm 1 |
| `extension.py` | our extension: fewer training flights |
| `climb_pinn/baselines.py` | data-only network and physics-only model |

## Result: Table 3 of the paper (35 training flights, mean ± std over flights, 5 seeds)

| | Paper | This work, epoch 100 | This work, epoch 400 |
|---|---|---|---|
| MSE of rate of climb [m²/s²] | 3.83 ± 1.95 | 3.69 ± 2.05 | 2.92 ± 1.63 |
| Fuel burned [kg] | 1641 ± 244 | 1669 ± 166 | 1519 ± 195 |

Predicting each flight's own mean gives an MSE of 5.80. At epoch 100, fuel per flight differs from the
paper by 116 kg (RMSE), with a correlation of 0.92.

**Which epoch?** The paper checks its model every 100 epochs on 7 validation flights and keeps epoch 400.
Those flights are not in our data, so we used 5-fold cross-validation over the 35 flights:

| Epochs | MSE, training flights | MSE, unseen flights |
|---|---|---|
| 100 | 3.69 | 4.06 |
| 200 | 3.38 | 4.57 |
| 400 | 2.92 | 5.55 |

Epoch 100 is best on unseen flights. Our model learns faster than the paper's and overfits by epoch 400.
We do not know why; the paper does not give its initialisation or output scaling.

## Result: Tables 6 and 7 (train on the first 60% of each flight, 400 epochs, 5 seeds)

MSE on the held-out 40%. The paper only compares models with its own PINN. We also compare with the data.

| Model | Paper, vs PINN | Ours, vs PINN | Ours, vs data |
|---|---|---|---|
| PINN | - | - | 4.53 ± 3.30 |
| Vanilla NN (one per flight) | 269.76 ± 1079.11 | 10.59 ± 21.46 | 11.21 ± 19.74 |
| Physics only (assumed cD0) | 3.02 ± 2.65 | 13.88 ± 5.61 | 19.61 ± 10.74 |
| Same network, no physics loss | not reported | 0.77 ± 0.50 | 5.08 ± 3.54 |

The paper gives no settings for its vanilla NN or its physics-only model. Our vanilla NN uses the size (4
neurons per layer) and learning rate of the paper's other networks. On the training part it matches Table 6
when compared with our epoch-100 PINN (3.05 ± 1.93; paper 3.11 ± 1.93). On unseen points its average error is
2.5 times the PINN's, but on some flights, including flight 17 in Figure 4, it does as well as the PINN. Our
physics-only model does worse than the paper's. Full table: `results/table6_7_generalisation.csv`.

## Differences from the paper's text

1. **Altitude filter.** The text says 3,050 m. With 3,050 m only 1 of 35 flights has the paper's `N` and
   `m0`. With 3,500 m all 35 match, so we use 3,500 m.
2. **Fuel integral.** Eq. (9) integrates over the rate of climb and divides by its time derivative, which is
   close to zero when the climb is steady. Used literally on our epoch-400 models it gives between -11,989
   and 17,646 kg. We integrate over time, which is the same by Eq. (7).
3. **Choices the paper does not state.** Output ranges for gamma (0.5° to 6°) and cD0 (0.01 to 0.06), data
   loss in standardised units, physics loss on all time points, 60/40 split (read from Fig. 4), settings of
   the two baselines.
4. **No validation or test flights.** Tables 4 and 5 are not reproduced.

## Observations

- **The factor rho0^n.** The paper prints F1 and F2 with rho0^(+n). The usual density ratio (rho/rho0)^n
  needs rho0^(-n), and the paper's own zeta1 does use a negative exponent. The printed form makes thrust and
  fuel 33% larger. Our PINN matches the paper's PINN fuel only with the printed form (1669 against 1258 kg;
  paper 1641). Our physics-only model matches the paper's physics-only fuel only with the density ratio
  (1261 against 1672 kg; paper 1285).
- **The 382 kg gap.** If both models use the same form, our gap between them is 4 to 8 kg. If the PINN uses
  the printed form and the physics model the density ratio, it is 410 kg (paper: 382 kg). The reported gap
  may therefore come mostly from this constant. This is a hypothesis: the authors' code is not available to us.
- **The physics loss changes little here.** Without it the training fit is the same (MSE 2.89 against 2.92).
  On held-out points it helped in 3 of 5 seeds (`results/summary.json`).
- **The climb angle is not consistent with the flight.** At epoch 400 gamma-net predicts 1.03° on average;
  the data give asin(eta/v) = 1.81°. Nothing in the loss ties gamma to eta and v.
- **There is no measured fuel in the data.** All fuel numbers, here and in the paper, are model estimates.

## Extension: fewer training flights

**Question.** The paper says PINNs need "substantially less" training data than data-only models. Does the
physics loss lower the error on unseen flights when we train on 5, 10, 20 or 28 flights?

**Setup** (`extension.py`). 5-fold cross-validation: every flight is tested once, on models that never saw it.
Smaller training sets are subsets of larger ones. We compare the PINN with the same network without the
physics loss. Both start from the same weights and get the same flights and embedding draws. 5 seeds,
10 embedding draws per test flight. Predictions are scaled back with the training flights' average, so
nothing from the test flight's rate of climb is used. The comparison is run twice, because with a fixed
number of epochs a smaller set also gets fewer training steps:

MSE on unseen flights [m²/s²], mean over 35 flights:

| Training flights | PINN, equal steps | No physics, equal steps | PINN, equal epochs | No physics, equal epochs |
|---|---|---|---|---|
| 5 | 5.17 | 5.17 | 4.45 | 4.45 |
| 10 | 4.75 | 4.78 | 4.41 | 4.42 |
| 20 | 4.50 | 4.51 | 4.43 | 4.43 |
| 28 | 4.42 | 4.43 | 4.42 | 4.43 |

Equal steps: 2,800 for every size. Equal epochs: 100 for every size. Predicting a constant (the training
mean) gives 6.09 to 6.15.

- With equal steps, going from 28 to 5 flights raises the PINN's error by 17%. With equal epochs it hardly
  changes (0.7%). The extra error comes from training longer on few flights, not only from having few.
- The physics loss lowers the error by 0.03 at most, under 1%. The 95% bootstrap intervals are in
  `results/extension_physics_gain.csv`; at 5 flights they include zero in both runs.
- Mean fuel is about the same at every size: 1,664 to 1,674 kg with the physics loss, 1,627 to 1,631 kg
  without it. Without the physics loss gamma-net is never trained, so a mean close to the paper's 1,641 kg
  does not show that gamma was learned.

Limits: one route and one aircraft type, 35 flights, one physics-loss weight (0.75), and the training length
was chosen earlier on these same flights.

![Extension result](results/extension_fewer_flights.png)

## Data

`data/opensky_35_flights.csv`: 35 A321 climbs from the OpenSky Climbing Aircraft Dataset
(R. Alligier and D. Gianazza, *Transp. Res. C*, vol. 96, 2018). `data/paper_table3.csv`: Table 3 of the paper.

## Use of AI

Claude wrote the code and this README. The extension topic was chosen by the student.
