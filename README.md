# Multiuser Active RIS–NOMA Covert Communication

Alice serves Bob and $K$ public users through an active reconfigurable intelligent surface (RIS) using non-orthogonal multiple access (NOMA). The goal is to maximize Bob's mean rate while meeting each public user's rate requirement and limiting Willie's ability to detect Bob's transmission.

The proposed method uses a graph neural network (GNN) to initialize one particle in a short particle swarm optimization (PSO) run. The same search budget is also tested with random initialization and with a pooled multilayer perceptron (MLP).

**`research/ris-noma-12-12-2`** · [Run the experiment](#run-the-experiment) · [Network inputs](experiments/ris_noma_step1/compact12/features.py) · [Models](experiments/ris_noma_step1/compact12/model.py) · [Test design](experiments/ris_noma_step1/compact12/testing/design.py)

## Six methods on the same case

Layout **60000** · **6 public users** · **35 dBm** total power · required detection error probability (DEP) **0.85**

All six methods share the same receiver coordinates and test fading samples for `controlled_l060000_k6_c10`.

| Method | PSO evaluations per run | Passed | Bob rate (bit/s/Hz) | Allocation time (ms) |
|---|---:|---:|---:|---:|
| Full PSO | 1,800 | 3/3 | 5.047364 | 2,307.45 |
| Random short PSO | 150 | 3/3 | 4.326471 | 187.64 |
| Direct GNN | 0 | 1/1 | 4.796359 | 4.77 |
| Direct pooled MLP | 0 | 1/1 | 4.780704 | 3.82 |
| **GNN + short PSO** | 150 | 3/3 | 4.872286 | 193.13 |
| Pooled MLP + short PSO | 150 | 3/3 | 4.859382 | 208.67 |

Full PSO achieved the highest rate in this case. The advantage of GNN initialization depends on the operating point. Changing only the DEP requirement to **0.75** gave **4.547486** bit/s/Hz for random short PSO and **4.251222** bit/s/Hz for GNN + short PSO. Both direct networks failed the public rate requirement at that point.

Each direct model predicts once. PSO uses seeds 101, 202 and 303. Rates average passing runs **within one case and method**. If every run fails, the rate is left blank. Allocation time covers preprocessing, prediction, adjustment and search as applicable. It excludes the independent feasibility check and depends on the machine and workload.

## Feasibility across test layouts

The test covers **1,600 sampled cases** across 40 accepted layouts, five user counts and eight power/DEP pairs per layout. Each column shows passes over attempts for 320 cases. PSO uses three attempts per case.

| Method | K = 2 | K = 3 | K = 4 | K = 5 | K = 6 |
|---|---:|---:|---:|---:|---:|
| Full PSO | 960/960 | 960/960 | 957/960 | 960/960 | 959/960 |
| Random short PSO | 960/960 | 960/960 | 960/960 | 959/960 | 941/960 |
| Direct GNN | 320/320 | 320/320 | 320/320 | 316/320 | 260/320 |
| Direct pooled MLP | 320/320 | 320/320 | 320/320 | 315/320 | 254/320 |
| **GNN + short PSO** | 960/960 | 960/960 | 960/960 | 960/960 | 948/960 |
| Pooled MLP + short PSO | 960/960 | 960/960 | 960/960 | 960/960 | 945/960 |

**Extrapolation.** Training and model selection used $K=2,3,4,5$. At $K=6$, all 60 direct GNN failures and all 66 direct MLP failures involved a public stream falling below its required mean rate. The layout screening step retained only layouts where Bob had the strongest estimated mean channel after phase alignment.

The [controlled sweeps](experiments/ris_noma_step1/compact12/testing/design.py) on layout 60000 vary one condition at a time. Shared points count once, giving 19 distinct cases and 266 assessments in addition to the 22,400 sampled assessments above.

- **DEP** ranges from 0.75 to 0.95 in steps of 0.05 at 35 dBm, separately for $K=2$ and $K=6$.
- **Power** takes values 30, 32, 34, 35, 36, 38 and 40 dBm at $K=2$ and required DEP 0.85.
- **User count** runs from 2 to 6 at 35 dBm and required DEP 0.85.

## Physical model and acceptance criteria

[Scenario configuration](experiments/ris_noma_step1/physics_update/v2/config.json) · [Power bounds](experiments/ris_noma_step1/physics_update/v2/radio.py) · [Feasibility checks](experiments/ris_noma_step1/physics_update/v2/evaluator.py)

- The direct links are blocked. A 32-element active RIS at $(95,5)$ m uses a uniform linear array with half-wavelength spacing at 3.5 GHz. Its phases align the reflected signals at Bob under Rician block fading.
- After circuit consumption, the available power $P_0$ is split into $(1-s)P_0$ for Alice and $sP_0$ for the RIS. Their limits are 10 W and 1 W. The per-element power amplification factor satisfies $\rho^2 \le 1000$. The aggregate hardware impairment coefficient $\kappa=0.1$ affects reception and detection. The power limits apply to the nominal split above.
- Bob receives a fraction $m_b$ of Alice's signal power, smaller than the combined public share. Each public stream must support at least 0.20 bit/s/Hz on average across fading. Bob's complete successive interference cancellation (SIC) chain must have outage probability at most 0.10. An outage occurs if Bob fails to decode any required stream at 0.10 bit/s/Hz.
- Willie selects the threshold that minimizes the sum of false-alarm and missed-detection probabilities. An allocation passes the covertness check when that minimum meets the requested DEP.

PSO uses 10,000 fading samples and a moment-matched Gamma approximation that includes the covariance of signal power and amplified noise power. The search adds 0.01 to the required DEP and uses the original public rate target. The final check uses 100,000 independent fading samples and the empirical minimum DEP at the original requirement.

## Training and model selection

The [label generator](experiments/ris_noma_step1/physics_data/v2/labels/) uses full PSO with seed 101. Each layout supplies eight Latin hypercube pairs covering 30–40 dBm and DEP requirements from 0.75 to 0.95. Training and validation use disjoint sets of 64 and 16 layouts.

- **Labels.** Both networks use the same 2,046 selected training labels and 511 validation labels. Normalization uses all 2,048 training inputs. Missing labels are excluded from supervised loss. Physical validation includes all 512 validation cases.
- **12–12–2 inputs.** Both encoders use 12 features per receiver and 12 shared features. The GNN also uses two SIC indicators per directed edge. The pooled MLP processes each receiver with shared weights. Both use masked mean pooling and the same decoding rule. The decoder enforces the case-specific upper bound on $m_b$ even though the encoders omit that feature.
- **Training.** Each network trains for 200 epochs with Adam, a learning rate of 0.001, batches of 32 and seeds 7, 17 and 27. Validation selected the GNN at seed 7, epoch 49 (23,907 parameters) and the pooled MLP at seed 7, epoch 50 (23,811 parameters).
- **Adjustment.** After prediction, the code reduces $m_b$ by up to 0.01, respects its lower bound, redistributes the released share proportionally among public streams and leaves $s$ unchanged. Each adjusted model passed 511/512 validation cases. This adjustment is separate from the PSO search margin.
- **Search budget.** Validation selected 150 evaluations from 150, 300 and 450. Each swarm has 30 particles. Short PSO runs for five sweeps and full PSO for 60, including initialization.

**Message-passing check.** With the selected GNN weights, [disabling messages in both layers](experiments/ris_noma_step1/compact12/selection/ablation/) changed 0 of 512 validation allocations and 0 pass decisions. This experiment found no measurable contribution from message passing for that checkpoint.

## Run the experiment

Run commands from the repository root on `research/ris-noma-12-12-2`. The reported Windows CPU run used Python 3.12.7, NumPy 2.5.4, SciPy 1.18.1 and PyTorch 2.15.0+cpu. Plotting also requires Matplotlib. Use the Python interpreter for your project environment.

**A fresh clone needs local data.** Generate the current labels, weights and test outputs locally using the steps below. Keep the inherited `results/step7h_development32/` archive intact. The simulator checks its numerical code and inputs before running.

### Prepare data once

Skip this section if the matching T09 labels and their manifest are already present. For a new experiment, run each command in order and check that it succeeds before continuing. The margin study and label generation run PSO and can take substantial time.

```powershell
python -B experiments/ris_noma_step1/physics_update/v2/run.py --check
python -B experiments/ris_noma_step1/physics_data/v2/run.py --prepare
python -B experiments/ris_noma_step1/physics_data/v2/run.py --probe
python -B experiments/ris_noma_step1/physics_data/v2/labels/run.py --generate
```

The first check covers the original v2 models. The compact check below reports 23,907 and 23,811 parameters. It reads the T09 manifest in `datasets/ris_noma_v2/labels/plan/` and the selected labels in `datasets/ris_noma_v2/labels/frozen/`.

### Train, evaluate and report

Use the [compact runner](experiments/ris_noma_step1/compact12/run.py) one stage at a time. It checks that the T09 inputs remain unchanged. The stages cover training (T10), model and budget selection (T11), the message-passing check (T12), testing (T13) and reporting (T14).

```powershell
python -B experiments/ris_noma_step1/compact12/run.py --check
python -B experiments/ris_noma_step1/compact12/run.py --train
python -B experiments/ris_noma_step1/compact12/run.py --select
python -B experiments/ris_noma_step1/compact12/run.py --compare
python -B experiments/ris_noma_step1/compact12/run.py --test
python -B experiments/ris_noma_step1/compact12/run.py --build
```

With a completed run, use `python -B experiments/ris_noma_step1/compact12/run.py --verify` to check T10–T13 and the inputs to T14. To regenerate only the tables and figures, use `--build` with the existing results.

### Find the outputs

- `results/ris_noma_12/` contains `training/`, `selection/`, `ablation/` and `testing/`. Each stage writes `report/summary.json`.
- `results/ris_noma_12/testing/report/` contains `controlled_trials.csv` for individual runs, `controlled_points.csv` for case-level comparisons and `sampled_by_k.csv` for the pass counts above.
- `figures/ris_noma_12/testing/T14_<timestamp>/` contains the offline report (`index.html`), tables, English and Vietnamese figures, and `T14_KET_QUA_12.zip`. The report archive excludes the T09 labels and model weights.

Earlier experiments under `step7h` and `physics_benchmark` use different data and settings. The compact test starts screening at layout 60000 because earlier test results informed the feature redesign. Keep the original v2 configuration unchanged.

## Reference model

Peng Chen, Liang Yang, Hongwu Liu, Gaofeng Pan, Yanlong Li and Zhi Yan, *Active RIS-NOMA-Aided Covert Communication With Hardware Impairments*. This project extends the single-public-user setting to multiple public receivers and compares six allocation methods.
