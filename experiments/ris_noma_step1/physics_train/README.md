# Updated-physics supervised training

This stage retrains a residual mean-aggregation MPNN and a pooled pointwise MLP
on the frozen `physics_data` dataset at commit `2fe78a6`. The architectures use
H=32 and two blocks, with 24,387 and 24,291 parameters respectively. Dynamic
float64 output heads enforce each scenario's Bob/RIS intervals and the power
simplex. Deterministic RF checks do not imply communication feasibility.

The full protocol has seeds 7, 17 and 27, 200 epochs, batch size 32, CPU Adam
(learning rate 0.001, coupled weight decay 0.0001), and gradient norm clipping
at 1. Regression uses 2,008 train labels and 508 validation labels. The existing
z-score normalizer, fitted on all 2,048 train inputs, is authenticated and reused.
Missing labels never become zero targets; all 2,560 inputs receive predictions.
No fading audit outcome is used as an input, a filter, or a training objective.

Each fit keeps the lowest validation weighted-loss checkpoint and snapshots at
epochs 20, 50, 100, 150 and 200. Epoch zero is diagnostic only. Optimizer state
and NumPy/Torch RNG states are committed through an atomic two-slot pointer
after each epoch. Rerunning the same mode/output resumes; input, source, plan
or dependency changes require a fresh output folder.

Using the existing project environment, run `run_step4.py --plan --repo REPO`
to inspect the budget, `--check` for two three-epoch fits in a separate output,
or `--train` for the six full fits. The default dataset is
`datasets/physics_data/full`; outputs are `results/physics_train/check` or
`results/physics_train/full`. `--verify` checks frozen artifacts and regression
metrics; `--replay` repeats inference on every train/validation input.
The CLI requires the repository root and supports explicit `--dataset` and
`--output` paths within the corresponding experiment folders.

The package requires the authenticated `physics_update`, `physics_pilot`,
`physics_data` and archived numerical modules already present at the base
commit. Reuse the working PyTorch 2.15 CPU environment; no PyG, CUDA or new
environment is needed. Output identity includes actual dependency versions.

`summary.json`, `models.json`, histories, predictions, receipts and the artifact
inventory support reproduction. Physical checkpoint selection, output-margin
selection and a new final six-method benchmark are subsequent stages. This
stage performs no PSO, channel-bank generation, physical gradient training or
final-test access. It does not promise that every prediction satisfies DEP,
public QoS or Bob outage constraints.
