# Development selection results

The model/delta and common short budget were frozen before independent audit.
This is validation development evidence, not the final new-layout benchmark.

| Architecture | Seed | Epoch | Delta | Audit passes | Cases |
|---|---:|---:|---:|---:|---:|
| GNN | 7 | 150 | 0.005 | 508 | 512 |
| MLP | 7 | 175 | 0.005 | 508 | 512 |

Chosen short PSO budget: 150.
Both-hybrid retention target met on budget-selection bank: True.

Pass-only rate, unconditional sample rate and zero-on-failure gated rate are reported separately in JSON/CSV.
Direct calibration rows cover one prediction per case; PSO calibration rows cover every declared PSO seed.
No audit outcome was used to revise the choice. No neural optimizer update or final-test access occurred.
