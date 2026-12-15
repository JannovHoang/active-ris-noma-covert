# Updated-physics six-method benchmark

Model, delta and budget choices were fixed on development data.
No final audit result was used to change allocations or select the protocol.

## seen_k

| Method | Passed / rows | Unique scenarios | Gated rate | Rate on passed cases |
|---|---:|---:|---:|---:|
| full_pso | 3816/3840 | 1280 | 4.629450 | 4.658567 |
| random_short_pso | 3810/3840 | 1280 | 4.551285 | 4.587122 |
| gnn_direct | 1268/1280 | 1280 | 4.607291 | 4.650893 |
| mlp_direct | 1271/1280 | 1280 | 4.604775 | 4.637381 |
| gnn_short_pso | 3816/3840 | 1280 | 4.612347 | 4.641356 |
| mlp_short_pso | 3816/3840 | 1280 | 4.608932 | 4.637919 |

## unseen_k

| Method | Passed / rows | Unique scenarios | Gated rate | Rate on passed cases |
|---|---:|---:|---:|---:|
| full_pso | 936/960 | 320 | 4.505828 | 4.621362 |
| random_short_pso | 877/960 | 320 | 3.668528 | 4.015720 |
| gnn_direct | 295/320 | 320 | 4.087586 | 4.433992 |
| mlp_direct | 295/320 | 320 | 4.090226 | 4.436855 |
| gnn_short_pso | 920/960 | 320 | 4.236721 | 4.420926 |
| mlp_short_pso | 920/960 | 320 | 4.244052 | 4.428576 |

Rates are in bit/s/Hz. Direct methods have one output per scenario; PSO methods retain all three declared seeds.
Pointwise percentile intervals and paired differences resample complete layout clusters, preserving K/case/seed dependence.
Mean RF limits are simulator assumptions, not measured peak/DC hardware certificates.
Instrumented allocation times exclude bank generation, model loading, independent audit and disk I/O; parallel-run values are not deployment latency.
Diagnostic check mode does not access reserved final layouts.
