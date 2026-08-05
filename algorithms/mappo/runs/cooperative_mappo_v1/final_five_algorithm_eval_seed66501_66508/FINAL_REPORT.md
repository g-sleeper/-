# Final Five-Algorithm Evaluation

## Conclusion

- **Best learned model:** IPPO-v8 ep160.
- **Best overall controller:** senior movement-pressure MaxPressure (heuristic, not a trained model).
- IPPO-v8 beats Cooperative MAPPO on all 8 held-out seeds for throughput/arrivals, halting, queue, completed-trip waiting, mean speed, completion rate, fuel intensity, total waiting, and total time loss.
- MAPPO retains two advantages: lower completed-trip travel time and lower decision latency. Completed-trip travel time must be read with completion rate because MAPPO completes fewer trips.

## Evaluation Contract

- 20 controlled intersections (`demo_1` … `demo_20`), `off_peak`, 300 simulated seconds.
- Identical held-out seeds: `66501` … `66508`; none overlap MAPPO training seeds `95501` … `95660`.
- Eight parallel workers; deterministic learned-policy inference.
- Every algorithm has 8/8 complete runs; total failed runs: 0.

## Core Results

| Controller/model | Throughput veh/h | Arrived | Halting | Queue veh | Trip wait s | Mean speed | Completion | Fuel L/100km | Total wait s | Time loss s | Latency ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 744.00 ± 0.00 | 62.00 ± 0.00 | 77.00 ± 0.00 | 0.220 ± 0.000 | 16.16 ± 0.26 | 10.632 ± 0.032 | 0.0746 ± 0.0000 | 14.679 ± 0.022 | 23132.68 ± 48.24 | 32347.39 ± 73.07 | N/A |
| MaxPressure (ours) | 886.50 ± 4.24 | 73.88 ± 0.35 | 31.38 ± 1.92 | 0.094 ± 0.005 | 10.59 ± 0.44 | 11.230 ± 0.033 | 0.0883 ± 0.0004 | 13.838 ± 0.012 | 15892.69 ± 110.77 | 24641.54 ± 165.71 | 2.513 ± 0.125 |
| MaxPressure (senior) | 934.50 ± 7.69 | 77.88 ± 0.64 | 14.12 ± 1.36 | 0.055 ± 0.005 | 7.79 ± 0.60 | 11.435 ± 0.066 | 0.0930 ± 0.0008 | 13.617 ± 0.010 | 13360.61 ± 82.71 | 22210.81 ± 99.35 | 3.355 ± 0.060 |
| IPPO-v8 ep160 | 907.50 ± 6.21 | 75.62 ± 0.52 | 18.88 ± 1.13 | 0.080 ± 0.000 | 8.76 ± 0.44 | 11.505 ± 0.029 | 0.0904 ± 0.0006 | 13.816 ± 0.016 | 14833.69 ± 82.15 | 23567.39 ± 97.36 | 12.288 ± 0.295 |
| Cooperative MAPPO ep160 | 831.00 ± 5.55 | 69.25 ± 0.46 | 27.75 ± 3.99 | 0.090 ± 0.000 | 11.04 ± 0.55 | 11.305 ± 0.054 | 0.0827 ± 0.0006 | 13.876 ± 0.018 | 15680.52 ± 86.37 | 24539.74 ± 108.61 | 10.988 ± 0.705 |

## Learned-Model Decision

- IPPO-v8 raises throughput and arrivals by **9.21%** versus MAPPO and wins all 8 paired seeds.
- It reduces halting by **31.98%**, completed-trip waiting by **20.66%**, total waiting by **5.40%**, and total time loss by **3.96%**.
- It also improves completion rate from **0.0827** to **0.0904** and fuel intensity from **13.876** to **13.816 L/100km**.
- MAPPO is faster at inference (**10.988 ms** vs **12.288 ms**) and reports shorter completed-trip travel time (**96.14 s** vs **100.93 s**), but completes **69.25** trips vs IPPO’s **75.62**.

## Safety-Metric Caveat

- Fixed and MAPPO have complete safety-exposure metrics.
- MaxPressure (ours), MaxPressure (senior), and IPPO-v8 report safety exposure as N/A because controlled-intersection passage coverage was incomplete.
- N/A values are not converted to zero and safety exposure is excluded from the cross-algorithm winner selection.
- SUMO emitted real emergency-braking warnings during evaluation; the missing rates are an observer-coverage limitation, not evidence of zero events.

## Artifacts

- Best learned checkpoint: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-ippo-next/algorithms/ippo/models/ippo_v8_20tls_ep160.pt`
- IPPO SHA-256: `5656e351dc66aa7ffebd50d6a01109aff6a71bca393976eb45e9dca70c7ef107`
- MAPPO checkpoint: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo/algorithms/mappo/runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/cooperative_mappo_ep160.pt`
- MAPPO SHA-256: `39775b3e3259d27d3b5061e4a167f79fddc21d7085c63322a561e0abb54e83e2`
- Machine-readable report: `final_five_algorithm_report.json`
- Raw reports: `fixed_maxpressure.json`, `maxpressure_rerun.json`, `ippo_v8_ep160_rerun.json`, `cooperative_mappo_ep160.json`.
