# Training dynamics and checkpoint sensitivity

| Epoch | Baseline updates | Baseline Generic / Core | Expanded updates | Expanded Generic / Core / synthetic | Expanded pooled token loss |
|---|---:|---:|---:|---:|---:|
| 5 | 750 | 16 / 4 | 2,040 | 19 / 6 / 97 | .1932 |
| 10 | 1,500 | 31 / 8 | 4,080 | 22 / 7 / 108 | .2078 |
| 15 | 2,250 | 27 / 9 | 6,120 | 30 / 4 / 112 | .2449 |
| 20 | 3,000 | 27 / 8 | 8,160 | 24 / 11 / 103 | .2335 |
| 25 | 3,750 | 22 / 6 | 10,200 | 27 / 8 / 106 | .2480 |
| 30 | 4,500 | 24 / 7 | 12,240 | 24 / 9 / 108 | .2675 |

The denominators are 67 Generic Core, 60 Core NLP, and 114 Expanded Synthesis. Training configuration to final summary spans about 2 h 22 min for expanded and 37 min for baseline. These file times include validation and checkpoint serialization. Minimum expanded pooled token loss was .1743 at epoch 3, which has no stored generated evaluation. Baseline minimum was .3231 at epoch 2, on a different pooled validation population. Pooled losses across runs are not directly comparable. Expanded epoch 15 has peak synthetic and Generic Core accuracy among expanded checkpoints, while epoch 20 has best Core and wins checkpoint selection. The epoch-15 combination of 112 synthetic successes and just four Core successes is particularly incompatible with using synthetic accuracy as a Core proxy.

Approximately matched budgets give baseline epoch 15 → expanded epoch 5 as 2,250 → 2,040 updates and Generic/Core 27/9 → 19/6. Baseline epoch 30 → expanded epoch 10 gives 4,500 → 4,080 and 24/7 → 22/7. Expanded results at their selected epoch use substantially more updates than either comparison. These are approximate checks with different examples, epoch boundaries and validation distribution. They do not isolate the effect of training size or order.

## Across-checkpoint oracle

| Run and population | Ever correct across six saved checkpoints | Correct at all six |
|---|---:|---:|
| Baseline Generic Core | 34/67 | 14/67 |
| Baseline Core NLP | 13/60 | 3/60 |
| Expanded Generic Core | 37/67 | 14/67 |
| Expanded Core NLP | 16/60 | 2/60 |
| Expanded synthetic | 114/114 | 86/114 |

The expanded run solves some different cases over time. Six Core rows are solved at just one checkpoint and 44 are never solved. The union is recall with an oracle that knows which checkpoint succeeds. It is neither beam oracle accuracy nor a deployable accuracy estimate. The split between persistent failure and checkpoint-specific wins argues for addressing transfer and not merely moving the early-stopping epoch.
