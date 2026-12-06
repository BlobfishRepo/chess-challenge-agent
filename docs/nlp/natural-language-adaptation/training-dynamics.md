# Training dynamics

| Arm | Update | Mean training loss through update | Pooled validation token loss | Evaluation seconds |
|---|---:|---:|---:|---:|
| adaptation | 0 | n/a | 0.233460 | 245.6 |
| adaptation | 100 | 0.009054 | 0.239514 | 250.0 |
| adaptation | 200 | 0.008055 | 0.256018 | 246.8 |
| adaptation | 300 | 0.006948 | 0.275876 | 253.0 |
| control | 0 | n/a | 0.233460 | 260.3 |
| control | 100 | 0.005103 | 0.249841 | 231.8 |
| control | 200 | 0.003955 | 0.269553 | 241.4 |
| control | 300 | 0.003856 | 0.275557 | 225.3 |

Validation loss increased in both arms despite improvements on the two training-distribution validation populations. Core NLP exact match did not improve beyond baseline. Each scheduled trained checkpoint includes model/tokenizer files; `training-state.pt` contains the latest optimizer and RNG state for exact continuation from the last completed scheduled update.
