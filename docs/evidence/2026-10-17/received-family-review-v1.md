# Frozen received highlighting comparison

previously exposed five-song regressions; descriptive precision-constrained maximum among six frozen filters, no deployment choice or interpolation; source models/grids/PCM/startup differ; actual prediction clocks retained, filter cost unmeasured; not a pure architecture, data-scaling or initialization control

Values are correct-line coverage / all-display precision (%).

| Family | jam01 | jam02 | eval01 | eval05 | fresh08 |
|---|---:|---:|---:|---:|---:|
| older NUS | 53.1 / 55.5 | 69.1 / 66.0 | 80.9 / 68.0 | 68.1 / 59.3 | 73.1 / 58.9 |
| encoder/scratch-selected | 12.4 / 18.9 | 11.6 / 18.5 | 22.7 / 39.5 | 32.4 / 42.0 | 1.5 / 2.8 |
| encoder/pretrained-selected | 8.4 / 11.2 | 24.2 / 33.3 | 47.6 / 62.9 | 30.0 / 56.3 | 26.5 / 36.9 |
| onset/original | 4.9 / 7.5 | 32.3 / 53.5 | 11.0 / 20.4 | 51.3 / 73.7 | 20.2 / 32.1 |
| onset/hard | 3.8 / 5.8 | 37.1 / 58.5 | 12.9 / 24.6 | 57.7 / 66.5 | 7.6 / 13.3 |
| scaling/20 | 5.1 / 27.0 | 9.9 / 37.2 | 3.8 / 40.9 | 60.9 / 73.2 | 17.2 / 83.4 |
| scaling/73 | 3.3 / 6.6 | 18.5 / 46.8 | 7.2 / 29.6 | 55.7 / 69.3 | 15.0 / 31.1 |

Coverage at at least 80% precision among the six reported filters (%).
A dash means no nonempty reported point reaches that precision.

| Family | jam01 | jam02 | eval01 | eval05 | fresh08 |
|---|---:|---:|---:|---:|---:|
| older NUS | 36.6 | 53.8 | 66.7 | — | 48.5 |
| encoder/scratch-selected | — | — | — | — | — |
| encoder/pretrained-selected | — | — | 31.7 | — | — |
| onset/original | — | — | — | 46.9 | — |
| onset/hard | — | — | — | 41.2 | — |
| scaling/20 | — | — | — | 36.6 | 17.2 |
| scaling/73 | — | — | — | — | — |

Coverage at at least 90% precision among the six reported filters (%).
A dash means no nonempty reported point reaches that precision.

| Family | jam01 | jam02 | eval01 | eval05 | fresh08 |
|---|---:|---:|---:|---:|---:|
| older NUS | 36.6 | — | 57.3 | — | — |
| encoder/scratch-selected | — | — | — | — | — |
| encoder/pretrained-selected | — | — | — | — | — |
| onset/original | — | — | — | — | — |
| onset/hard | — | — | — | — | — |
| scaling/20 | — | — | — | — | 13.4 |
| scaling/73 | — | — | — | — | — |
