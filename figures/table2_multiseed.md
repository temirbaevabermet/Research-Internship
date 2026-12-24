Table 2. Test month 15 Jun to 15 Jul 2013, UK-DALE house 1. Mean (± std) over n seeds; deployed models use separate int8 outputs where available. Weights packed at their bit-width.

| Appliance | Model | n | MAE (W) | F1 | MCC | Weights (KB) |
|---|---|---|---|---|---|---|
| Kettle | Always OFF | 1 | 9.69 | 0.000 | 0.000 |  |
| Kettle | Zhang 2018 FP32 | 1 | 4.43 | 0.913 | 0.913 |  |
| Kettle | Ours FP32 | 1 | 3.87 | 0.904 | 0.904 |  |
| Kettle | Ours W8 QAT, int8 TFLite | 1 | 3.76 | 0.903 | 0.904 | 14.6 |
| Kettle | Ours W4 QAT, int8 TFLite | 1 | 3.96 | 0.900 | 0.900 | 7.9 |
| Kettle | Ours W2 QAT, int8 TFLite | 1 | 5.62 | 0.841 | 0.848 | 4.6 |
| Fridge | Always OFF | 1 | 42.22 | 0.000 | 0.000 |  |
| Fridge | Zhang 2018 FP32 | 1 | 14.47 | 0.858 | 0.770 |  |
| Fridge | Ours FP32 | 5 | 16.69 ± 0.12 | 0.833 | 0.727 |  |
| Fridge | Ours W8 QAT, int8 TFLite | 5 | 19.24 ± 1.05 | 0.787 | 0.680 | 14.6 |
| Fridge | Ours W4 QAT, int8 TFLite | 5 | 19.59 ± 1.64 | 0.784 | 0.674 | 7.9 |
| Fridge | Ours W2 QAT, int8 TFLite | 5 | 20.46 ± 0.93 | 0.782 | 0.664 | 4.6 |
| HTPC | Always OFF | 1 | 12.56 | 0.000 | 0.000 |  |
| HTPC | Zhang 2018 FP32 | 1 | 8.94 | 0.695 | 0.636 |  |
| HTPC | Ours FP32 | 1 | 9.71 | 0.695 | 0.636 |  |
| HTPC | Ours W8 QAT, int8 TFLite | 1 | 10.11 | 0.683 | 0.621 | 14.6 |
| HTPC | Ours W4 QAT, int8 TFLite | 1 | 10.61 | 0.647 | 0.580 | 7.9 |
| HTPC | Ours W2 QAT, int8 TFLite | 1 | 9.69 | 0.683 | 0.621 | 4.6 |
| Laptop | Always OFF | 1 | 19.20 | 0.000 | 0.000 |  |
| Laptop | Zhang 2018 FP32 | 1 | 8.19 | 0.904 | 0.225 |  |
| Laptop | Ours FP32 | 5 | 8.05 ± 0.25 | 0.911 | 0.289 |  |
| Laptop | Ours W8 QAT, int8 TFLite | 5 | 8.50 ± 0.41 | 0.896 | 0.249 | 14.6 |
| Laptop | Ours W4 QAT, int8 TFLite | 5 | 8.43 ± 0.42 | 0.898 | 0.241 | 7.9 |
| Laptop | Ours W2 QAT, int8 TFLite | 5 | 8.31 ± 0.55 | 0.896 | 0.232 | 4.6 |
| Lamp | Always OFF | 1 | 0.72 | 0.000 | 0.000 |  |
| Lamp | Zhang 2018 FP32 | 1 | 2.07 | 0.128 | 0.083 |  |
| Lamp | Ours FP32 | 5 | 1.87 ± 0.46 | 0.086 | 0.030 |  |
| Lamp | Ours W8 QAT, int8 TFLite | 5 | 2.47 ± 0.41 | 0.077 | 0.008 | 14.6 |
| Lamp | Ours W4 QAT, int8 TFLite | 5 | 2.18 ± 0.50 | 0.090 | 0.026 | 7.9 |
| Lamp | Ours W2 QAT, int8 TFLite | 5 | 1.85 ± 0.73 | 0.115 | 0.066 | 4.6 |
