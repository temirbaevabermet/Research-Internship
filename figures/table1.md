Table 1. Test month 15 Jun to 15 Jul 2013, UK-DALE house 1, seed 0. Weights = packed weight storage at the model's bit-width; activations = peak int8 activation memory.

| Appliance | Model | MAE (W) | F1 | MCC | Weights (KB) | Activations (KB) |
|---|---|---|---|---|---|---|
| kettle | Always OFF | 9.69 | 0.000 | 0.000 |  |  |
| kettle | Zhang 2018 FP32 (10.2 M) | 4.43 | 0.913 | 0.913 |  |  |
| kettle | Main FP32 (PyTorch) | 3.87 | 0.904 | 0.904 |  |  |
| kettle | Main W8 PTQ (PyTorch) | 3.86 | 0.904 | 0.904 |  |  |
| kettle | Main W4 PTQ (PyTorch) | 5.63 | 0.832 | 0.835 |  |  |
| kettle | Main W2 PTQ (PyTorch) | 9.64 | 0.011 | 0.075 |  |  |
| kettle | Main FP32 -> int8 TFLite | 3.92 | 0.901 | 0.902 | 14.6 | 4.85 |
| kettle | Main W8 QAT -> int8 TFLite | 3.76 | 0.903 | 0.904 | 14.6 | 4.85 |
| kettle | Main W4 QAT -> int8 TFLite | 3.96 | 0.900 | 0.900 | 7.9 | 4.85 |
| kettle | Main W2 QAT -> int8 TFLite | 5.62 | 0.841 | 0.848 | 4.6 | 4.85 |
| fridge | Always OFF | 42.22 | 0.000 | 0.000 |  |  |
| fridge | Zhang 2018 FP32 (10.2 M) | 14.47 | 0.858 | 0.770 |  |  |
| fridge | Main FP32 (PyTorch) | 16.62 | 0.831 | 0.729 |  |  |
| fridge | Main W8 PTQ (PyTorch) | 16.78 | 0.822 | 0.718 |  |  |
| fridge | Main W4 PTQ (PyTorch) | 19.24 | 0.805 | 0.677 |  |  |
| fridge | Main W2 PTQ (PyTorch) | 68.90 | 0.612 | 0.118 |  |  |
| fridge | Main FP32 -> int8 TFLite | 22.10 | 0.711 | 0.608 | 14.6 | 4.85 |
| fridge | Main W8 QAT -> int8 TFLite | 22.58 | 0.697 | 0.599 | 14.6 | 4.85 |
| fridge | Main W4 QAT -> int8 TFLite | 21.36 | 0.776 | 0.664 | 7.9 | 4.85 |
| fridge | Main W2 QAT -> int8 TFLite | 24.88 | 0.679 | 0.573 | 4.6 | 4.85 |
| htpc | Always OFF | 12.56 | 0.000 | 0.000 |  |  |
| htpc | Zhang 2018 FP32 (10.2 M) | 8.94 | 0.695 | 0.636 |  |  |
| htpc | Main FP32 (PyTorch) | 9.71 | 0.695 | 0.636 |  |  |
| htpc | Main W8 PTQ (PyTorch) | 9.70 | 0.695 | 0.636 |  |  |
| htpc | Main W4 PTQ (PyTorch) | 9.89 | 0.679 | 0.616 |  |  |
| htpc | Main W2 PTQ (PyTorch) | 12.18 | 0.560 | 0.471 |  |  |
| htpc | Main FP32 -> int8 TFLite | 10.30 | 0.660 | 0.593 | 14.6 | 4.85 |
| htpc | Main W8 QAT -> int8 TFLite | 10.11 | 0.683 | 0.621 | 14.6 | 4.85 |
| htpc | Main W4 QAT -> int8 TFLite | 10.61 | 0.647 | 0.580 | 7.9 | 4.85 |
| htpc | Main W2 QAT -> int8 TFLite | 9.69 | 0.683 | 0.621 | 4.6 | 4.85 |
| laptop | Always OFF | 19.20 | 0.000 | 0.000 |  |  |
| laptop | Zhang 2018 FP32 (10.2 M) | 8.19 | 0.904 | 0.225 |  |  |
| laptop | Main FP32 (PyTorch) | 8.14 | 0.908 | 0.244 |  |  |
| laptop | Main W8 PTQ (PyTorch) | 8.16 | 0.908 | 0.237 |  |  |
| laptop | Main W4 PTQ (PyTorch) | 8.30 | 0.912 | 0.279 |  |  |
| laptop | Main W2 PTQ (PyTorch) | 16.50 | 0.101 | -0.057 |  |  |
| laptop | Main FP32 -> int8 TFLite | 8.39 | 0.902 | 0.148 | 14.6 | 4.85 |
| laptop | Main W8 QAT -> int8 TFLite | 8.71 | 0.887 | 0.230 | 14.6 | 4.85 |
| laptop | Main W4 QAT -> int8 TFLite | 8.77 | 0.884 | 0.240 | 7.9 | 4.85 |
| laptop | Main W2 QAT -> int8 TFLite | 8.64 | 0.897 | 0.245 | 4.6 | 4.85 |
| livingroom_lamp | Always OFF | 0.72 | 0.000 | 0.000 |  |  |
| livingroom_lamp | Zhang 2018 FP32 (10.2 M) | 2.07 | 0.128 | 0.083 |  |  |
| livingroom_lamp | Main FP32 (PyTorch) | 1.41 | 0.055 | 0.047 |  |  |
| livingroom_lamp | Main W8 PTQ (PyTorch) | 1.37 | 0.048 | 0.040 |  |  |
| livingroom_lamp | Main W4 PTQ (PyTorch) | 1.51 | 0.000 | 0.000 |  |  |
| livingroom_lamp | Main W2 PTQ (PyTorch) | 0.72 | 0.000 | 0.000 |  |  |
| livingroom_lamp | Main FP32 -> int8 TFLite | 1.16 | 0.017 | 0.031 | 14.6 | 4.85 |
| livingroom_lamp | Main W8 QAT -> int8 TFLite | 2.31 | 0.067 | 0.009 | 14.6 | 4.85 |
| livingroom_lamp | Main W4 QAT -> int8 TFLite | 2.12 | 0.102 | 0.053 | 7.9 | 4.85 |
| livingroom_lamp | Main W2 QAT -> int8 TFLite | 1.89 | 0.026 | -0.027 | 4.6 | 4.85 |
