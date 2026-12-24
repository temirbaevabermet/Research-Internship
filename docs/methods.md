# Methods (draft v1), F3 / I28

*Draft for D8. Every number below is taken from `configs/exp1.yaml` and the code in `src/` and `scripts/`.
Items marked [to check] must be confirmed before the final version.*

## 1. Data

We used house 1 of the UK Domestic Appliance-Level Electricity dataset (UK-DALE; Kelly & Knottenbelt, 2015), in the
NILMTK HDF5 format published on Zenodo (record 13917372, CC BY 4.0). The aggregate input is the whole-house meter
(meter 1), which in this file stores **apparent power** only. Appliance ground truth comes from individual plug and
circuit meters that store active power. For the reactive-power ablation (A3) we used meter 54, the 1-second mains
record that stores both active power *P* and apparent power *S*, and computed reactive power as
*Q* = √max(*S*² − *P*², 0).

Five appliances were studied: two low-power targets, the laptop (meter 4, median ON power 20 W) and the living-room lamp
(meter 19, 16 W), and three references, the kettle (meter 10, 2,347 W), the fridge (meter 12, 88 W) and the home-theatre
PC (meter 9, 68 W). Each appliance has an ON threshold (laptop 10 W, lamp 4 W, kettle 1,000 W, fridge 50 W,
HTPC 15 W) and a cap used for clipping and normalisation (100, 100, 3,100, 300 and 150 W).

All signals were averaged onto a common 6-second grid; gaps of up to 30 s (5 samples) were filled forward and longer gaps
were left empty. The data were split by time with no overlap (dates in UTC): training 1 March to 1 June 2013,
validation 1 to 15 June 2013, test 15 June to 15 July 2013. The laptop meter covers only about 25 % of 2013–2014, so its
training, validation and test sets are smaller than those of the other appliances.

## 2. Pre-processing and windows

The aggregate power *x* was transformed as log(1 + *x* / 10 W) and standardised with the mean and standard deviation of
the training split only. Each model input is a window of 199 consecutive samples (about 20 minutes); the target is the
appliance power at the window midpoint, clipped to [0, cap] and divided by the cap (sequence-to-point learning;
Zhang et al., 2018). Training used every second window and evaluation every third window (one prediction every 18 s).
By default a window may span a gap in the data; the robustness check R1 removed such windows.

## 3. Models

**Baselines.** (i) *Always OFF*: predicts 0 W. (ii) *Train mean*: predicts the mean training power of the appliance.
(iii) *Seq2Point* (Zhang et al., 2018): five 1-D convolutions with 30, 30, 40, 50 and 50 filters and kernel sizes 10, 8,
6, 5 and 5 ('same' padding, ReLU), a dense layer of 1,024 units and one output; 10.2 million parameters, trained in FP32
with the same window of 199 samples.

**Main model.** A compact sequence-to-point network with temporal attention (13,763 parameters, 666,016
multiply-accumulate operations per inference). Three convolution blocks (16 filters, kernel 9; 32 filters, kernel 7;
32 filters, kernel 5; ReLU; max-pooling by 2 after the first two) produce a feature map *h* of 32 channels × 49 time steps.
A temporal attention layer computes weights *a* = softmax(*w*₂ᵀ tanh(*W*₁ *h*)) with a hidden size of 16, and a context
vector Σ *a*ₜ *h*ₜ. The context vector and the feature vector at the midpoint are concatenated and passed through a
dense layer of 64 units (ReLU) to two outputs: the normalised appliance power and an ON/OFF logit. At inference, the
power output is multiplied by the cap, clipped at 0 and set to 0 when the ON/OFF probability is below 0.5.

## 4. Training

The main model was trained for 10 epochs with AdamW (maximum learning rate 0.002, weight decay 10⁻⁴), a one-cycle
learning-rate schedule (20 % warm-up) and batches of 1,024 windows. The loss was the mean squared error of the normalised
power plus 0.5 × the binary cross-entropy of the ON/OFF output, with the positive class weighted by
(1 − *p*)/*p* (clipped to [1, 30]), where *p* is the share of ON samples in the training set. The Seq2Point baseline was
trained with Adam (learning rate 0.001) and mean squared error only, also for 10 epochs. For every model, the epoch with
the lowest validation MAE was kept; the test set was used only once, after training.

## 5. Weight quantisation

All convolution and dense layers, including the attention layers, were quantised per output channel and symmetrically
to *b* = 8, 4 or 2 bits, with integer levels in [−(2ᵇ⁻¹ − 1), 2ᵇ⁻¹ − 1]; at 2 bits the weights are ternary {−1, 0, +1} × scale.
Below 8 bits, the clipping range of each channel was chosen among 15 ratios between 0.3 and 1.0 of its largest absolute
weight to minimise the squared quantisation error. Two methods were compared:
* **Post-training quantisation (PTQ):** the trained FP32 weights are quantised without further training.
* **Quantisation-aware training (QAT):** starting from the FP32 model, training continues for 3 epochs (learning rate
  0.0003, same loss and schedule) with fake-quantised weights in the forward pass and the straight-through estimator in
  the backward pass.

## 6. Deployment as int8 TensorFlow Lite

Each trained PyTorch model was rebuilt layer by layer in TensorFlow with its (fake-)quantised weights frozen as
constants; on 256 test windows, the outputs of the two frameworks differed by less than 2 × 10⁻⁵. The models were converted
to full-integer TensorFlow Lite (int8 weights, activations, input and output), calibrated on 400 randomly chosen training
windows. We report two variants of the output layer: one int8 output tensor holding both power and ON/OFF logit, and
two separate output tensors, each with its own int8 scale. Accuracy after deployment was measured by running the TFLite
interpreter on the test windows.

Memory was estimated as follows: **weight memory** as the weights stored at their bit-width
(⌈*n* · *b* / 8⌉ bytes per layer) plus a 32-bit scale and a 32-bit bias per output channel; **activation memory** as the
largest total size of the int8 tensors that are alive at the same time during one inference (batch 1). We also report
the TFLite file size, which stores 4-bit and 2-bit weights as int8, and the latency of one inference on the cloud CPU
(one thread), which is not a microcontroller measurement.

## 7. Ablations and robustness check

Each ablation changed one setting of the main model (`configs/ablation_*.yaml`): **A1** without attention (the context
vector is the mean of *h* over time); **A2** linear, standardised input instead of the log transform; **A3** reactive power
*Q* as a second input channel (log-transformed and standardised like the aggregate); **A4** activation-aware QAT, in which
the input and the activations after each block are also fake-quantised to 8 bits (per tensor, asymmetric, range tracked
with an exponential moving average of 0.99) during QAT. **R1** removed all windows that span a gap in time.
The ablations were run on the laptop, lamp and fridge.

## 8. Metrics and statistics

We report the mean absolute error (MAE, W), the signal aggregate error SAE = |Σ*ŷ* − Σ*y*| / Σ*y*, and, for the ON/OFF state
defined by the appliance threshold, precision, recall, F1 and the Matthews correlation coefficient (MCC). MCC is reported
because F1 is high for an appliance that is ON most of the time: for the laptop, a constant "always ON" prediction
reaches F1 = 0.91 but MCC = 0.

Main-model and ablation runs were repeated with seeds 0 to 4 and are reported as mean ± standard deviation. Each ablation
was compared with the main model on the same seeds (paired): mean difference with a 95 % *t* confidence interval, the
number of seeds in which the ablation was better, and the two-sided Wilcoxon signed-rank test. With five pairs the
smallest possible *p*-value is 0.0625, so we call a difference *consistent* when it has the same sign in all five seeds.
Baselines, the kettle and the HTPC were run with one seed. [to check: run kettle and HTPC with seeds 1–4]

## 9. Reproducibility

All settings are in one configuration file; code, configurations and result files are versioned on GitHub
(branch `f3/i28`, tags `f3-w1`, `f3-w2`, …). Training used `cudnn.deterministic = True` and fixed seeds; two runs in the
same Kaggle session gave identical results, while re-running a seed in a different session (possibly on a different GPU)
changed the laptop FP32 MAE by up to 0.3 W, which is why conclusions rest on five seeds. Experiments ran on Kaggle with an
NVIDIA T4 GPU, PyTorch 2.11 and TensorFlow [to check: version].

## References

* Hart, G. W. (1992). Nonintrusive appliance load monitoring. *Proceedings of the IEEE*, 80(12), 1870–1891.
* Kelly, J., & Knottenbelt, W. (2015). The UK-DALE dataset, domestic appliance-level electricity demand and whole-house
  demand from five UK homes. *Scientific Data*, 2, 150007.
* Zhang, C., Zhong, M., Wang, Z., Goddard, N., & Sutton, C. (2018). Sequence-to-point learning with neural networks for
  non-intrusive load monitoring. *AAAI Conference on Artificial Intelligence*.
* Jacob, B., et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR*.
* David, R., et al. (2021). TensorFlow Lite Micro: Embedded machine learning on TinyML systems. *MLSys*.
