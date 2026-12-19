# GENYX Core — checkpoint comparison

| checkpoint | CLIP | consistency | motion | flicker | sharpness | contrast | blank | video retrieval | eps-MSE | noise retrieval | noise rank | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9000 | 0.2154 | 0.9115 | 41.5499 | 4.2033 | 12.6176 | 65.8269 | 0.0000 | 0.1250 | 0.4165 | 0.6000 | 2.6000 | 7.6112 |
| step9500 | 0.2146 | 0.9090 | 40.1139 | 4.1303 | 12.6408 | 61.7926 | 0.0000 | 0.1250 | 0.4385 | 0.5000 | 2.6000 | 6.4287 |
| step9615 | 0.2147 | 0.9078 | 39.8554 | 4.1466 | 12.6237 | 60.9478 | 0.0000 | 0.0000 | 0.4439 | 0.5000 | 2.7000 | 6.5627 |
| step60k | 0.2194 | 0.8094 | 47.1531 | 12.2690 | 11.8751 | 64.0123 | 0.0000 | 0.1250 | 0.3872 | 0.5000 | 2.0000 | 6.9316 |
| untrained | 0.2115 | 0.8868 | 65.9742 | 8.4270 | 24.6420 | 73.2613 | 0.0000 | 0.1250 | 1.0790 | 0.1000 | 5.7000 | 7.4800 |

**Video retrieval** is the share of sampled clips whose prompt was recognised best among all the prompts (chance is 0.1250).

**eps-MSE** is the noise-prediction error on real clips, measured through the training pipeline. The trivial predictor — predicting zero noise — scores 1.0, so anything below that beats doing nothing.

**Noise retrieval** is the share of real clips whose own caption the model prefers over the other captions, measured on the same noisy latents the model was trained on.
