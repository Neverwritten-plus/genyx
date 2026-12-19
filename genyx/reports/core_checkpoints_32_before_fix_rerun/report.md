# GENYX Core — checkpoint comparison

| checkpoint | CLIP | consistency | motion | flicker | sharpness | contrast | blank | video retrieval | eps-MSE | noise retrieval | noise rank | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9615 | 0.2133 | 0.9102 | 49.2363 | 4.9570 | 20.4870 | 72.3732 | 0.0000 | 0.0312 | 0.4439 | 0.5000 | 2.7000 | 7.7657 |
| step60k | 0.2190 | 0.8390 | 63.8563 | 13.4080 | 19.1244 | 79.3682 | 0.0000 | 0.0312 | 0.3872 | 0.5000 | 2.0000 | 6.9158 |
| untrained | 0.2124 | 0.9159 | 74.9867 | 6.8962 | 30.0029 | 85.4449 | 0.0000 | 0.0312 | 1.0999 | 0.2000 | 5.0000 | 6.9503 |

**Video retrieval** is the share of sampled clips whose prompt was recognised best among all the prompts (chance is 0.0312).

**eps-MSE** is the noise-prediction error on real clips, measured through the training pipeline. The trivial predictor — predicting zero noise — scores 1.0, so anything below that beats doing nothing.

**Noise retrieval** is the share of real clips whose own caption the model prefers over the other captions, measured on the same noisy latents the model was trained on.
