# GENYX Core — checkpoint comparison

| checkpoint | CLIP | consistency | motion | flicker | sharpness | contrast | blank | video retrieval | eps-MSE | noise retrieval | noise rank | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9615 | 0.2117 | 0.8942 | 38.1608 | 4.7084 | 13.8670 | 57.8700 | 0.0000 | 0.0312 | 0.4439 | 0.5000 | 2.7000 | 7.7731 |
| step60k | 0.2153 | 0.8189 | 50.4111 | 12.0494 | 14.2409 | 66.0846 | 0.0000 | 0.0312 | 0.3872 | 0.5000 | 2.0000 | 7.6816 |
| untrained | 0.2103 | 0.8952 | 66.5737 | 7.8152 | 25.4070 | 76.4930 | 0.0000 | 0.0312 | 1.0999 | 0.2000 | 5.0000 | 7.3283 |

**Video retrieval** is the share of sampled clips whose prompt was recognised best among all the prompts (chance is 0.0312).

**eps-MSE** is the noise-prediction error on real clips, measured through the training pipeline. The trivial predictor — predicting zero noise — scores 1.0, so anything below that beats doing nothing.

**Noise retrieval** is the share of real clips whose own caption the model prefers over the other captions, measured on the same noisy latents the model was trained on.
