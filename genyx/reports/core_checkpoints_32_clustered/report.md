# GENYX Core — checkpoint comparison

| checkpoint | CLIP | consistency | motion | flicker | sharpness | contrast | blank | caption acc | acc CI low | acc CI high | acc p | eps-MSE | noise retrieval | noise rank | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9615 | 0.2117 | 0.8942 | 38.1608 | 4.7084 | 13.8670 | 57.8700 | 0.0000 | 0.3667 | 0.1000 | 0.6333 | 0.1004 | 0.4439 | 0.5000 | 2.7000 | 7.4348 |
| step60k | 0.2153 | 0.8189 | 50.4111 | 12.0494 | 14.2409 | 66.0846 | 0.0000 | 0.6333 | 0.4000 | 0.8667 | 0.0095 | 0.3872 | 0.5000 | 2.0000 | 7.2243 |
| untrained | 0.2103 | 0.8952 | 66.5737 | 7.8152 | 25.4070 | 76.4930 | 0.0000 | 0.2333 | 0.0333 | 0.5333 | 0.4428 | 1.0999 | 0.2000 | 5.0000 | 7.3363 |

**Caption acc** is the share of real clips whose own caption the model prefers over the other captions, measured in latent space. The interval is a bootstrap over the *clips*, because the repeated trials on one clip are not independent observations; **acc p** is the randomisation test on the clip-level accuracies. This is the number that says whether the model reads its prompt.

**eps-MSE** is the noise-prediction error on real clips, measured through the training pipeline. The trivial predictor — predicting zero noise — scores 1.0, so anything below that beats doing nothing.

**Noise retrieval** is the same retrieval measured at a single timestep, kept because it was the earlier report's headline number.
