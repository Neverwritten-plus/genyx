# HONEY Core — checkpoint comparison

| checkpoint | CLIP | consistency | motion | sharpness | contrast | blank | retrieval | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9615 | 0.2136 | 0.9125 | 49.0671 | 20.5000 | 72.9045 | 0.0000 | 0.0312 | 6.8895 |
| step60k | 0.2182 | 0.8338 | 64.7966 | 19.1154 | 79.7534 | 0.0000 | 0.0312 | 6.9892 |
| untrained | 0.2126 | 0.9155 | 73.2032 | 29.6623 | 84.6534 | 0.0000 | 0.0312 | 6.7806 |

Prompt adherence is the CLIP similarity between the frames and the prompt. Retrieval is the share of clips whose prompt was recognised best among all the prompts (chance is 0.031).
