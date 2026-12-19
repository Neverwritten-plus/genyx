# GENYX Core — checkpoint comparison

| checkpoint | CLIP | consistency | motion | sharpness | contrast | blank | retrieval | s/clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step9000 | 0.2189 | 0.9066 | 50.0954 | 17.6091 | 76.3785 | 0.0000 | 0.1250 | 8.0946 |
| step9500 | 0.2165 | 0.9068 | 49.7220 | 18.1705 | 74.0167 | 0.0000 | 0.0000 | 7.0584 |
| step9615 | 0.2159 | 0.9064 | 49.6612 | 18.2765 | 73.5187 | 0.0000 | 0.0000 | 6.9580 |
| step60k | 0.2215 | 0.8269 | 57.5739 | 16.3211 | 75.2136 | 0.0000 | 0.1250 | 6.9891 |
| untrained | 0.2123 | 0.9110 | 76.7501 | 30.1522 | 84.3528 | 0.0000 | 0.1250 | 7.1601 |

Prompt adherence is the CLIP similarity between the frames and the prompt. Retrieval is the share of clips whose prompt was recognised best among all the prompts (chance is 0.125).
