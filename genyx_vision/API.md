# GENYX Vision inference API (`v1`)

This is the contract GENYX Vision offers to whatever will call it. It is
written down now, before any platform is wired to it, so that the integration
is a decision rather than an accident.

**Nothing in this document modifies the ETERNYX Universe, the ETERNYX Agent or
NeverWritten.** Those are production platforms; this file only describes what
GENYX Vision would answer if they called it. When — and if — a platform is
ready, the call is one HTTP request.

## Endpoints

### `GET /v1/health`

Liveness and the limits of the service.

```json
{
  "status": "ok",
  "version": "v1",
  "limits": { "width_max": 1920, "frames_max": 121, "...": "..." }
}
```

### `POST /v1/videos`

Generates one clip. The call is blocking: on a free GPU a clip takes minutes,
and a queue would add state without adding value.

**Request**

| field | type | default | meaning |
|---|---|---|---|
| `prompt` | string | required | the text to generate from |
| `negative_prompt` | string | `""` | what to avoid |
| `width` | int | 832 | must be a multiple of 16 |
| `height` | int | 480 | must be a multiple of 16 |
| `num_frames` | int | 49 | between 5 and 121 |
| `steps` | int | 30 | between 4 and 100 |
| `guidance` | float | 5.0 | between 1.0 and 15.0 |
| `seed` | int | 0 | the same seed gives the same clip |
| `fps` | int | 16 | playback rate of the returned file |
| `preset` | string | `wan-1.3b-t2v` | which foundation to use |
| `adapter` | string | `null` | path to a LoRA adapter |
| `measure` | bool | `true` | compute the CLIP score of the result |
| `quality` | string | `standard` | `draft`, `standard`, `cinematic`, `ultra` or `custom` |
| `enhance_prompt` | bool | `true` | expand the prompt with camera, light and texture clauses |
| `image` | string | `null` | a still frame to animate, as a path or a data URL |

`quality` sets the sampling effort and the second pass over the frames:

| quality | steps | guidance | what happens to the frames |
|---|---|---|---|
| `draft` | 16 | 4.0 | nothing, the raw sampler output |
| `standard` | 30 | 5.0 | flicker suppression, a sharpen, a gentle grade |
| `cinematic` | 50 | 5.5 | the same plus a fuller grade and a two-times upscale |
| `ultra` | 60 | 6.0 | the same plus film grain and the heaviest sharpen |
| `custom` | as sent | as sent | nothing, the raw sampler output |

A `steps` or `guidance` value in the request wins over the quality preset.
`enhance_prompt` expands the prompt with the shot, lens, light and texture a
camera operator would have chosen; the expanded text is returned as
`effective_prompt` so a caller can see exactly what the model was asked for.
The negative prompt is always combined with the defaults that keep blur,
artefacts and watermarks out of the clip.

`image` starts the clip from a still frame instead of from nothing. A data
URL (`data:image/png;base64,...`) or a path to an image file are both
accepted. When one is given, the request is served by the image-to-video
foundation (Wan2.1-I2V-14B) because the text-to-video pipelines have no
image input at all; the rest of the request — the prompt, the quality, the
seed — works exactly as it does for text-to-video.

```bash
curl -X POST http://127.0.0.1:8765/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "a lighthouse beam sweeps through heavy fog at night",
       "width": 480, "height": 832, "num_frames": 49, "seed": 7}'
```

**Response**

```json
{
  "request_id": "3f9c1a04b7d24e11",
  "status": "completed",
  "version": "v1",
  "created_at": 1767000000.0,
  "video_path": "genyx_vision/outputs/api/3f9c1a04b7d24e11.mp4",
  "video_bytes": 1843201,
  "mime_type": "video/mp4",
  "seed": 7,
  "prompt": "a lighthouse beam sweeps through heavy fog at night",
  "effective_prompt": "a lighthouse beam sweeps through heavy fog at night, low-key shot, ...",
  "quality": "cinematic",
  "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "adapter": "",
  "measurements": {
    "seconds": 214.5,
    "seconds_per_step": 7.15,
    "peak_vram_gb": 9.84,
    "steps": 30,
    "frames": 49,
    "resolution": [832, 480],
    "clip_score": 0.2712,
    "recoveries": []
  },
  "error": null,
  "attribution": "Generated with GENYX Vision, which fine-tunes the pretrained open-weight video foundation Wan2.1 (Alibaba, Apache-2.0)."
}
```

**Failure** returns the same shape with `status: "failed"` and `error` set.
A request that violates the limits returns HTTP 400 with
`{"error": ..., "field": ..., "status": 400}`.

## Why the measurements are part of the answer

Every response carries what the generation actually cost: wall time, seconds
per step, peak VRAM, the resolution and frame count that were used, and any
recovery the OOM ladder applied (`recoveries`). A caller that is paying for
compute — or that has to plan a render queue — needs those numbers, and
guessing them afterwards is how budgets go wrong.

The `recoveries` list is deliberately visible: if a clip was produced at a
lower resolution than requested, the caller can see it.

## Determinism

`seed` fixes the sampling noise. The same prompt, seed and configuration
produce the same clip on the same hardware. Different hardware or a different
diffusers version can produce a different clip from the same seed, so a
reproduction should record `model`, `adapter` and the measurements too.

## Attribution

The `attribution` field is part of every response, and the weights are
Alibaba's under Apache-2.0. A caller that republishes the video should keep
that attribution. Clips produced without an adapter are the unmodified
upstream model's output; clips produced with one are a GENYX Vision
fine-tune, and the two should never be described as the same thing.

## Reference server

```bash
python3 -m genyx_vision.api --prompt "a lighthouse at night" --width 480 --height 832
python3 -m genyx_vision.api --host 0.0.0.0 --port 8765   # serve
```

The server is standard-library only and is meant for exercising the
contract, not for production traffic.
