# HONEY → GENYX migration

The project was renamed from **HONEY** to **GENYX**. This document records
what changed, what deliberately did not, and how to keep working against
either name.

## The rule that governed every change

**Nothing that identifies a model, a checkpoint, a dataset or a published
artefact was renamed.** Weights, checkpoints, latent statistics, dataset
versions, Kaggle slugs, Drive paths and PEFT adapter keys keep their exact
names. Only *namespaces we own* — import paths, package directories, route
names, file names inside our own source tree — were changed.

A checkpoint trained before the rename loads in exactly the same way after
it. Nothing was retrained.

## Python

| before | after |
|---|---|
| `honey/` | `genyx/` |
| `honey_vision/` | `genyx_vision/` |
| `import honey.data.dataset` | `import genyx.data.dataset` |
| `import honey_vision.api` | `import genyx_vision.api` |
| `python3 -m honey.sample` | `python3 -m genyx.sample` |

The old names still work. `honey/__init__.py` and `honey_vision/__init__.py`
install a meta-path alias finder (`genyx/_compat.py`) that resolves
`honey.<anything>` to `genyx.<anything>`, plus a PEP-562 `__getattr__` proxy
for package-level attributes:

```python
import honey, genyx

assert honey.data.dataset is genyx.data.dataset   # the same module object
```

`python3 -m honey.runner status` works too — the alias loader mirrors the
canonical module's `origin` so `sys.argv[0]` is set correctly.

### Environment variables

`genyx_vision/compat.py` reads the new name first and falls back to the old:

| new | old |
|---|---|
| `GENYX_COLAB_URL` | `HONEY_COLAB_URL` |
| `GENYX_STATE_DIR` | `HONEY_STATE_DIR` |
| `GENYX_RUN_TOKEN` | `HONEY_RUN_TOKEN` |
| `GENYX_PYTHON` | `HONEY_PYTHON` |
| `GENYX_THREADS` | `HONEY_THREADS` |
| `GENYX_VISION_MODEL_DIR` | `HONEY_VISION_MODEL_DIR` |

### Paths on disk

`genyx/paths.py` is the single place that knows about the rename. It holds
the canonical package directory, the repository root, the list of renamed
directories, and the resolvers `resolve_path`, `resolve_legacy_path`,
`remap_config_path` and `default_path`. Checkpoint lookups try the new
location first and fall back to the old one, so a checkout that still has
`honey/checkpoints/` keeps working.

## Web app

| before | after |
|---|---|
| `POST /api/honey` | `POST /api/genyx` |
| `GET /api/honey/status` | `GET /api/genyx/status` |
| `POST /api/honey-vision` | `POST /api/genyx-vision` |
| `GET /api/honey-vision/status` | `GET /api/genyx-vision/status` |
| `POST /api/honey-vision/colab` | `POST /api/genyx-vision/colab` |
| `POST /api/honey-vision/space` | `POST /api/genyx-vision/space` |
| `GET /api/honey-vision/acceptance` | `GET /api/genyx-vision/acceptance` |

**The old routes are still live.** They are thin re-exports of the new ones,
so any bookmark, script or saved notebook that calls `/api/honey` keeps
working. The app itself now calls the new paths.

The component files were renamed too
(`honey-home.tsx` → `genyx-home.tsx` and friends); the exported symbols are
`GenyxHome`, `GenyxStudio` and `GenyxVisionStudio`.

### Response headers

The old `X-Honey-*` headers are still emitted, and every one of them is
mirrored to an `X-Genyx-*` twin by `src/lib/brand-headers.ts`:

```
X-Honey-Bytes: 184320        X-Genyx-Bytes: 184320
X-Honey-Gate: passed         X-Genyx-Gate: passed
X-Honey-Quality: standard     X-Genyx-Quality: standard
```

## What deliberately did **not** change

These are load-bearing. Renaming them would break a working model, a
published dataset, or a running job.

* **PEFT adapter keys.** The adapter config key stays `"honey_vision"`.
  Renaming it would invalidate every saved adapter.
* **Kaggle slugs.** `honeyvisionmodel/honey-vision-worker` and the dataset
  versions built on it are published and referenced by the notebooks.
* **Drive paths.** `/content/drive/MyDrive/honey` and
  `/content/drive/MyDrive/honey_vision` are where a user's training run and
  its weights live.
* **Cache paths.** `~/.cache/honey/*` holds the Colab worker registry.
* **Checkpoint filenames.** `diffusion_last.pt`, `vae_last.pt`,
  `clip_text_stats.npz`, `latent_stats.npz` — all unchanged.
* **The `X-Honey-*` headers**, as described above.
* **Historical notes.** `genyx/CHECKPOINTS.md` and the report directories
  keep their archival references, including the attribution of the Wan
  backbone, because those describe what actually happened.

## Frontend

* The palette moved from the old amber/aurora theme to the GENYX palette —
  Cosmic Teal `#008FBA`, Intelligence Blue `#3764DB`, Genesis Violet
  `#8C45CF` — with a full light/dark parity. See
  [`DESIGN_SYSTEM.md`](DESIGN_SYSTEM.md).
* Brand artwork is derived from the approved master logo
  (`.ideavo-attachments/GENYX-Logo-Color.png`) by `scripts/build-brand.mjs`.
  The master is the source of truth; the script only crops and derives.

## Repository slug

The GitHub repository moved from `Neverwritten-plus/honey` to
`Neverwritten-plus/genyx`.

| | |
|---|---|
| current clone URL | `https://github.com/Neverwritten-plus/genyx.git` |
| legacy clone URL | `https://github.com/Neverwritten-plus/honey.git` — still resolves through GitHub's redirect |
| current API URL | `https://api.github.com/repos/Neverwritten-plus/genyx` |
| legacy API URL | `https://api.github.com/repos/Neverwritten-plus/honey` — still resolves |

The legacy slug was kept working deliberately: old clone URLs, CI configs and
saved notebook cells keep pointing at the same repository. The notebooks in
this repo try the new slug first and fall back to the old one, so a clone
works whether or not the redirect is in place.

To move a local checkout's remote to the current name:

```bash
scripts/sync_remote.sh          # updates origin if the new slug is live
scripts/sync_remote.sh --check  # reports which slug answers, changes nothing
```

The script never deletes a remote, never rewrites history and never touches
tags. It is safe to run repeatedly.

**Kaggle slugs did not change.** `honeyvisionmodel/honey-core-train`,
`honeyvisionmodel/honey-vision-worker` and `honeyvisionmodel/honey-vision-lora`
are published kernel identities; only their display titles moved to GENYX.
Renaming a Kaggle kernel breaks the attachment between a dataset and the
kernel that consumes it, so the ids stay as they are.

## For downstream users

Nothing breaks. If you import `honey`, keep importing `honey`. If you want
the new names, change one import. If you have a script that shells out to
`python3 -m honey.sample`, keep it.
