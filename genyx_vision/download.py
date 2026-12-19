"""Fetch the foundation weights without downloading the same thing twice.

The Hub repositories for the video foundations carry several copies of the
same tensors: an fp32 set, an fp16 set, sometimes a `.bin` next to the
`.safetensors`, and the original single-file checkpoint alongside the
sharded one. For Wan2.1-T2V-1.3B-Diffusers the repository is ~45 GB, and a
good part of that is formats this engine never loads.

`plan_download` works out which files are actually needed and which are
redundant, before a single byte is fetched.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

#: Files that are always needed.
KEEP_SUFFIXES = (".json", ".txt", ".model", ".tiktoken", ".jinja")

#: Weight formats the engine never loads.
IGNORE_SUFFIXES = (
    ".bin",
    ".pth",
    ".ckpt",
    ".onnx",
    ".msgpack",
    ".h5",
    ".gguf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
)

#: Precision markers that appear in a file name.
VARIANT_MARKERS = ("fp16", "bf16", "fp32")


@dataclass
class DownloadPlan:
    """What to fetch and what to skip."""

    repo_id: str
    keep: list[str] = field(default_factory=list)
    ignore: list[str] = field(default_factory=list)
    reason: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "repo_id": self.repo_id,
            "keep": sorted(self.keep),
            "ignore": sorted(self.ignore),
            "reasons": self.reason,
        }


def _base_name(name: str) -> str:
    """Strip the precision marker from a file name."""

    stem = Path(name).name
    for marker in VARIANT_MARKERS:
        stem = stem.replace(f".{marker}", "")
    return stem.lower()


def plan_download(files: list[str], repo_id: str = "", prefer: str = "fp16") -> DownloadPlan:
    """Work out the smallest set of files that still loads the model.

    `prefer` names the precision variant to keep when a repository offers
    several copies of the same tensor. Files that are not weights (configs,
    tokenizers) are always kept.
    """

    plan = DownloadPlan(repo_id=repo_id)

    weights: dict[str, list[str]] = {}
    for name in files:
        lowered = name.lower()
        if lowered.endswith(IGNORE_SUFFIXES):
            plan.ignore.append(name)
            plan.reason[name] = "an alternative weight format this engine never loads"
            continue
        if lowered.endswith(KEEP_SUFFIXES):
            plan.keep.append(name)
            continue
        if not lowered.endswith(".safetensors"):
            plan.ignore.append(name)
            plan.reason[name] = "not a weight or a config file"
            continue
        weights.setdefault(_base_name(name), []).append(name)

    for base, candidates in weights.items():
        if len(candidates) == 1:
            plan.keep.append(candidates[0])
            continue

        # Several copies of the same tensor: keep the preferred precision.
        chosen = None
        for marker in (prefer, "fp16", "bf16", "fp32"):
            for candidate in candidates:
                if f".{marker}" in candidate.lower():
                    chosen = candidate
                    break
            if chosen:
                break
        if chosen is None:
            chosen = sorted(candidates)[0]

        plan.keep.append(chosen)
        for candidate in candidates:
            if candidate != chosen:
                plan.ignore.append(candidate)
                plan.reason[candidate] = (
                    f"a duplicate of {Path(chosen).name} in another precision"
                )

    return plan


def fetch(
    repo_id: str,
    destination: str | Path,
    prefer: str = "fp16",
    token: str | None = None,
    revision: str | None = None,
) -> dict:
    """Download the weights for a repository, skipping the redundant copies.

    Returns a report with the files kept, the files skipped and the size on
    disk afterwards.
    """

    from huggingface_hub import HfApi, snapshot_download

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    info = api.model_info(repo_id, revision=revision)
    files = [sibling.rfilename for sibling in info.siblings]

    plan = plan_download(files, repo_id=repo_id, prefer=prefer)
    print(f"[genyx-vision] keeping {len(plan.keep)} files, skipping {len(plan.ignore)}")

    path = snapshot_download(
        repo_id,
        local_dir=str(destination),
        allow_patterns=plan.keep,
        revision=revision,
        max_workers=8,
        token=token,
    )

    size_bytes = sum(
        file.stat().st_size for file in destination.rglob("*") if file.is_file()
    )
    report = {
        "repo_id": repo_id,
        "path": str(path),
        "kept": sorted(plan.keep),
        "skipped": sorted(plan.ignore),
        "size_gb": size_bytes / 1e9,
    }
    (destination / "genyx_vision_download.json").write_text(json.dumps(report, indent=2))
    print(f"[genyx-vision] downloaded {size_bytes / 1e9:.1f} GB to {destination}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the GENYX Vision weights")
    parser.add_argument("--preset", default="wan-1.3b-t2v")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--destination", default="/content/models")
    parser.add_argument("--prefer", default="fp16", choices=list(VARIANT_MARKERS))
    parser.add_argument("--plan-only", action="store_true", help="list the files, fetch nothing")
    args = parser.parse_args()

    from .config import get_config

    repo_id = args.repo_id or get_config(args.preset).repo_id

    if args.plan_only:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id)
        files = [sibling.rfilename for sibling in info.siblings]
        plan = plan_download(files, repo_id=repo_id, prefer=args.prefer)
        print(json.dumps(plan.as_dict(), indent=2))
        return

    fetch(repo_id, Path(args.destination) / Path(repo_id).name, prefer=args.prefer)


if __name__ == "__main__":
    main()
