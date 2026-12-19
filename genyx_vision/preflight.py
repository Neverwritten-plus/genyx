"""Preflight checks before a GPU run.

Every one of these has bitten a real run: a T4 without BF16, a disk that
filled mid-training, a diffusers version without the pipeline, a machine with
too little RAM to hold the text encoder offloaded.

The checks are cheap, they run in seconds, and they produce a report that can
be pasted into a notebook or a CI log.

Usage:
    python3 -m genyx_vision.preflight --preset wan-1.3b-t2v
    python3 -m genyx_vision.preflight --preset wan-1.3b-smoke --json
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

#: What a preset needs to run at all, and what it needs to be comfortable.
VRAM_REQUIRED_GB = {"smoke": 6.0, "standard": 10.0, "heavy": 14.0}


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail
    detail: str
    remedy: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "remedy": self.remedy,
        }


@dataclass
class PreflightReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(check.status == "fail" for check in self.checks)

    @property
    def warnings(self) -> list[Check]:
        return [check for check in self.checks if check.status == "warn"]

    def add(self, name: str, status: str, detail: str, remedy: str = "") -> None:
        self.checks.append(Check(name, status, detail, remedy))

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [check.as_dict() for check in self.checks],
        }

    def render(self) -> str:
        lines = []
        for check in self.checks:
            mark = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}[check.status]
            lines.append(f"[{mark}] {check.name}: {check.detail}")
            if check.remedy and check.status != "pass":
                lines.append(f"       -> {check.remedy}")
        lines.append("")
        lines.append("preflight: " + ("OK" if self.ok else "BLOCKED"))
        return "\n".join(lines)


def check_gpu(report: PreflightReport, preset: str) -> None:
    """GPU presence, VRAM and the precision the run will actually use."""

    from .precision import describe_hardware, select_precision

    hardware = describe_hardware()
    policy = select_precision()

    # The precision is reported even without a GPU: it explains what the run
    # *would* use, and on a CPU it is the reason the run is slow.
    report.add(
        "precision",
        "pass",
        f"{policy.dtype_name} ({policy.reason})",
        "; ".join(policy.warnings),
    )

    if not hardware["cuda_available"]:
        report.add(
            "gpu",
            "fail",
            "no CUDA device is visible",
            "GENYX Vision needs a GPU; use a free Colab T4 or a Kaggle GPU session",
        )
        return

    required = VRAM_REQUIRED_GB["smoke"] if "smoke" in preset else VRAM_REQUIRED_GB["standard"]
    total = hardware["total_vram_gb"]

    status = "pass" if total >= required else "warn"
    remedy = ""
    if status == "warn":
        remedy = (
            "use the smoke preset (416x240, 17 frames, 20 steps) or enable CPU offload"
        )
    report.add(
        "gpu",
        status,
        f"{hardware['device_name']}, {total:.1f} GB VRAM, "
        f"compute capability {hardware['capability'][0]}.{hardware['capability'][1]}",
        remedy,
    )


def check_memory(report: PreflightReport) -> None:
    """System RAM, which is what the offloaded weights live in."""

    try:
        memory = _system_memory()
    except Exception as error:  # pragma: no cover - platform dependent
        report.add("system_ram", "warn", f"could not read the memory info: {error}")
        return

    total_gb = memory["total_gb"]
    available_gb = memory["available_gb"]
    # The umT5-XXL text encoder is ~11 GB in bf16 and is offloaded to RAM.
    status = "pass" if available_gb >= 12.0 else "warn"
    remedy = ""
    if status == "warn":
        remedy = (
            "the text encoder needs ~11 GB of RAM to sit in; "
            "free memory or use a machine with more"
        )
    report.add(
        "system_ram",
        status,
        f"{available_gb:.1f} GB available of {total_gb:.1f} GB",
        remedy,
    )


def _system_memory() -> dict:
    try:
        page_size = 4096
        with open("/proc/meminfo") as handle:
            fields = {
                line.split(":")[0]: int(line.split()[1]) * 1024
                for line in handle
                if ":" in line
            }
        total = fields.get("MemTotal", 0)
        available = fields.get("MemAvailable", fields.get("MemFree", 0))
        return {
            "total_gb": total / 1e9,
            "available_gb": available / 1e9,
        }
    except OSError:
        usage = shutil.disk_usage(".")
        return {"total_gb": 0.0, "available_gb": usage.free / 1e9}


def check_disk(report: PreflightReport, model_dir: str | None, required_gb: float) -> None:
    """Free space where the weights and the outputs will land."""

    target = Path(model_dir) if model_dir else Path("/content")
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent

    usage = shutil.disk_usage(probe)
    free_gb = usage.free / 1e9
    status = "pass" if free_gb >= required_gb else "fail"
    remedy = ""
    if status == "fail":
        remedy = (
            f"the model needs about {required_gb:.0f} GB; "
            "point --model-dir at a bigger disk or use Kaggle, which has more room"
        )
    report.add(
        "disk",
        status,
        f"{free_gb:.1f} GB free on {probe}",
        remedy,
    )


def check_dependencies(report: PreflightReport, preset: str) -> None:
    """Import the stack and confirm the pipeline class exists."""

    problems: list[str] = []
    versions: dict[str, str] = {}

    for module_name, minimum in (
        ("torch", (2, 6)),
        ("diffusers", (0, 35)),
        ("transformers", (4, 49)),
        ("accelerate", (1, 3)),
        ("peft", (0, 14)),
    ):
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "unknown")
            versions[module_name] = version
            if version != "unknown":
                parsed = _version_tuple(version)
                if parsed and parsed < minimum:
                    problems.append(f"{module_name} {version} is older than the required {minimum}")
        except ImportError as error:
            problems.append(f"{module_name} is not installed ({error})")

    if problems:
        report.add(
            "dependencies",
            "fail",
            "; ".join(problems),
            "pip install -r genyx_vision/requirements-gpu.txt",
        )
        return

    try:
        from .config import get_config
        from .pipeline import PIPELINE_CLASSES

        config = get_config(preset)
        if config.facts.pipeline_class not in PIPELINE_CLASSES:
            report.add(
                "dependencies",
                "fail",
                f"no loader for the {config.facts.pipeline_class} pipeline",
            )
            return
    except Exception as error:
        report.add("dependencies", "fail", f"the preset {preset!r} failed to load: {error}")
        return

    report.add(
        "dependencies",
        "pass",
        ", ".join(f"{name} {value}" for name, value in versions.items()),
    )


def _version_tuple(version: str) -> tuple[int, ...] | None:
    parts = []
    for chunk in version.split("+")[0].split("."):
        digits = "".join(character for character in chunk if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def run_preflight(preset: str = "wan-1.3b-t2v", model_dir: str | None = None) -> PreflightReport:
    """Run every check and return the report."""

    from .config import get_config

    report = PreflightReport()
    config = get_config(preset)

    check_dependencies(report, preset)
    check_gpu(report, preset)
    check_memory(report)
    # The weights are the biggest thing on disk; the smoke preset still needs
    # the same download, only less compute.
    check_disk(report, model_dir, required_gb=48.0)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight checks for GENYX Vision")
    parser.add_argument("--preset", default="wan-1.3b-t2v")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_preflight(args.preset, args.model_dir)

    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(report.render())
    raise SystemExit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
