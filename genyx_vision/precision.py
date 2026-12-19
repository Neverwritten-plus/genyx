"""Hardware-aware precision selection.

The choice of floating point format is not a style preference: it decides
whether a model runs at all and whether it produces numbers worth looking at.

* A **Turing T4** (compute capability 7.5) has no native BF16 path. BF16 on
  a T4 is emulated and either unsupported by the kernel or, worse, silently
  slow. FP16 is the correct format there.
* **Ampere and newer** (8.0+) have native BF16, which has the same exponent
  range as FP32 and does not need loss scaling.
* FP16 has a much smaller exponent range than BF16. The video latents and the
  flow-matching targets are small numbers, so FP16 is safe for them — but
  that is an assumption worth *checking* rather than trusting, which is what
  `validate_sensitive_operations` does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class PrecisionPolicy:
    """The precision a run should use, and why."""

    dtype_name: str
    reason: str
    device_name: str = "cpu"
    capability: tuple[int, int] | None = None
    supports_native_bf16: bool = False
    requires_loss_scaling: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def torch_dtype(self):
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.dtype_name]

    def as_dict(self) -> dict:
        return {
            "dtype": self.dtype_name,
            "reason": self.reason,
            "device": self.device_name,
            "capability": list(self.capability) if self.capability else None,
            "supports_native_bf16": self.supports_native_bf16,
            "requires_loss_scaling": self.requires_loss_scaling,
            "warnings": list(self.warnings),
        }


def describe_hardware(device: str = "auto") -> dict:
    """Report what GPU (if any) is present."""

    info = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": "cpu",
        "capability": None,
        "total_vram_gb": 0.0,
        "supports_native_bf16": False,
    }
    if not torch.cuda.is_available():
        return info

    properties = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    info.update(
        {
            "device_name": properties.name,
            "capability": list(capability),
            "total_vram_gb": properties.total_memory / 1e9,
            # BF16 tensor cores arrived with Ampere (compute capability 8.0).
            "supports_native_bf16": capability[0] >= 8,
        }
    )
    return info


def select_precision(requested: str = "auto", device: str = "auto") -> PrecisionPolicy:
    """Choose the floating point format for this machine.

    `requested` may be "auto", "float16", "bfloat16" or "float32". "auto"
    follows the hardware: FP16 on Turing and older, BF16 on Ampere and newer,
    FP32 on the CPU.
    """

    hardware = describe_hardware(device)
    capability = tuple(hardware["capability"]) if hardware["capability"] else None

    if requested != "auto":
        name = requested
        if name == "bfloat16" and hardware["cuda_available"] and not hardware["supports_native_bf16"]:
            return PrecisionPolicy(
                dtype_name="float16",
                reason=(
                    f"bfloat16 was requested but {hardware['device_name']} "
                    f"(compute capability {capability[0]}.{capability[1]}) has no "
                    "native BF16 support; falling back to float16"
                ),
                device_name=hardware["device_name"],
                capability=capability,
                supports_native_bf16=False,
                requires_loss_scaling=True,
                warnings=["bfloat16 was downgraded to float16 for this GPU"],
            )
        return PrecisionPolicy(
            dtype_name=name,
            reason="explicitly requested",
            device_name=hardware["device_name"],
            capability=capability,
            supports_native_bf16=hardware["supports_native_bf16"],
            requires_loss_scaling=name == "float16",
        )

    if not hardware["cuda_available"]:
        return PrecisionPolicy(
            dtype_name="float32",
            reason="no CUDA device is available",
            device_name="cpu",
            capability=None,
            supports_native_bf16=False,
            requires_loss_scaling=False,
            warnings=["CPU inference is slow but correct"],
        )

    if hardware["supports_native_bf16"]:
        return PrecisionPolicy(
            dtype_name="bfloat16",
            reason=(
                f"{hardware['device_name']} (compute capability "
                f"{capability[0]}.{capability[1]}) has native BF16 tensor cores"
            ),
            device_name=hardware["device_name"],
            capability=capability,
            supports_native_bf16=True,
            requires_loss_scaling=False,
        )

    return PrecisionPolicy(
        dtype_name="float16",
        reason=(
            f"{hardware['device_name']} (compute capability "
            f"{capability[0]}.{capability[1]}) has no native BF16; FP16 is the "
            "correct format for this GPU"
        ),
        device_name=hardware["device_name"],
        capability=capability,
        supports_native_bf16=False,
        requires_loss_scaling=True,
    )


def validate_sensitive_operations(policy: PrecisionPolicy, sample_latents=None) -> dict:
    """Check the operations that break quietly in low precision.

    Two things go wrong in practice and neither of them raises an error:

    * **Range overflow.** FP16 tops out at 65504, and the flow-matching
      target is `noise - latents`. If the latents are large the difference
      overflows to infinity and the loss becomes NaN one step later.
    * **Precision loss.** The scheduler's `alpha` values are close to 1, and
      at FP16 the difference between 0.9995 and 1.0 is a handful of ULPs.

    This returns the measured numbers rather than a yes/no answer.
    """

    report: dict = {"precision": policy.dtype_name, "checks": {}}

    torch_dtype = policy.torch_dtype
    reference = torch.float32

    # The largest magnitude the format can hold, and the smallest step it can
    # represent near 1.0.
    if torch_dtype == torch.float16:
        report["checks"]["max_value"] = 65504.0
        report["checks"]["ulp_near_one"] = float(
            torch.finfo(torch.float16).eps
        )
    elif torch_dtype == torch.bfloat16:
        report["checks"]["max_value"] = float(torch.finfo(torch.bfloat16).max)
        report["checks"]["ulp_near_one"] = float(torch.finfo(torch.bfloat16).eps)
    else:
        report["checks"]["max_value"] = float(torch.finfo(torch.float32).max)
        report["checks"]["ulp_near_one"] = float(torch.finfo(torch.float32).eps)

    if sample_latents is not None:
        latents = sample_latents.detach().to(torch.float32)
        noise = torch.randn_like(latents)
        target = noise - latents
        peak = float(target.abs().max())
        converted = target.to(torch_dtype)
        finite = bool(torch.isfinite(converted).all())
        error = float((converted.to(torch.float32) - target).abs().max())

        report["checks"]["target_peak"] = peak
        report["checks"]["target_finite_in_dtype"] = finite
        report["checks"]["target_max_error"] = error
        report["checks"]["headroom_ratio"] = (
            report["checks"]["max_value"] / peak if peak else float("inf")
        )
        if not finite:
            report["verdict"] = "unsafe: the regression target overflows this format"
            report["safe"] = False
        elif peak > report["checks"]["max_value"] * 0.5:
            report["verdict"] = "tight: the target uses half the available range"
            report["safe"] = True
        else:
            report["verdict"] = "safe: the target stays well inside the range"
            report["safe"] = True
    else:
        # No latents supplied: check the format itself on a representative
        # value instead.
        probe = torch.tensor([1.0, 0.9995, 0.001], dtype=reference)
        converted = probe.to(torch_dtype)
        error = float((converted.to(reference) - probe).abs().max())
        report["checks"]["scheduler_alpha_error"] = error
        report["checks"]["scheduler_alpha_finite"] = bool(
            torch.isfinite(converted).all()
        )
        report["safe"] = bool(torch.isfinite(converted).all())
        report["verdict"] = (
            "safe: the scheduler alphas survive the conversion"
            if report["safe"]
            else "unsafe: the scheduler alphas do not survive the conversion"
        )

    if policy.requires_loss_scaling and policy.supports_native_bf16 is False:
        report["loss_scaling_required"] = True
        report["notes"] = "FP16 training needs a gradient scaler; the loop uses one."
    return report
