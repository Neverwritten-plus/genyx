"""Registry of the pretrained video foundations GENYX Vision can build on.

Every entry records the facts that decide whether a model is usable here:
licence (including any commercial-use threshold), parameter count, the
inference and fine-tuning memory floor, which diffusers pipeline implements
it, and where the numbers come from.

The weights are **not** ours. GENYX Vision fine-tunes a pretrained foundation
and must always be described that way — see `MODEL_CARD.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelFacts:
    """What is publicly documented about one pretrained video model."""

    key: str
    name: str
    repo_id: str
    pipeline_class: str
    license: str
    commercial_use: str
    parameters: str
    weight_size: str
    inference_vram: str
    finetune_vram: str
    native_resolution: str
    native_frames: str
    native_fps: str
    quality: str
    supports_t2v: bool
    supports_i2v: bool
    lora_support: str
    notes: str
    sources: tuple[str, ...] = field(default=())

    @property
    def free_gpu_viable(self) -> bool:
        return "yes" in self.inference_vram.lower() or "gb" in self.inference_vram.lower()


REGISTRY: dict[str, ModelFacts] = {
    "wan-1.3b-t2v": ModelFacts(
        key="wan-1.3b-t2v",
        name="Wan2.1 T2V 1.3B",
        repo_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        pipeline_class="WanPipeline",
        license="Apache-2.0",
        commercial_use=(
            "Permissive. The model card states no rights are claimed over generated "
            "content; the user is responsible for misuse."
        ),
        parameters="1.42B",
        weight_size="~45 GB diffusers repo (incl. 22.7 GB umT5-XXL text encoder)",
        inference_vram="8.19 GB (bf16, no offload)",
        finetune_vram="not published; LoRA with rank 32 is documented",
        native_resolution="480x832",
        native_frames="81 (5 s)",
        native_fps="16",
        quality="VBench total 83.96 (quality 84.92, semantic 80.10), paper 2025-03-20",
        supports_t2v=True,
        supports_i2v=False,
        lora_support=(
            "diffusers can load Wan LoRAs (WanLoraLoaderMixin) but ships no Wan training "
            "script; DiffSynth-Studio documents a Wan LoRA recipe "
            "(--lora_base_model dit --lora_target_modules q,k,v,o,ffn.0,ffn.2 --lora_rank 32)"
        ),
        notes=(
            "The only strong open model that fits a 16 GB free GPU with a permissive "
            "licence. 720P exists but the model card says 480P is more stable."
        ),
        sources=(
            "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            "https://github.com/Wan-Video/Wan2.1",
            "https://arxiv.org/html/2503.20314v2",
        ),
    ),
    "wan-14b-i2v": ModelFacts(
        key="wan-14b-i2v",
        name="Wan2.1 I2V 14B 480P",
        repo_id="Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        pipeline_class="WanImageToVideoPipeline",
        license="Apache-2.0",
        commercial_use="Same Apache-2.0 terms as the 1.3B model.",
        parameters="16.4B",
        weight_size="~90 GB diffusers repo (adds the CLIP-ViT-H image encoder)",
        inference_vram="~13 GB with group offloading",
        finetune_vram="not published; DiffSynth ships Wan I2V LoRA scripts",
        native_resolution="480x832",
        native_frames="81 (5 s)",
        native_fps="16",
        quality="Wan 14B family: VBench total 86.22 (paper 2025-02-24)",
        supports_t2v=False,
        supports_i2v=True,
        lora_support="DiffSynth-Studio ships Wan2.1-I2V-14B-480P LoRA training scripts",
        notes=(
            "Image-to-video entry point. Needs an extra CLIP image encoder component. "
            "Heavy: expect minutes per clip on a T4."
        ),
        sources=(
            "https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
            "https://huggingface.co/docs/diffusers/main/en/api/pipelines/wan",
        ),
    ),
    "wan2.2-t2v-a14b": ModelFacts(
        key="wan2.2-t2v-a14b",
        name="Wan2.2 T2V A14B (MoE)",
        repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        pipeline_class="WanPipeline",
        license="Apache-2.0",
        commercial_use=(
            "Permissive. The model card carries the same Apache-2.0 terms as Wan2.1, "
            "with no rights claimed over generated content."
        ),
        parameters="27B total, 14B active (two-expert MoE)",
        weight_size="two 14B experts plus umT5 text encoder",
        inference_vram="~80 GB without offloading (model card); 24 GB with offload "
        "and FP8 quantisation",
        finetune_vram="DiffSynth-Studio ships Wan2.2 LoRA training with layer-by-layer "
        "offload, FP8 quantisation and sequence parallelism",
        native_resolution="480P and 720P",
        native_frames="81 (5 s)",
        native_fps="16",
        quality=(
            "Wan-Bench 2.0 claim of leading performance across most dimensions; "
            "the card reports +65.6% images and +83.2% videos over Wan2.1"
        ),
        supports_t2v=True,
        supports_i2v=False,
        lora_support=(
            "DiffSynth-Studio: Wan 2.2 LoRA training (rank 32, q,k,v,o + ffn.0,ffn.2) "
            "with low-GPU-memory offload"
        ),
        notes=(
            "The strongest permissive open model in the set and the closest thing to "
            "a commercial-grade open video model. Too heavy for a 16 GB free GPU "
            "unless it is offloaded and quantised."
        ),
        sources=(
            "https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B",
            "https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "https://github.com/Wan-Video/Wan2.2",
        ),
    ),
    "wan2.2-ti2v-5b": ModelFacts(
        key="wan2.2-ti2v-5b",
        name="Wan2.2 TI2V 5B (720P)",
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        pipeline_class="WanImageToVideoPipeline",
        license="Apache-2.0",
        commercial_use="Same permissive Apache-2.0 terms as the rest of the Wan family.",
        parameters="5B",
        weight_size="5B DiT plus the high-compression Wan2.2 VAE (16x16x4) and umT5",
        inference_vram="~24 GB on a single RTX 4090 with model offload and t5 on CPU",
        finetune_vram="DiffSynth-Studio ships Wan2.2 training paths with the same offload",
        native_resolution="720P (1280x704)",
        native_frames="81 (5 s)",
        native_fps="24",
        quality=(
            "Model card: one of the fastest 720P@24fps models, and the fastest at that "
            "resolution"
        ),
        supports_t2v=True,
        supports_i2v=True,
        lora_support="DiffSynth-Studio Wan 2.2 LoRA training, layer-by-layer offload",
        notes=(
            "The only 720P/24fps model in the set that fits a single consumer GPU, and "
            "it does text-to-video and image-to-video with one checkpoint. This is the "
            "best free-GPU candidate for high-resolution output."
        ),
        sources=(
            "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B",
            "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "https://github.com/Wan-Video/Wan2.2",
        ),
    ),
    "hunyuan-video": ModelFacts(
        key="hunyuan-video",
        name="HunyuanVideo 13B",
        repo_id="tencent/HunyuanVideo",
        pipeline_class="HunyuanVideoPipeline",
        license="Tencent Hunyuan Community License",
        commercial_use=(
            "Royalty-free inside the territory, but the territory excludes the EU, the "
            "UK and South Korea, and a licence must be requested if any product served "
            "by the licensee exceeds 100M monthly active users. Outputs may not be "
            "used to improve any other AI model."
        ),
        parameters="13B",
        weight_size="~25 GB bf16; FP8 weights are published",
        inference_vram="60 GB for 720px1280px129f, 45 GB for 544px960px129f; 80 GB "
        "recommended",
        finetune_vram="not published for this checkpoint; the project ships training "
        "code for its own finetuning recipes",
        native_resolution="1280x720 and 960x544",
        native_frames="129",
        native_fps="24",
        quality=(
            "60+ professional evaluators over 1,533 prompts; card reports the best "
            "overall score of five baselines, strongest in motion quality"
        ),
        supports_t2v=True,
        supports_i2v=False,
        lora_support="community recipes only",
        notes=(
            "Rejected as the default: the licence is geographically limited and needs "
            "review before a product can ship on it. Registered because its motion "
            "quality is the benchmark for human movement."
        ),
        sources=(
            "https://huggingface.co/tencent/HunyuanVideo",
            "https://github.com/Tencent/HunyuanVideo",
        ),
    ),
    "cogvideox-2b": ModelFacts(
        key="cogvideox-2b",
        name="CogVideoX 2B",
        repo_id="zai-org/CogVideoX-2b",
        pipeline_class="CogVideoXPipeline",
        license="Apache-2.0",
        commercial_use="Apache-2.0, no revenue threshold found on the model card.",
        parameters="2B",
        weight_size="~7 GB fp16",
        inference_vram="4 GB fp16 / 3.6 GB int8 (card explicitly targets a free T4 Colab)",
        finetune_vram="card reports 47 GB per GPU for LoRA bs=1 (their SAT framework)",
        native_resolution="480x720 only",
        native_frames="49 (6 s)",
        native_fps="8",
        quality="no VBench score published; paper 2024-08-12",
        supports_t2v=True,
        supports_i2v=False,
        lora_support=(
            "Official diffusers scripts: examples/cogvideo/train_cogvideox_lora.py and "
            "train_cogvideox_image_to_video_lora.py (rank 64 recommended, lr 1e-4..1e-3)"
        ),
        notes=(
            "The best-documented free-GPU training path, but older and lower resolution "
            "than Wan. Kept as a fallback and for image-to-video experimentation."
        ),
        sources=(
            "https://huggingface.co/zai-org/CogVideoX-2b",
            "https://github.com/huggingface/diffusers/tree/main/examples/cogvideo",
        ),
    ),
    "ltxv-2b": ModelFacts(
        key="ltxv-2b",
        name="LTX-Video 2B distilled",
        repo_id="Lightricks/LTX-Video",
        pipeline_class="LTXPipeline",
        license="LTXV Open Weights License 0.X",
        commercial_use=(
            "Royalty-free below 10M USD annual revenue. Entities above that threshold "
            "need a paid Commercial Use Agreement, including for LoRA training."
        ),
        parameters="2B",
        weight_size="~7 GB",
        inference_vram="~10 GB with fp8 casting and group offloading",
        finetune_vram="not published; the official trainer uses rank 32",
        native_resolution="704x1216",
        native_frames="121+ (8k+1)",
        native_fps="30",
        quality="no VBench score published on the model card",
        supports_t2v=True,
        supports_i2v=True,
        lora_support="Official Lightricks/LTX-Video-Trainer (rank 32, targets to_k,to_q,to_v,to_out.0)",
        notes=(
            "Fastest to train and to sample, and the best I2V story of the small models, "
            "but the revenue clause is a real constraint for a commercial product and "
            "the upstream project is now in maintenance mode."
        ),
        sources=(
            "https://huggingface.co/Lightricks/LTX-Video",
            "https://github.com/Lightricks/LTX-Video-Trainer",
        ),
    ),
    "zeroscope-v2": ModelFacts(
        key="zeroscope-v2",
        name="ZeroScope v2",
        repo_id="cerspense/zeroscope_v2_576w",
        pipeline_class="TextToVideoSDPipeline",
        license="CC-BY-NC-4.0",
        commercial_use=(
            "Non-commercial only. A video product cannot use it, which is why it "
            "is rejected here."
        ),
        parameters="~1.4B",
        weight_size="~5 GB",
        inference_vram="7.9 GB for 30 frames at 576x320",
        finetune_vram="no official training script",
        native_resolution="576x320 (XL upscaler to 1024x576)",
        native_frames="24",
        native_fps="24",
        quality="no benchmark published; 2024-era quality",
        supports_t2v=True,
        supports_i2v=False,
        lora_support="community adapters only",
        notes="Rejected: non-commercial licence and the weakest quality of the set.",
        sources=("https://huggingface.co/cerspense/zeroscope_v2_576w",),
    ),
    "svd-xt": ModelFacts(
        key="svd-xt",
        name="Stable Video Diffusion XT",
        repo_id="stabilityai/stable-video-diffusion-img2vid-xt",
        pipeline_class="StableVideoDiffusionPipeline",
        license="stable-video-diffusion-community",
        commercial_use=(
            "The community licence is research/non-commercial; commercial use "
            "needs a separate agreement with Stability AI."
        ),
        parameters="2B",
        weight_size="~9.5 GB",
        inference_vram="small enough for a free GPU",
        finetune_vram="no published LoRA recipe",
        native_resolution="576x1024",
        native_frames="25",
        native_fps="7",
        quality="model card: not photoreal, faces and people may not be generated properly",
        supports_t2v=False,
        supports_i2v=True,
        lora_support="none published",
        notes=(
            "Rejected for this product: it cannot be controlled by text at all, "
            "which is the core requirement."
        ),
        sources=(
            "https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt",
        ),
    ),
}

#: The default engine and why it was chosen over the alternatives.
DEFAULT_MODEL = "wan-1.3b-t2v"

SELECTION_RATIONALE = """\
GENYX Vision defaults to Wan2.1-T2V-1.3B because it is the only candidate that
is simultaneously permissive (Apache-2.0), strong enough to be worth
fine-tuning (VBench total 83.96) and small enough to infer *and* fine-tune on
a free 16 GB GPU (8.19 GB inference). The alternatives fail one of those
three tests:

* Wan2.1-I2V-14B gives the better image-to-video quality but needs ~90 GB of
  downloads and minutes per clip on a T4; it is registered for image-to-video
  work rather than as the default.
* Wan2.2-TI2V-5B is the strongest option for high-resolution output on a
  free GPU — 720P at 24 fps on one consumer card — and it is registered, but
  it is a *fine-tuning* target rather than the default engine.
* Wan2.2-T2V-A14B is the strongest permissive open model overall and needs
  ~80 GB without offloading, so it is registered for a GPU-backed deployment.
* HunyuanVideo has the best published motion quality of the set, but its
  community licence excludes the EU, the UK and South Korea, so it is
  registered for reference rather than shipped.
* LTX-Video 2B is faster and trains most easily, but its licence requires a
  paid agreement above 10M USD of annual revenue.
* CogVideoX-2B has the best-documented free-GPU training script and the
  smallest inference footprint, but it is the oldest of the three and is
  locked to 480x720 at 8 fps.
* Mochi-1 and LTX-2 (19B/22B) need 22-80 GB and are out of reach on a free
  GPU.
* ZeroScope is CC-BY-NC-4.0 and Stable Video Diffusion cannot be controlled by
  text at all, so both fail the licence and the requirement list.
"""


def get_facts(key: str) -> ModelFacts:
    if key not in REGISTRY:
        raise KeyError(f"unknown model {key!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[key]


def describe() -> str:
    """A human-readable comparison table for the README and the CLI."""

    rows = [
        f"{'model':22s} {'license':32s} {'inference vram':22s} {'t2v':4s} {'i2v':4s} quality",
    ]
    for facts in REGISTRY.values():
        rows.append(
            f"{facts.name:22s} {facts.license:32s} {facts.inference_vram:22s} "
            f"{'yes' if facts.supports_t2v else '-':4s} "
            f"{'yes' if facts.supports_i2v else '-':4s} {facts.quality}"
        )
    return "\n".join(rows)
