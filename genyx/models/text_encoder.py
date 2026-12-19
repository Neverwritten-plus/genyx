"""Text conditioning for GENYX.

Uses the CLIP text encoder (frozen) to turn a prompt into a context that the
U-Net consumes. We cache embeddings per prompt so repeated training steps do
not re-run the text encoder.

The context layout
------------------
``encode`` returns a tensor of shape (B, 1 + tokens, context_dim):

  * position 0 is the *summary*: the CLIP EOS embedding of the prompt,
    whitened against the training captions. This is where CLIP puts the
    sentence-level meaning, and after whitening two different captions are
    nearly orthogonal (measured cosine ~0.0 on the UCF-101 captions),
    whereas the raw pooled embeddings of two different captions have cosine
    ~0.46 and differ only in a narrow cone.
  * positions 1.. are the CLIP token embeddings, centred against the corpus
    mean and kept at the raw CLIP scale.

The summary is deliberately *not* mixed into the token embeddings: mixing
makes the token residual (norm ~1000) drown the summary (norm ~60), and the
network then cannot tell the two apart.

The unconditional context is all zeros. That corresponds exactly to the
"drop the text" case used for classifier-free guidance during training, and
it is off-distribution in a well defined way: no summary, no tokens, so the
prompt paths contribute nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: The whitening statistics. The file lives next to this module, so the
#: path does not depend on how deep the package sits in the repository.
DEFAULT_STATS_PATH = Path(__file__).resolve().with_name("clip_text_stats.npz")
#: Where the statistics were before the rename, so an old checkout still
#: finds them.
LEGACY_STATS_PATH = PROJECT_ROOT / "honey" / "models" / "clip_text_stats.npz"

SUMMARY_POSITION = 0


def _model_source(model_dir: str, model_name: str) -> str:
    """Where the CLIP weights are read from.

    A local directory wins over the hub name, and a directory that is named
    with the old package layout (``genyx/models/...``) is looked up under
    the new one as well, so a path recorded in an old checkpoint still
    finds the weights.
    """

    from ..paths import candidate_paths

    for candidate in candidate_paths(model_dir):
        if candidate.exists():
            return str(candidate)
    return model_name


class TextEncoder(nn.Module):
    """CLIP text tower producing a (B, 1 + tokens, context_dim) context."""

    def __init__(
        self,
        model_dir: str = "genyx/models/clip-vit-base-patch32",
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cpu",
        max_length: int = 77,
        stats_path: str | Path | None = None,
        standardize: bool = True,
    ):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device = torch.device(device)
        source = _model_source(model_dir, model_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(source)
        self.model = CLIPTextModel.from_pretrained(source)
        self.model.eval()
        self.model.requires_grad_(False)
        self.max_length = max_length
        self._cache: dict[str, torch.Tensor] = {}

        self.stats_path = Path(stats_path) if stats_path else DEFAULT_STATS_PATH
        if not self.stats_path.exists() and LEGACY_STATS_PATH.exists():
            self.stats_path = LEGACY_STATS_PATH
        self.token_mean: torch.Tensor | None = None
        self.token_scale: torch.Tensor | None = None
        self.summary_mean: torch.Tensor | None = None
        self.summary_project: torch.Tensor | None = None
        if standardize and self.stats_path.exists():
            self._load_stats(self.stats_path)

    @property
    def context_dim(self) -> int:
        return int(self.model.config.hidden_size)

    def _load_stats(self, path: Path) -> None:
        data = np.load(path, allow_pickle=False)
        self.token_mean = torch.from_numpy(data["token_mean"]).float()
        self.token_scale = torch.from_numpy(data["token_scale"]).float()
        self.summary_mean = torch.from_numpy(data["summary_mean"]).float()
        self.summary_project = torch.from_numpy(data["summary_project"]).float()

    @torch.no_grad()
    def _raw_embeddings(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """CLIP token embeddings without any normalisation applied."""

        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        out = self.model(input_ids=tokens["input_ids"]).last_hidden_state
        return out, tokens["attention_mask"]

    def _raw_eos(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The EOS token embedding, without any normalisation."""

        length = int(mask.sum().clamp(min=1)) - 1
        return hidden[int(length)]

    def _summary(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The whitened EOS embedding: the sentence-level meaning."""

        lengths = mask.sum(dim=1).clamp(min=1) - 1
        eos = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        if self.summary_mean is None:
            return eos
        mean = self.summary_mean.to(eos.device)
        project = self.summary_project.to(eos.device)
        return (eos - mean) @ project

    def _normalise(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Centre and scale the tokens; the summary is handled separately."""

        tokens = hidden
        if self.token_mean is not None:
            tokens = tokens - self.token_mean.to(tokens.device)
            if self.token_scale is not None:
                scale = self.token_scale.to(tokens.device)
                tokens = tokens * scale
        return tokens

    @torch.no_grad()
    def _context(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, mask = self._raw_embeddings(prompts)
        tokens = self._normalise(hidden, mask)
        # Zero the padding positions: CLIP always pads to 77 tokens and
        # cross-attention would otherwise treat those as real tokens.
        tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)
        summary = self._summary(hidden, mask)
        context = torch.cat([summary.unsqueeze(1), tokens], dim=1)
        return context, mask

    def fit_stats(
        self,
        prompts: list[str],
        path: str | Path | None = None,
        alpha: float = 0.1,
    ) -> Path:
        """Fit and store the token and summary statistics.

        `alpha` is the ridge that keeps the whitening honest. The caption set
        is far smaller than the embedding dimension, so the covariance is rank
        deficient: most of its eigenvalues are ~0, and the plain inverse
        square root amplifies those empty directions without limit. The
        flooring at 1e-2 still leaves a 10x amplification of noise, which
        flattens the semantic geometry — measured on the UCF captions, two
        paraphrases of the *same* action ended up further apart than two
        different actions.

        With a ridge the eigenvalues become `e + alpha * top`, so no direction
        is amplified by more than `1/sqrt(alpha)`. The structure survives:
        paraphrases of one action stay closer together than different actions,
        which is what lets a user's own wording reach a trained class.
        """

        path = Path(path) if path else self.stats_path
        path.parent.mkdir(parents=True, exist_ok=True)

        unique = list(dict.fromkeys(prompts))
        outputs = []
        masks = []
        for start in range(0, len(unique), 16):
            batch = unique[start : start + 16]
            out, mask = self._raw_embeddings(batch)
            outputs.append(out.float())
            masks.append(mask.bool())
        stacked = torch.cat(outputs, dim=0)
        mask_all = torch.cat(masks, dim=0)

        real = stacked[mask_all]
        token_mean = real.mean(dim=0)
        # One scalar keeps the centred tokens at the raw CLIP magnitude.
        centred = real - token_mean
        target = real.norm(dim=-1).mean()
        current = centred.norm(dim=-1).mean().clamp(min=1e-8)
        token_scale = torch.tensor(float(target / current))

        summaries = torch.stack(
            [self._raw_eos(stacked[i], mask_all[i]) for i in range(stacked.shape[0])]
        )
        summary_mean = summaries.mean(dim=0)
        summary_centred = summaries - summary_mean
        summary_cov = (summary_centred.T @ summary_centred) / max(
            summary_centred.shape[0] - 1, 1
        )
        eigenvalues, eigenvectors = torch.linalg.eigh(summary_cov)
        eigenvalues = eigenvalues.clamp(min=0)
        top = eigenvalues.max().clamp(min=1e-12)
        # The caption set has fewer members than the embedding dimension, so
        # the covariance is rank deficient. A ridge keeps the transform from
        # amplifying directions that carry no signal.
        ridge = alpha * top
        summary_project = (
            eigenvectors @ torch.diag((eigenvalues + ridge).pow(-0.5)) @ eigenvectors.T
        )

        np.savez(
            path,
            token_mean=token_mean.numpy(),
            token_scale=token_scale.numpy(),
            summary_mean=summary_mean.numpy(),
            summary_project=summary_project.numpy(),
        )
        self.token_mean = token_mean
        self.token_scale = token_scale
        self.summary_mean = summary_mean
        self.summary_project = summary_project
        self._cache.clear()
        return path

    @torch.no_grad()
    def encode(self, prompts: list[str]) -> torch.Tensor:
        """Encode prompts to a context tensor, using a cache for repeats."""

        missing = [p for p in dict.fromkeys(prompts) if p not in self._cache]
        if missing:
            context, _ = self._context(missing)
            for prompt, emb in zip(missing, context):
                self._cache[prompt] = emb.cpu()
        batch = torch.stack([self._cache[p] for p in prompts])
        return batch.to(self.device, dtype=torch.float32)

    def encode_to_device(self, prompts: list[str], device: torch.device) -> torch.Tensor:
        return self.encode(prompts).to(device)

    @property
    def null_embedding(self) -> torch.Tensor:
        """The unconditional context: zeros.

        This is exactly the context used when the text is dropped during
        training, so classifier-free guidance compares two branches the model
        has actually seen.
        """

        return torch.zeros(
            1, 1 + self.max_length, self.context_dim, device=self.device
        )
