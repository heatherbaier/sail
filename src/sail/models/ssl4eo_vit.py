# src/sail/models/ssl4eo_vit.py
from __future__ import annotations
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.base_model import BaseModelWrapper

# The full 13-band order SSL4EO-S12's "ALL bands" checkpoints were
# pretrained on -- confirmed from torchgeo's own model registry
# (torchgeo/models/resnet.py: _sentinel2_toa_bands), ascending ESA band
# number order (B8a/B10 placed where ESA's own numbering puts them, not
# alphabetically).
SSL4EO_S2_ALL_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8a", "B9", "B10", "B11", "B12"]

# This project's own 12-band L2A stack (pipeline_configs/state_registry.yml)
# is EXACTLY the list above with B10 removed -- L2A doesn't produce a B10
# value at all (ESA drops the cirrus band entirely at L2A), so there's no
# way to supply a real one. Rather than inventing a fake B10, build() drops
# that one column from the pretrained patch-embed conv and feeds our 12
# bands into the remaining 12 positions, in the SAME relative order --
# no reordering needed, since both lists already agree on everything else.
DROPPED_BAND_INDEX = SSL4EO_S2_ALL_BANDS.index("B10")  # 10

SSL_METHOD_TO_WEIGHTS_ENUM = {
    "dino": "SENTINEL2_ALL_DINO",
    "moco": "SENTINEL2_ALL_MOCO",
    "mae": "SENTINEL2_ALL_MAE",
}


class SSL4EOVitRegressor(BaseModelWrapper):
    """
    ViT-S/16 pretrained on SSL4EO-S12 (Wang et al. 2023,
    https://arxiv.org/abs/2211.07044), via torchgeo's model registry --
    one class covering all three ssl_method options registered there for
    this project's purposes (dino/moco/mae), since they share identical
    architecture and loading mechanics and differ only in which weights
    enum value is used.

    Why dino and moco specifically answer "trained to ignore season":
    confirmed directly from the paper, Section IV.A: "To utilize
    multi-temporal information, we use RandomSeasonContrast as a data
    augmentation strategy, i.e., for MoCo and DINO, the input views are
    randomly picked from two seasons" -- both are genuinely trained with
    cross-season positive pairs (SeCo's idea), not just "seen many
    seasons" the way mae's "one random season... assigned to each patch"
    is (see analyze_weight_drift.py-style framing in uswealth-geoai's own
    docs for why that distinction matters for this project's comparison).

    IMPORTANT CAVEAT, NOT CORRECTED FOR: SSL4EO-S12's "ALL bands"
    checkpoints were pretrained on Sentinel-2 L1C (top-of-atmosphere)
    reflectance -- same paper, Section IV.A: "Unless explicitly noted,
    Sentinel-2 L1C is used for pre-training". This project's own imagery
    is L2A (atmospherically corrected, bottom-of-atmosphere surface
    reflectance). There is no simple per-pixel way to undo atmospheric
    correction back to TOA, so this wrapper feeds L2A reflectance into a
    TOA-pretrained backbone as-is -- a real, acknowledged domain shift,
    not a bug to fix here.

    Frozen-probe only by default (see freeze_backbone), same reasoning
    as SatlasSwinRegressor: this experiment is about what the PRETRAINED
    representation already contains, so nothing downstream of the patch
    embed gets to adapt away a scale mismatch.

    Batches are expected to carry this project's full 12-band stack in
    `batch["image"]`, z-score normalized the usual sail way (see
    SatlasSwinRegressor's docstring for the same point in more detail).
    Every forward pass undoes that z-score back to reflectance, then
    matches SSL4EO-S12's own normalization -- confirmed from torchgeo's
    _zhu_xlab_transforms: `Normalize(mean=[0], std=[10000])`, i.e. simply
    raw-DN-scale reflectance (DN/10000) with no further rescaling --
    which is exactly this project's own "reflectance" value already, one
    step before this project's own z-score. Also applies the same
    center-crop (256 -> 224) that pretraining used, since timm's
    vit_small_patch16_224 has a fixed 224x224 input/patch-grid size.

    Requires `torchgeo` and `timm` (both pip-installable) -- used only to
    resolve the right weights enum + download/construct the backbone;
    nothing else from torchgeo is used here.
    """

    def __init__(
        self,
        model_kwargs: Optional[Dict[str, Any]] = None,
        num_outputs: int = 1,
        in_channels: int = 12,
        freeze_backbone: bool = True,
        ssl_method: str = "dino",
        band_mean: Optional[list] = None,
        band_std: Optional[list] = None,
    ):
        self.model_kwargs = model_kwargs or {}
        self.num_outputs = num_outputs
        self.in_channels = in_channels  # recorded for parity with other wrappers' checkpoints; the
                                         # backbone itself always consumes 12 channels (13 pretrained,
                                         # minus the dropped B10 column -- see DROPPED_BAND_INDEX)
        self.freeze_backbone = freeze_backbone
        if ssl_method not in SSL_METHOD_TO_WEIGHTS_ENUM:
            raise ValueError(f"ssl_method must be one of {sorted(SSL_METHOD_TO_WEIGHTS_ENUM)}, "
                              f"got {ssl_method!r}")
        self.ssl_method = ssl_method
        if band_mean is None or band_std is None:
            raise ValueError(
                "SSL4EOVitRegressor needs this state's own band_mean/band_std (the same 12-band "
                "values passed to the dataset config) to undo sail's z-score normalization before "
                "re-scaling into SSL4EO-S12's own pretrained input scale -- see this class's "
                "docstring. Pass them via model.params in the train config."
            )
        self.band_mean = band_mean
        self.band_std = band_std
        self.net: nn.Module | None = None

    def build(self) -> nn.Module:
        import torchgeo.models as tgm

        weights = getattr(tgm.ViTSmall16_Weights, SSL_METHOD_TO_WEIGHTS_ENUM[self.ssl_method])
        self.net = tgm.vit_small_patch16_224(weights=weights)

        old_proj = self.net.patch_embed.proj  # timm's PatchEmbed conv: Conv2d(13, embed_dim, 16, 16)
        keep = [i for i in range(len(SSL4EO_S2_ALL_BANDS)) if i != DROPPED_BAND_INDEX]
        new_proj = nn.Conv2d(
            len(keep), old_proj.out_channels, kernel_size=old_proj.kernel_size,
            stride=old_proj.stride, padding=old_proj.padding, bias=old_proj.bias is not None,
        )
        with torch.no_grad():
            new_proj.weight.copy_(old_proj.weight[:, keep])
            if old_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)
        self.net.patch_embed.proj = new_proj

        self.net.head = nn.Sequential(
            nn.Linear(self.net.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

        if self.freeze_backbone:
            for name, param in self.net.named_parameters():
                if not name.startswith("head."):
                    param.requires_grad = False

        return self.net

    def _to_ssl4eo_scale(self, image: torch.Tensor) -> torch.Tensor:
        """image: (B, 12, H, W), z-score normalized the usual sail way,
        at this project's 256x256 chip size. Returns (B, 12, 224, 224)
        reflectance (DN/10000 scale -- SSL4EO-S12's own pretrained input
        scale), center-cropped to match pretraining's preprocessing."""
        mean = torch.as_tensor(self.band_mean, dtype=image.dtype, device=image.device)
        std = torch.as_tensor(self.band_std, dtype=image.dtype, device=image.device)
        reflectance = image * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)

        _, _, h, w = reflectance.shape
        top, left = (h - 224) // 2, (w - 224) // 2
        if top < 0 or left < 0:
            raise ValueError(f"SSL4EOVitRegressor needs at least 224x224 input to center-crop "
                              f"(got {h}x{w}) -- matches SSL4EO-S12's own fixed pretraining input size.")
        return reflectance[:, :, top:top + 224, left:left + 224]

    def forward(self, batch: Dict[str, Any]):
        out = self.net(self._to_ssl4eo_scale(batch["image"]))
        return out, None

    def compute_loss(self, pred, batch: Dict[str, Any]):
        target = batch["label"].float().view(pred.size(0), -1)
        pred = pred.view(pred.size(0), -1)
        return F.l1_loss(pred, target)

    @torch.no_grad()
    def predict(self, batch: Dict[str, Any]):
        out = self.forward(batch)
        return out.view(out.size(0), -1)

    def save(self, path: str) -> None:
        assert self.net is not None
        torch.save({
            "state_dict": self.net.state_dict(),
            "num_classes": 1,
            "in_channels": self.in_channels,
            "ssl_method": self.ssl_method,
            "band_mean": self.band_mean,
            "band_std": self.band_std,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.num_classes = ckpt["num_classes"]
        self.in_channels = ckpt.get("in_channels", self.in_channels)
        self.ssl_method = ckpt.get("ssl_method", self.ssl_method)
        self.band_mean = ckpt.get("band_mean", self.band_mean)
        self.band_std = ckpt.get("band_std", self.band_std)
        self.build()
        assert self.net is not None
        self.net.load_state_dict(ckpt["state_dict"])
