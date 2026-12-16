# src/sail/models/satlas_swin.py
from __future__ import annotations
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.base_model import BaseModelWrapper

# Which of SatlasPretrain's Sentinel-2 "MS" (multi-spectral) checkpoints to
# load -- both are plain torchvision.models.swin_v2_t()/swin_v2_b() under the
# hood (see satlaspretrain_models/models/backbones.py), already trained with
# a NATIVE 9-channel patch-embed conv (no RGB-expansion surgery needed, unlike
# sail's existing ImageNet Swin -- Satlas's own checkpoint already has the
# right input shape baked in).
SATLAS_MODEL_IDENTIFIER = "Sentinel2_SwinT_SI_MS"

# The 9 bands SatlasPretrain's Sentinel-2 MS models were trained on: the
# README (allenai/satlaspretrain_models) only says "4 bands at 10m (R,G,B,
# NIR) + 5 bands at 20m", not the exact identities/order. This is the
# standard "every Sentinel-2 band except the 60m atmospheric ones (B1/B9)
# and the narrow NIR (B8A)" convention used elsewhere in RS self-supervised
# pretraining (e.g. SeCo) -- HIGH CONFIDENCE BUT NOT YET CONFIRMED against
# the SatlasPretrain paper's own appendix. Verify before trusting a real
# training run on this backbone.
# Indices are positions into THIS project's own 12-band L2A stack (see
# pipeline_configs/state_registry.yml: B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12).
SATLAS_SENTINEL2_MS_BAND_INDICES = [1, 2, 3, 4, 5, 6, 7, 10, 11]  # B2,B3,B4,B5,B6,B7,B8,B11,B12


class SatlasSwinRegressor(BaseModelWrapper):
    """
    Same interface/shape as SwinRegressor (src/sail/models/swin.py), but the
    backbone is SatlasPretrain's Sentinel-2 Swin-v2-Tiny checkpoint instead
    of ImageNet -- added to test whether this project's cross-quarter
    transfer-R^2 gap (see uswealth-geoai's analyze_cross_quarter_rs_gap.py)
    is an artifact of ImageNet pretraining specifically, or survives with a
    same-architecture backbone pretrained on real multispectral Sentinel-2
    imagery instead. Frozen-probe only: the backbone is NOT fine-tuned here
    (see freeze_backbone), by explicit project decision -- this experiment
    is about what the PRETRAINED representation already contains, not about
    what full fine-tuning on this task would relearn.

    Batches are expected to carry this project's full 12-band stack in
    `batch["image"]`; SATLAS_SENTINEL2_MS_BAND_INDICES selects + reorders
    the 9 Satlas was pretrained on before every forward pass, so the
    dataset/loader stays backbone-agnostic (same 12-band loading for every
    backbone; only this wrapper knows which subset it actually consumes).

    Requires the `satlaspretrain_models` package (pip install
    satlaspretrain_models) -- used only to resolve+download the checkpoint
    and strip its `backbone.backbone.` key prefix; nothing else from it is
    used (the FPN/task-head machinery is skipped entirely, fpn=False,
    head=None, below).
    """

    def __init__(
        self,
        model_kwargs: Optional[Dict[str, Any]] = None,
        num_outputs: int = 1,
        in_channels: int = 12,
        freeze_backbone: bool = True,
        model_identifier: str = SATLAS_MODEL_IDENTIFIER,
        band_indices: Optional[list] = None,
    ):
        self.model_kwargs = model_kwargs or {}
        self.num_outputs = num_outputs
        self.in_channels = in_channels  # recorded for parity with other wrappers' checkpoints; the
                                         # backbone itself always consumes len(band_indices) channels
        self.freeze_backbone = freeze_backbone
        self.model_identifier = model_identifier
        self.band_indices = band_indices if band_indices is not None else SATLAS_SENTINEL2_MS_BAND_INDICES
        self.net: nn.Module | None = None

    def build(self) -> nn.Module:
        from satlaspretrain_models.model import Weights

        satlas_model = Weights().get_pretrained_model(
            model_identifier=self.model_identifier, fpn=False, head=None,
        )
        # satlas_model.backbone is satlaspretrain_models' own SwinBackbone
        # wrapper (satlaspretrain_models/models/backbones.py); .backbone on
        # THAT is the bare torchvision Swin instance with pretrained weights
        # already loaded -- same object type sail's own SwinRegressor builds,
        # so the rest of this class (head, forward, save/load) mirrors it.
        self.net = satlas_model.backbone.backbone

        self.net.head = nn.Sequential(
            nn.Linear(self.net.head.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

        if self.freeze_backbone:
            for name, param in self.net.named_parameters():
                if not name.startswith("head."):
                    param.requires_grad = False

        return self.net

    def _select_bands(self, image: torch.Tensor) -> torch.Tensor:
        return image[:, self.band_indices]

    def forward(self, batch: Dict[str, Any]):
        out = self.net(self._select_bands(batch["image"]))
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
            "band_indices": self.band_indices,
            "model_identifier": self.model_identifier,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.num_classes = ckpt["num_classes"]
        self.in_channels = ckpt.get("in_channels", self.in_channels)
        self.band_indices = ckpt.get("band_indices", self.band_indices)
        self.model_identifier = ckpt.get("model_identifier", self.model_identifier)
        self.build()
        assert self.net is not None
        self.net.load_state_dict(ckpt["state_dict"])
