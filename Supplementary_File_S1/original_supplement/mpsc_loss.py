"""Multilevel Prototype State Consistency (MPSC) regularization.

This module implements the parts of MPSC that are meaningful for the current
dual-CNN baseline: cross-modal class-prototype agreement and temporal
prototype stability.  The Mamba-state term is deliberately optional; it is
enabled only when a future PMT-PFN backbone returns actual state tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MPSCConfig:
    enabled: bool = False
    weight: float = 0.0
    cross_modal_weight: float = 1.0
    temporal_prototype_weight: float = 0.25
    mamba_state_weight: float = 0.0
    prototype_momentum: float = 0.90


class MPSCLoss(nn.Module):
    """Confidence-weighted multilevel prototype regularizer.

    Temporal targets are EMA prototypes detached from the previous optimizer
    steps.  This avoids propagating gradients through historic batches and
    remains valid when a class is absent from a mini-batch.
    """

    def __init__(self, n_classes: int, config: MPSCConfig):
        super().__init__()
        self.n_classes = n_classes
        self.config = config
        self._prototype_history: Dict[Tuple[int, str, int], torch.Tensor] = {}

    @staticmethod
    def _pooled(level: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(level, output_size=1).flatten(1)

    def _class_prototypes(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        weights: torch.Tensor,
    ) -> Iterable[Tuple[int, torch.Tensor]]:
        # Converting the short list once avoids a device synchronization for
        # every possible class on every mini-batch.
        for class_id in labels.unique(sorted=True).detach().cpu().tolist():
            mask = labels == class_id
            class_weights = weights[mask].unsqueeze(1)
            yield class_id, (embeddings[mask] * class_weights).sum(0) / class_weights.sum().clamp_min(1e-6)

    def forward(
        self,
        features: Dict[str, Iterable[torch.Tensor]],
        labels: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
        mamba_states: Optional[Iterable[torch.Tensor]] = None,
        return_stats: bool = True,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
        if not self.config.enabled or self.config.weight <= 0:
            zero = labels.new_zeros((), dtype=torch.float32)
            stats = {'mpsc': 0.0, 'cross_modal': 0.0, 'temporal': 0.0, 'state': 0.0}
            return zero, stats if return_stats else None

        if sample_weights is None:
            sample_weights = torch.ones_like(labels, dtype=torch.float32)
        else:
            sample_weights = sample_weights.to(device=labels.device, dtype=torch.float32).clamp_min(0.0)

        cross_modal = labels.new_zeros((), dtype=torch.float32)
        temporal = labels.new_zeros((), dtype=torch.float32)
        terms = 0

        hsi_levels = list(features['hsi_levels'])
        lidar_levels = list(features['lidar_levels'])
        if len(hsi_levels) != len(lidar_levels):
            raise ValueError('MPSC requires matching numbers of HSI and LiDAR feature levels')

        for level_id, (hsi_level, lidar_level) in enumerate(zip(hsi_levels, lidar_levels)):
            hsi_prototypes = dict(self._class_prototypes(self._pooled(hsi_level), labels, sample_weights))
            lidar_prototypes = dict(self._class_prototypes(self._pooled(lidar_level), labels, sample_weights))
            for class_id in sorted(set(hsi_prototypes) & set(lidar_prototypes)):
                hsi_proto = F.normalize(hsi_prototypes[class_id], dim=0)
                lidar_proto = F.normalize(lidar_prototypes[class_id], dim=0)
                cross_modal = cross_modal + F.mse_loss(hsi_proto, lidar_proto)

                fused = 0.5 * (hsi_proto + lidar_proto)
                key = (level_id, 'fused', class_id)
                previous = self._prototype_history.get(key)
                if previous is not None:
                    temporal = temporal + F.mse_loss(fused, previous.to(fused.device))

                # Update after use. Detached EMA targets never receive a
                # gradient and are robust to a missing class in later batches.
                previous_target = previous.to(fused.device) if previous is not None else fused.detach()
                updated = self.config.prototype_momentum * previous_target + (1.0 - self.config.prototype_momentum) * fused.detach()
                # Keep this tiny EMA buffer on the training device.  Moving it
                # to CPU per class and batch substantially slows CPST.
                self._prototype_history[key] = updated.detach()
                terms += 1

        state_loss = labels.new_zeros((), dtype=torch.float32)
        if mamba_states is not None and self.config.mamba_state_weight > 0:
            # State-to-state matching is intentionally deferred until the
            # PMT-PFN backbone supplies identity-aligned recurrent states.
            raise NotImplementedError('Mamba state consistency requires identity-aligned states from PMT-PFN')

        if terms == 0:
            total = cross_modal
        else:
            total = (
                self.config.cross_modal_weight * cross_modal / terms
                + self.config.temporal_prototype_weight * temporal / terms
                + self.config.mamba_state_weight * state_loss
            )
        total = self.config.weight * total
        if not return_stats:
            return total, None
        return total, {
            'mpsc': float(total.detach().cpu()),
            'cross_modal': float((cross_modal / max(terms, 1)).detach().cpu()),
            'temporal': float((temporal / max(terms, 1)).detach().cpu()),
            'state': float(state_loss.detach().cpu()),
        }
