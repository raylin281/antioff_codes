"""
KEY CODES of ANTIOFF on ToxiCN MM dataset
"""

from dataclasses import dataclass
from typing import Dict, Optional
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ReviewConfig:
    num_labels: int = 2
    uncertainty_dim: Optional[int] = None
    memory_bank_size: int = 1024
    topology_temperature: float = 0.1
    eacc_lambda: float = 0.2
    prototype_ema: float = 0.95
    uncertainty_weight: float = 0.1
    alpha: float = 0.8
    beta: float = 0.2
    dropout: float = 0.1
    eps: float = 1e-8
    enable_uncertainty: bool = True
    enable_topology_eacc: bool = True
    enable_w2: bool = True


class StdPooler(nn.Module):
    """Predicts a positive diagonal standard deviation vector."""

    def __init__(self, input_dim: int, output_dim: int, eps: float = 1e-6):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.eps = eps
        std = self.proj.in_features ** -0.5
        nn.init.normal_(self.proj.weight, std=std)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.norm(self.proj(x))) + self.eps


class SharedMemoryBank(nn.Module):
    """Synchronized FIFO memory bank for text and image centers."""

    def __init__(self, capacity: int, feature_dim: int):
        super().__init__()
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.register_buffer("mem_text", torch.zeros(capacity, feature_dim))
        self.register_buffer("mem_img", torch.zeros(capacity, feature_dim))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_size", torch.zeros(1, dtype=torch.long))

    def get_memory(self):
        valid_size = int(self.queue_size.item())
        if valid_size == 0:
            return self.mem_text[:0], self.mem_img[:0]
        if valid_size < self.capacity:
            return self.mem_text[:valid_size], self.mem_img[:valid_size]
        return self.mem_text, self.mem_img

    @torch.no_grad()
    def enqueue(self, text_centers: torch.Tensor, img_centers: torch.Tensor) -> None:
        if text_centers.ndim != 2 or img_centers.ndim != 2:
            raise ValueError("Memory bank inputs must have shape [B, d].")
        if text_centers.shape != img_centers.shape:
            raise ValueError("Text and image centers must share the same shape.")
        if text_centers.size(1) != self.feature_dim:
            raise ValueError("Feature dimension mismatch while updating memory bank.")

        batch_size = text_centers.size(0)
        if batch_size == 0:
            return
        if batch_size >= self.capacity:
            self.mem_text.copy_(text_centers[-self.capacity:])
            self.mem_img.copy_(img_centers[-self.capacity:])
            self.queue_ptr.zero_()
            self.queue_size.fill_(self.capacity)
            return

        ptr = int(self.queue_ptr.item())
        first_chunk = min(self.capacity - ptr, batch_size)
        second_chunk = batch_size - first_chunk
        self.mem_text[ptr:ptr + first_chunk].copy_(text_centers[:first_chunk])
        self.mem_img[ptr:ptr + first_chunk].copy_(img_centers[:first_chunk])
        if second_chunk > 0:
            self.mem_text[:second_chunk].copy_(text_centers[first_chunk:])
            self.mem_img[:second_chunk].copy_(img_centers[first_chunk:])
        self.queue_ptr[0] = (ptr + batch_size) % self.capacity
        self.queue_size[0] = min(self.capacity, int(self.queue_size.item()) + batch_size)


class SoftTopologyAleatoric(nn.Module):
    """Builds soft topology distributions and the normalized JSD surrogate."""

    def __init__(self, tau: float, eps: float = 1e-8):
        super().__init__()
        self.tau = tau
        self.eps = eps
        self.log2 = math.log(2.0)

    @staticmethod
    def pairwise_squared_distance(centers: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        if memory.size(0) == 0:
            return centers.new_zeros((centers.size(0), 0))
        centers_sq = (centers ** 2).sum(dim=1, keepdim=True)
        memory_sq = (memory ** 2).sum(dim=1).unsqueeze(0)
        cross_term = centers @ memory.transpose(0, 1)
        return (centers_sq + memory_sq - 2.0 * cross_term).clamp_min(0.0)

    def forward(
        self,
        text_centers: torch.Tensor,
        img_centers: torch.Tensor,
        mem_text: torch.Tensor,
        mem_img: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size = text_centers.size(0)
        if mem_text.size(0) == 0:
            zero = text_centers.new_zeros(batch_size)
            empty = text_centers.new_zeros((batch_size, 0))
            return {
                "dist_text": empty,
                "dist_img": empty,
                "assign_text": empty,
                "assign_img": empty,
                "u_ale": zero,
            }

        dist_text = self.pairwise_squared_distance(text_centers, mem_text)
        dist_img = self.pairwise_squared_distance(img_centers, mem_img)
        assign_text = torch.softmax(-dist_text / self.tau, dim=1)
        assign_img = torch.softmax(-dist_img / self.tau, dim=1)
        support_mean = 0.5 * (assign_text + assign_img)
        kl_text = (
            assign_text * (torch.log(assign_text + self.eps) - torch.log(support_mean + self.eps))
        ).sum(dim=1)
        kl_img = (
            assign_img * (torch.log(assign_img + self.eps) - torch.log(support_mean + self.eps))
        ).sum(dim=1)
        jsd = 0.5 * kl_text + 0.5 * kl_img
        return {
            "dist_text": dist_text,
            "dist_img": dist_img,
            "assign_text": assign_text,
            "assign_img": assign_img,
            "u_ale": (jsd / self.log2).clamp(0.0, 1.0),
        }


class EACCLoss(nn.Module):
    """Implements the epistemic-aleatoric cognitive calibration loss."""

    def __init__(self, lambda_conf: float):
        super().__init__()
        self.lambda_conf = lambda_conf

    def forward(self, sigma_mix: torch.Tensor, u_ale: torch.Tensor) -> Dict[str, torch.Tensor]:
        sigma_sq = sigma_mix ** 2
        u_epi = torch.sqrt(sigma_sq.mean(dim=1))
        loss_align = ((u_epi - u_ale) ** 2).mean()
        loss_conf = ((1.0 - u_ale) * sigma_sq.sum(dim=1)).mean()
        return {
            "u_epi": u_epi,
            "align": loss_align,
            "conf": loss_conf,
            "eacc": loss_align + self.lambda_conf * loss_conf,
        }


class GlobalClassPrototypesTracker(nn.Module):
    """Tracks class-wise Gaussian prototypes with EMA updates."""

    def __init__(self, feature_dim: int, momentum: float = 0.9, eps: float = 1e-8):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("class_means", torch.zeros(2, feature_dim))
        self.register_buffer("class_vars", torch.zeros(2, feature_dim))
        self.register_buffer("class_seen", torch.zeros(2, dtype=torch.bool))

    def get_std(self) -> torch.Tensor:
        return torch.sqrt(self.class_vars.clamp_min(self.eps))

    @torch.no_grad()
    def update(self, mix_means: torch.Tensor, mix_sigmas: torch.Tensor, labels: torch.Tensor) -> None:
        mix_vars = mix_sigmas ** 2
        for class_idx in range(2):
            class_mask = labels == class_idx
            if not class_mask.any():
                continue
            batch_mean = mix_means[class_mask].mean(dim=0)
            batch_var = mix_vars[class_mask].mean(dim=0)
            if not bool(self.class_seen[class_idx].item()):
                self.class_means[class_idx].copy_(batch_mean)
                self.class_vars[class_idx].copy_(batch_var)
                self.class_seen[class_idx] = True
            else:
                self.class_means[class_idx].mul_(self.momentum).add_(batch_mean, alpha=1.0 - self.momentum)
                self.class_vars[class_idx].mul_(self.momentum).add_(batch_var, alpha=1.0 - self.momentum)


class Wasserstein2GeodesicClassifier(nn.Module):
    """Computes W2-style class distances over mean and diagonal std."""

    def forward(
        self,
        mix_means: torch.Tensor,
        mix_sigmas: torch.Tensor,
        prototype_means: torch.Tensor,
        prototype_stds: torch.Tensor,
        prototype_seen: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size = mix_means.size(0)
        if not bool(prototype_seen.all().item()):
            zero = mix_means.new_zeros(batch_size)
            return {
                "dist_0": zero,
                "dist_1": zero,
                "logits": zero,
                "probs": torch.sigmoid(zero),
                "two_class_logits": torch.stack([-0.5 * zero, 0.5 * zero], dim=-1),
            }
        dist_0 = ((mix_means - prototype_means[0]) ** 2).sum(dim=1) + ((mix_sigmas - prototype_stds[0]) ** 2).sum(dim=1)
        dist_1 = ((mix_means - prototype_means[1]) ** 2).sum(dim=1) + ((mix_sigmas - prototype_stds[1]) ** 2).sum(dim=1)
        logits = dist_0 - dist_1
        return {
            "dist_0": dist_0,
            "dist_1": dist_1,
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "two_class_logits": torch.stack([-0.5 * logits, 0.5 * logits], dim=-1),
        }


class ReviewProbabilisticToxCN(nn.Module):
    """Compact core model used for anonymous review."""

    def __init__(self, vision_encoder: nn.Module, text_encoder: nn.Module, config: Optional[ReviewConfig] = None):
        super().__init__()
        self.vit = vision_encoder
        self.bert = text_encoder
        self.cfg = config or ReviewConfig()

        vit_hidden_size = self.vit.config.hidden_size
        bert_hidden_size = self.bert.config.hidden_size
        fused_hidden_size = bert_hidden_size + vit_hidden_size
        uncertainty_dim = self.cfg.uncertainty_dim or bert_hidden_size

        self.dropout = nn.Dropout(self.cfg.dropout)
        self.classifier = nn.Linear(fused_hidden_size, self.cfg.num_labels)
        self.text_classifier = nn.Linear(bert_hidden_size, self.cfg.num_labels)
        self.img_classifier = nn.Linear(fused_hidden_size, self.cfg.num_labels)

        self.text_center_proj = nn.Linear(bert_hidden_size, uncertainty_dim)
        self.img_center_proj = nn.Linear(fused_hidden_size, uncertainty_dim)
        self.mix_center_proj = nn.Linear(fused_hidden_size, uncertainty_dim)

        self.text_sigma_pooler = StdPooler(bert_hidden_size, uncertainty_dim, eps=self.cfg.eps)
        self.img_sigma_pooler = StdPooler(fused_hidden_size, uncertainty_dim, eps=self.cfg.eps)
        self.mix_sigma_pooler = StdPooler(fused_hidden_size, uncertainty_dim, eps=self.cfg.eps)

        self.shared_memory = SharedMemoryBank(self.cfg.memory_bank_size, uncertainty_dim)
        self.soft_topology = SoftTopologyAleatoric(self.cfg.topology_temperature, eps=self.cfg.eps)
        self.eacc_loss = EACCLoss(self.cfg.eacc_lambda)
        self.prototype_tracker = GlobalClassPrototypesTracker(
            uncertainty_dim,
            momentum=self.cfg.prototype_ema,
            eps=self.cfg.eps,
        )
        self.w2_classifier = Wasserstein2GeodesicClassifier()
        self.w2_bce = nn.BCEWithLogitsLoss()

        if hasattr(self.bert, "config") and hasattr(self.bert, "embeddings"):
            self.bert.config.type_vocab_size = 4
            self.bert.embeddings.token_type_embeddings = nn.Embedding(self.bert.config.type_vocab_size, bert_hidden_size)
            if hasattr(self.bert, "_init_weights"):
                self.bert._init_weights(self.bert.embeddings.token_type_embeddings)

    @staticmethod
    def masked_average(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.float()
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return torch.sum(sequence * mask.unsqueeze(-1), dim=1) / denom

    def encode_features(
        self,
        text: torch.Tensor,
        text_attention: torch.Tensor,
        vilt_img: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        text_hidden_states = self.bert(
            input_ids=text,
            attention_mask=text_attention,
            token_type_ids=token_type_ids,
        )[0]
        vit_outputs = self.vit(pixel_values=vilt_img)
        pool_output = vit_outputs[1]

        img_token_mask = token_type_ids == 1
        text_token_mask = token_type_ids == 2
        text_features = self.masked_average(text_hidden_states, text_token_mask)
        img_text_features = self.masked_average(text_hidden_states, img_token_mask)
        hidden_states_mean = self.masked_average(text_hidden_states, text_attention > 0)

        img_features = torch.cat([pool_output, img_text_features], dim=-1)
        mix_features = torch.cat([pool_output, hidden_states_mean], dim=-1)

        return {
            "text": {
                "mean": F.normalize(self.text_center_proj(text_features), p=2, dim=1),
                "sigma": self.text_sigma_pooler(text_features),
            },
            "img": {
                "mean": F.normalize(self.img_center_proj(img_features), p=2, dim=1),
                "sigma": self.img_sigma_pooler(img_features),
            },
            "mix": {
                "mean": F.normalize(self.mix_center_proj(mix_features), p=2, dim=1),
                "sigma": self.mix_sigma_pooler(mix_features),
            },
            "raw_features": {
                "text": text_features,
                "img": img_features,
                "mix": mix_features,
            },
        }

    @torch.no_grad()
    def update_trackers(self, features: Dict[str, Dict[str, torch.Tensor]], labels: torch.Tensor) -> None:
        if self.cfg.enable_w2:
            self.prototype_tracker.update(features["mix"]["mean"].detach(), features["mix"]["sigma"].detach(), labels.detach())
        if self.cfg.enable_topology_eacc:
            self.shared_memory.enqueue(features["text"]["mean"].detach(), features["img"]["mean"].detach())

    def forward(
        self,
        text: torch.Tensor,
        text_attention: torch.Tensor,
        vilt_img: torch.Tensor,
        token_type_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        use_uncertainty: bool = True,
    ) -> Dict[str, object]:
        features = self.encode_features(text, text_attention, vilt_img, token_type_ids)
        raw_features = features["raw_features"]
        deterministic_logits = self.classifier(self.dropout(raw_features["mix"]))
        img_logits = self.img_classifier(self.dropout(raw_features["img"]))
        text_logits = self.text_classifier(self.dropout(raw_features["text"]))

        outputs: Dict[str, object] = {
            "logits": deterministic_logits,
            "img_logits": img_logits,
            "text_logits": text_logits,
            "w2_logits": None,
            "uncertainty_losses": None,
            "features": features,
        }
        if not use_uncertainty or not self.cfg.enable_uncertainty:
            return outputs

        if self.cfg.enable_topology_eacc:
            mem_text, mem_img = self.shared_memory.get_memory()
            topology_outputs = self.soft_topology(features["text"]["mean"], features["img"]["mean"], mem_text, mem_img)
        else:
            batch_size = features["mix"]["mean"].size(0)
            zero = features["mix"]["mean"].new_zeros(batch_size)
            empty = features["mix"]["mean"].new_zeros((batch_size, 0))
            topology_outputs = {
                "dist_text": empty,
                "dist_img": empty,
                "assign_text": empty,
                "assign_img": empty,
                "u_ale": zero,
            }

        if self.cfg.enable_w2:
            w2_outputs = self.w2_classifier(
                features["mix"]["mean"],
                features["mix"]["sigma"],
                self.prototype_tracker.class_means,
                self.prototype_tracker.get_std(),
                self.prototype_tracker.class_seen,
            )
            fused_logits = deterministic_logits + w2_outputs["two_class_logits"]
        else:
            batch_size = features["mix"]["mean"].size(0)
            zero = features["mix"]["mean"].new_zeros(batch_size)
            w2_outputs = {
                "dist_0": zero,
                "dist_1": zero,
                "logits": zero,
                "probs": torch.sigmoid(zero),
                "two_class_logits": torch.stack([-0.5 * zero, 0.5 * zero], dim=-1),
            }
            fused_logits = deterministic_logits

        outputs["logits"] = fused_logits
        outputs["w2_logits"] = w2_outputs["logits"]

        if labels is not None:
            if self.cfg.enable_topology_eacc:
                eacc_outputs = self.eacc_loss(features["mix"]["sigma"], topology_outputs["u_ale"])
            else:
                scalar_zero = features["mix"]["mean"].new_zeros(())
                vector_zero = features["mix"]["mean"].new_zeros(features["mix"]["mean"].size(0))
                eacc_outputs = {
                    "u_epi": vector_zero,
                    "align": scalar_zero,
                    "conf": scalar_zero,
                    "eacc": scalar_zero,
                }
            w2_loss = self.w2_bce(w2_outputs["logits"], labels.float()) if self.cfg.enable_w2 else labels.new_zeros(())
            outputs["uncertainty_losses"] = {
                "aleatoric": topology_outputs["u_ale"],
                "epistemic": eacc_outputs["u_epi"],
                "align": eacc_outputs["align"],
                "conf": eacc_outputs["conf"],
                "eacc": eacc_outputs["eacc"],
                "w2_classification": w2_loss,
            }
        return outputs

    def warmup_forward(
        self,
        text: torch.Tensor,
        text_attention: torch.Tensor,
        vilt_img: torch.Tensor,
        token_type_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        return self.forward(text, text_attention, vilt_img, token_type_ids, labels=labels, use_uncertainty=False)

    def compute_losses(
        self,
        outputs: Dict[str, object],
        labels: torch.Tensor,
        text_labels: torch.Tensor,
        img_labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        loss_func = nn.CrossEntropyLoss()
        mix_loss = loss_func(outputs["logits"], labels.long())
        text_loss = loss_func(outputs["text_logits"], text_labels.long())
        img_loss = loss_func(outputs["img_logits"], img_labels.long())
        deterministic_loss = mix_loss + 0.5 * text_loss + 0.5 * img_loss

        uncertainty_losses = outputs["uncertainty_losses"]
        if uncertainty_losses is None or not self.cfg.enable_uncertainty:
            return {
                "mix": mix_loss,
                "text": text_loss,
                "img": img_loss,
                "deterministic": deterministic_loss,
                "probabilistic": deterministic_loss.new_zeros(()),
                "total": deterministic_loss,
            }

        probabilistic_loss = uncertainty_losses["w2_classification"] + self.cfg.uncertainty_weight * uncertainty_losses["eacc"]
        total_loss = self.cfg.alpha * deterministic_loss + self.cfg.beta * probabilistic_loss
        return {
            "mix": mix_loss,
            "text": text_loss,
            "img": img_loss,
            "deterministic": deterministic_loss,
            "probabilistic": probabilistic_loss,
            "total": total_loss,
        }
