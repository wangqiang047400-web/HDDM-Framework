import math
import torch
from torch.nn import functional as F


def sign_consensus_mask(tensors):
    signs = torch.sign(tensors)
    sign_sum = torch.sum(signs, dim=0)
    return (signs == sign_sum.sign()) & (sign_sum != 0)


def normalized(values):
    total = values.sum()
    if total == 0:
        return torch.full_like(values, 1 / values.numel())
    return values / total


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.expand_as(a).flatten(1), dim=1)


class TaskAdaptiveDynamicMerge:
    def __init__(
        self,
        subspace_rank=64,
        energy_threshold=0.95,
        reg_lambda=0.001,
        eta=0.1,
        rho=0.1,
        kappa=0.2,
    ):
        if not (
            subspace_rank >= 1
            and 0 < energy_threshold <= 1
            and reg_lambda > 0
            and 0 <= eta <= 1
            and 0 <= rho <= 1
            and 0 < kappa <= 1
        ):
            raise ValueError("Invalid merge settings")
        self.rank = subspace_rank
        self.energy = energy_threshold
        self.reg = reg_lambda
        self.eta = eta
        self.rho = rho
        self.kappa = kappa

    def _estimate_dynamic_rank(self, s):
        cumulative = s.square().cumsum(0)
        if cumulative[-1] == 0:
            return 0
        index = torch.searchsorted(cumulative, self.energy * cumulative[-1])
        return min(self.rank, int(index) + 1, len(s))

    def _project_weights(self, tensors, U_joint):
        alpha = tensors @ U_joint
        recon = alpha @ U_joint.T
        beta = tensors - recon
        return alpha, beta

    @torch.no_grad()
    def merge_tensors(self, base, experts, activations, grads, feedback):
        D = experts.float() - base.float()
        mean = D.mean(0)
        if not all(torch.isfinite(x).all() for x in (D, activations, grads, feedback)):
            raise ValueError("Nonfinite merge input")
        if (
            D.ndim != 3
            or D.shape != grads.shape
            or activations.ndim != 2
            or activations.shape[1] != D.shape[-1]
            or feedback.shape != (D.shape[0],)
        ):
            raise ValueError("Incompatible layer shapes")

        def fallback():
            return base.float() + mean, dict(rank=0, mode="mean")

        try:
            _, s, vh = torch.linalg.svd(activations.float(), full_matrices=False)
        except torch.linalg.LinAlgError:
            return fallback()
        rank = self._estimate_dynamic_rank(s)
        if not rank:
            return fallback()
        P = vh[:rank].T.contiguous()
        C, E = self._project_weights(D, P)
        C = C * sign_consensus_mask(C)
        strength = C.square().mean((0, 1))
        top = strength.argsort(descending=True, stable=True)[
            : math.ceil(rank * self.kappa)
        ]
        mask = torch.zeros_like(strength)
        mask[top] = 1
        C = C * mask
        amplitude = normalized(C.square().mean((1, 2)).sqrt())
        density = (C != 0).float().mean((1, 2))
        similarity = cosine(D, mean).clamp_min(0)
        scores = amplitude * density * similarity
        initial = (scores + self.reg / len(D)) / (scores.sum() + self.reg)
        gradient = cosine(-grads.float() @ P, C)
        candidate = (initial.log() + feedback.float() + gradient).softmax(0)
        mu = (1 - self.eta) * initial + self.eta * candidate
        zeta = normalized(mu * E.square().mean((1, 2)).sqrt())
        shared = (mu[:, None, None] * C).sum(0) @ P.T
        residual = (zeta[:, None, None] * E).sum(0)
        result = base.float() + (1 - self.rho) * (shared + residual) + self.rho * mean
        return result, dict(
            rank=rank,
            initial=initial.tolist(),
            candidate=candidate.tolist(),
            mu=mu.tolist(),
            zeta=zeta.tolist(),
            gradient=gradient.tolist(),
        )
