import torch

def bce_with_logits_torch(logits, targets):
    loss = (
        torch.clamp(logits, min=0)
        - logits * targets
        + torch.log1p(torch.exp(-torch.abs(logits)))
    )

    return round(loss.mean().item(), 4)

import torch.nn.functional as F

def bce_with_logits(logits, targets):
    loss = F.binary_cross_entropy_with_logits(logits, targets)

    return round(loss.item(), 4)