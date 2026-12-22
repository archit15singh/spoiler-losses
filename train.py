"""Change only the per-example objective."""
import torch
import torch.nn.functional as F

IDS = ['weight4','focal','asymmetric']


def loss(logits, y, variant):
    ce = F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    if variant == 'weight4':
        return (ce*(1+3*y)).mean()
    difficulty = -torch.expm1(-ce)
    if variant == 'focal':
        return (ce*difficulty.square()).mean()
    if variant == 'asymmetric':
        return (ce*torch.where(y.bool(),1.,difficulty.square())).mean()
    raise ValueError(variant)
