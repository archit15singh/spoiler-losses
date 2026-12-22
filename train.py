"""Change only the per-example objective."""
import torch
import torch.nn.functional as F

IDS = ['weight4','focal','asymmetric','rank','hard','smooth','gentle']


def loss(logits, y, variant):
    ce = F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    if variant == 'weight4':
        return (ce*(1+3*y)).mean()
    difficulty = -torch.expm1(-ce)
    if variant == 'focal':
        return (ce*difficulty.square()).mean()
    if variant == 'asymmetric':
        return (ce*torch.where(y.bool(),1.,difficulty.square())).mean()
    if variant == 'smooth':
        return F.binary_cross_entropy_with_logits(logits,.98*y+.01)
    if variant == 'gentle':
        return (ce*(difficulty+1e-6).sqrt()).mean()
    if variant in ('rank','hard'):
        # Mask invalid pairs. The BCE term still trains batches without a positive.
        pairs = y[:,None]*(1-y[None,:])
        if variant == 'hard':
            negatives = logits.detach().masked_fill(y.bool(),-torch.inf)
            keep = torch.zeros_like(y).scatter_(0,negatives.topk(min(4,len(y))).indices,1.)
            pairs = pairs*keep[None,:]
        errors = F.softplus(logits[None,:]-logits[:,None])
        return ce.mean()+.2*(errors*pairs).sum()/pairs.sum().clamp_min(1)
    raise ValueError(variant)
