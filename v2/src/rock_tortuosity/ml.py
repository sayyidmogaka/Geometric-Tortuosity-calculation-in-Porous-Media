"""Experimental dimension-specific CNN surrogate, trained by the training module."""
import torch
from torch import nn

class TortuosityCNN(nn.Module):
    def __init__(self, ndim):
        super().__init__()
        if ndim not in (1, 2, 3):
            raise ValueError('ndim must be 1, 2 or 3')
        conv,pool={1:(nn.Conv1d,nn.AdaptiveAvgPool1d),2:(nn.Conv2d,nn.AdaptiveAvgPool2d),3:(nn.Conv3d,nn.AdaptiveAvgPool3d)}[ndim]
        self.features=nn.Sequential(conv(1,16,3,padding=1),nn.ReLU(),conv(16,32,3,padding=1),nn.ReLU(),pool(1),nn.Flatten())
        self.head=nn.Linear(32+ndim,2)
    def forward(self, mask, axis_onehot):
        z=self.head(torch.cat([self.features(mask),axis_onehot],dim=1))
        return {"percolation_logit":z[:,0],"tortuosity":1+torch.nn.functional.softplus(z[:,1])}

def loss(pred, percolates, tau):
    cls=nn.functional.binary_cross_entropy_with_logits(pred["percolation_logit"],percolates.float())
    valid=percolates.bool()
    return cls+ (nn.functional.smooth_l1_loss(pred["tortuosity"][valid],tau[valid]) if valid.any() else 0)
