from typing import Optional, Sequence

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    """Focal Loss, described in https://arxiv.org/abs/1708.02002.

    It is an improvement over cross-entropy and is useful when there is a strong
    class imbalance.

    - `x` must contain raw (unnormalized) scores per class.
    - `y` must contain class labels.

    Shapes:
        - x: (batch_size, C) o (batch_size, C, d1, d2, ..., dK), K > 0.
        - y: (batch_size,) o (batch_size, d1, d2, ..., dK), K > 0.
    """

    def __init__(self,
                 alpha: Optional[Tensor] = None,
                 gamma: float = 0.,
                 reduction: str = 'mean',
                 ignore_index: int = -100):
        """Constructor.

        Args:
            alpha (Tensor, optional): Class weights. Defaults to `None`.
            gamma (float, optional): Constant described in the paper. Defaults to `0`.
            reduction (str, optional): `'mean'`, `'sum'` or `'none'`. Defaults to `'mean'`.
            ignore_index (int, optional): Class label to ignore. Defaults to `-100`.
        """
        if reduction not in ('mean', 'sum', 'none'):
            raise ValueError(
                'reduction must be one of: "mean", "sum", "none".')

        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

        self.nll_loss = nn.NLLLoss(
            weight=alpha, reduction='none', ignore_index=ignore_index)

    def __repr__(self):
        arg_keys = ['alpha', 'gamma', 'ignore_index', 'reduction']
        arg_vals = [self.__dict__[k] for k in arg_keys]
        arg_strs = [f'{k}={v!r}' for k, v in zip(arg_keys, arg_vals)]
        arg_str = ', '.join(arg_strs)
        return f'{type(self).__name__}({arg_str})'

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        if x.ndim > 2:
            # (N, C, d1, d2, ..., dK) --> (N * d1 * ... * dK, C)
            c = x.shape[1]
            x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
            # (N, d1, d2, ..., dK) --> (N * d1 * ... * dK,)
            y = y.view(-1)

        unignored_mask = y != self.ignore_index
        y = y[unignored_mask]
        if len(y) == 0:
            return torch.tensor(0.)
        x = x[unignored_mask]

        # Compute weighted cross entropy: -alpha * log(pt)
        # (alpha is already included in self.nll_loss)
        log_p = F.log_softmax(x, dim=-1)
        
        ce = self.nll_loss(log_p, y)

        # Select the true-class column for each row
        all_rows = torch.arange(len(x))
        log_pt = log_p[all_rows, y]

        # Compute the focal term: (1 - pt)^gamma
        pt = log_pt.exp()
        focal_term = (1 - pt)**self.gamma

        # Full loss: -alpha * ((1 - pt)^gamma) * log(pt)
        loss = focal_term * ce

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        return loss

class FocalLossWithSmoothing(nn.Module):
    """Focal Loss with label smoothing, described in https://arxiv.org/abs/1708.02002.

    This variant improves cross-entropy under class imbalance and adds label smoothing.

    - `x` contains raw (unnormalized) per-class scores.
    - `y` contains class labels.

    Shapes:
        - x: (batch_size, C) or (batch_size, C, d1, d2, ..., dK), K > 0.
        - y: (batch_size,) or (batch_size, d1, d2, ..., dK), K > 0.
    """

    def __init__(
        self,
        gamma: float,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = 'mean',
        ignore_index: int = -100,
    ):
        """Constructor.

        Args:
            gamma (float): Focal loss gamma parameter.
            alpha (Tensor, optional): Class weights. Defaults to `None`.
            label_smoothing (float, optional): Label smoothing factor. Defaults to `0`.
            reduction (str, optional): `'mean'`, `'sum'` or `'none'`. Defaults to `'mean'`.
            ignore_index (int, optional): Class label to ignore. Defaults to `-100`.
        """
        if reduction not in ('mean', 'sum', 'none'):
            raise ValueError('reduction must be one of: "mean", "sum", "none".')

        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction

        self.nll_loss = nn.NLLLoss(
            weight=alpha, reduction='none', ignore_index=ignore_index)

    def __repr__(self):
        arg_keys = ['alpha', 'gamma', 'ignore_index', 'reduction']
        arg_vals = [self.__dict__[k] for k in arg_keys]
        arg_strs = [f'{k}={v!r}' for k, v in zip(arg_keys, arg_vals)]
        arg_str = ', '.join(arg_strs)
        return f'{type(self).__name__}({arg_str})'

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            # (N, C, d1, d2, ..., dK) --> (N * d1 * ... * dK, C)
            c = x.shape[1]
            x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
            # (N, d1, d2, ..., dK) --> (N * d1 * ... * dK,)
            y = y.view(-1)

        unignored_mask = y != self.ignore_index
        y = y[unignored_mask]
        if len(y) == 0:
            return torch.tensor(0.)
        x = x[unignored_mask]

        # Apply label smoothing
        num_classes = x.size(1)
        one_hot = torch.zeros_like(x).scatter(1, y.view(-1, 1), 1)
        smoothed_labels = one_hot * (1 - self.label_smoothing) + self.label_smoothing / num_classes

        # Compute cross entropy against the smoothed label distribution (per-sample).
        log_p = F.log_softmax(x, dim=-1)
        ce = -(smoothed_labels * log_p).sum(dim=-1)
        if self.alpha is not None:
            alpha = self.alpha.to(x.device, dtype=x.dtype)
            ce = ce * alpha[y]

        # get true class column from each row
        all_rows = torch.arange(len(x))
        log_pt = log_p[all_rows, y]

        # Compute focal term: (1 - pt)^gamma
        pt = log_pt.exp()
        focal_term = (1 - pt)**self.gamma

        # Full loss
        loss = focal_term * ce

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        return loss