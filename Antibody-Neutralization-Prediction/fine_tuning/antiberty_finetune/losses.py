import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(torch.nn.Module):
    """
    Focal Loss for binary classification with class imbalance.

    This loss:
    - Extends binary cross-entropy with logits.
    - Down-weights easy examples and focuses learning on hard samples.
    """
    def __init__(self, alpha=0.15, gamma=1, reduction='mean', pos_weight=None):
        super(FocalLoss, self).__init__()
        """
        Initialize the Focal Loss.
        """
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        """
        Compute the Focal Loss.

        Inputs:
        - inputs: raw logits of shape (B,) or (B, 1).
        - targets: binary labels of shape (B,), values in {0, 1}.

        Output:
        - Scalar loss (or tensor if reduction='none').
        """
        # Binary cross-entropy with logits (no reduction)
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none', 
                                                      pos_weight=self.pos_weight).to(inputs.device)
        # Compute focal modulation term
        # pt = probability of the true class
        pt = torch.exp(-BCE_loss)
        
        # Apply focal loss formulation
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss
    
    def get_params(self):
        """
        Return loss hyperparameters in a JSON-serializable format.
        For experiment logging and reproducibility.
        """
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "reduction": self.reduction,
            "pos_weight": self.pos_weight.tolist() if self.pos_weight is not None else None
        }
