import torch 
import numpy as np
import matplotlib.pyplot as plt


class VELoss:
    """ The variance exploding loss function for training score-based generative models.
        Args:
            marginal_prob_std: A function that gives the standard deviation of 
              the perturbation kernel.
            eps: A tolerance value for numerical stability.

    """

    def __init__(self, marginal_prob_std, eps=1e-5):
        self.marginal_prob_std = marginal_prob_std
        self.eps = eps

    def __call__(self, net, x, condition: torch.Tensor | None = None):
        """ Args:
            net: A PyTorch network instance that represents a 
              time-dependent score-based model.
            x: A mini-batch of training data.    
        """

        random_t = torch.rand(x.shape[0], device=x.device) * (1. - self.eps) + self.eps  
        z = torch.randn_like(x)
        std = self.marginal_prob_std(random_t)

        perturbed_x = x + z * std[:, None, None, None]
        if condition is not None:
            if condition.ndim == 3:
                condition = condition.unsqueeze(0)
            if condition.shape[0] != perturbed_x.shape[0]:
                raise ValueError("Condition batch size does not match input batch size.")
            if condition.shape[-2:] != perturbed_x.shape[-2:]:
                raise ValueError("Condition spatial dims do not match input.")
            model_in = torch.cat([perturbed_x, condition], dim=1)
        else:
            model_in = perturbed_x
        score = net(model_in, random_t)

        loss = torch.mean(torch.sum((score * std[:, None, None, None] + z)**2, dim=(1,2,3)))

        return loss
