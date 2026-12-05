import torch
from torch.nn import Module


class BetaNLLLoss(Module):
    """Implementation of beta-NLL as in https://github.com/martius-lab/beta-nll

    :param beta: Parameter from range [0, 1] controlling relative
        weighting between data points, where `0` corresponds to
        high weight on low error points and `1` to an equal weighting.
    """

    def __init__(self, beta=0.5):
        super().__init__()
        self.beta = beta

    def forward(self, mean, variance, target):
        """
        :param mean: Predicted mean of shape B x D
        :param variance: Predicted variance of shape B x D
        :param target: Target of shape B x D
        :returns: Scalar loss, averaged over all elements
        """
        loss = 0.5 * ((target - mean) ** 2 / variance + variance.log())
        if self.beta > 0:
            return torch.mean(loss * (variance.detach() ** self.beta))
        return torch.mean(loss)
