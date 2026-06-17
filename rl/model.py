"""Policy/value network for Spout: Nature-CNN over the 2-channel local view,
fused with a small MLP over scalar ship state."""

import torch
import torch.nn as nn


def layer_init(layer: nn.Module, std: float = 2.0**0.5, bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class SpoutPolicy(nn.Module):
    def __init__(self, num_scalars: int = 9, num_actions: int = 6, obs_size: int = 84):
        super().__init__()
        assert obs_size == 84, "conv stack is sized for 84x84"
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(2, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )
        self.scalar_mlp = nn.Sequential(
            layer_init(nn.Linear(num_scalars, 64)),
            nn.ReLU(),
            layer_init(nn.Linear(64, 64)),
            nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(512 + 64, num_actions), std=0.01)
        self.critic = layer_init(nn.Linear(512 + 64, 1), std=1.0)

    def features(self, img: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.cnn(img), self.scalar_mlp(scalars)], dim=1)

    def value(self, img: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        return self.critic(self.features(img, scalars)).squeeze(-1)

    def action_value(
        self,
        img: torch.Tensor,
        scalars: torch.Tensor,
        action: torch.Tensor | None = None,
        greedy: bool = False,
    ):
        h = self.features(img, scalars)
        logits = self.actor(h)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if greedy else dist.sample()
        return (
            action,
            dist.log_prob(action),
            dist.entropy(),
            self.critic(h).squeeze(-1),
        )
