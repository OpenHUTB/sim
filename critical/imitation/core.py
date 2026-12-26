import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OBS_NAMES = [
    "speed/15",
    "lane_offset/4",
    "heading_sin",
    "heading_cos",
    "target_forward/50",
    "target_lateral/10",
    "relative_forward_speed/15",
    "relative_lateral_speed/5",
    "target_valid",
    "remaining/80",
]
ACTION_NAMES = ["longitudinal"]


def mlp(n, out):
    return nn.Sequential(
        nn.Linear(n, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, out),
    )


class ContinuousPPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(10, 1)
        self.critic = mlp(10, 1)
        self.log_std = nn.Parameter(torch.full((1,), -1.0))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=3e-4)

    def distribution(self, s):
        return torch.distributions.Normal(
            self.actor(s), self.log_std.clamp(-4, 1).exp()
        )

    def log_prob(self, s, a):
        y = a.clamp(-0.999999, 0.999999)
        z = 0.5 * (torch.log1p(y) - torch.log1p(-y))
        jac = torch.log(1 - y * y + 1e-6)
        return (self.distribution(s).log_prob(z) - jac).sum(-1)

    @torch.no_grad()
    def act(self, s, deterministic=False):
        st = torch.as_tensor(s, dtype=torch.float32).reshape(1, -1)
        d = self.distribution(st)
        z = d.mean if deterministic else d.sample()
        y = torch.tanh(z)
        a = y.clamp(-0.999999, 0.999999)
        return a[0].numpy(), self.log_prob(st, a).item()

    def pretrain(self, states, actions, steps=200):
        losses = []
        self.bc_history = losses
        for _ in range(steps):
            idx = torch.randint(len(states), (min(128, len(states)),))
            prediction = torch.tanh(self.actor(states[idx]))
            target = actions[idx]
            loss = F.mse_loss(prediction, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss))
        return losses[-1] if losses else None

    def update(
        self,
        states,
        actions,
        old_lp,
        rewards,
        next_states,
        terminated,
        truncated,
        epochs=4,
    ):
        with torch.no_grad():
            values = self.critic(states).squeeze(-1)
            nv = self.critic(next_states).squeeze(-1)
            delta = rewards + 0.99 * (1 - terminated) * nv - values
            adv = torch.zeros_like(rewards)
            last = 0.0
            for i in reversed(range(len(rewards))):
                last = (
                    delta[i]
                    + 0.99
                    * 0.95
                    * (1 - torch.maximum(terminated[i], truncated[i]))
                    * last
                )
                adv[i] = last
            returns = adv + values
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        metrics = {}
        for _ in range(epochs):
            for idx in torch.randperm(len(states)).split(64):
                ratio = (self.log_prob(states[idx], actions[idx]) - old_lp[idx]).exp()
                policy = -torch.minimum(
                    ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]
                ).mean()
                value = F.mse_loss(self.critic(states[idx]).squeeze(-1), returns[idx])
                loss = policy + 0.5 * value
                if not torch.isfinite(loss):
                    raise RuntimeError("PPO 损失出现 NaN 或无穷值")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 0.5)
                self.optimizer.step()
                metrics = {"policy_loss": float(policy), "value_loss": float(value)}
        return metrics


class GAILDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(11, 1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=3e-4)

    def logits(self, s, a):
        return self.net(torch.cat((s, a), dim=-1)).squeeze(-1)

    def update(self, expert_s, expert_a, student_s, student_a, steps=4):
        for _ in range(steps):
            ei = torch.randint(len(expert_s), (128,))
            pi = torch.randint(len(student_s), (128,))
            e = self.logits(expert_s[ei], expert_a[ei])
            p = self.logits(student_s[pi], student_a[pi])
            loss = F.softplus(-e).mean() + F.softplus(p).mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()
        return float(loss)

    @torch.no_grad()
    def reward(self, s, a):
        # 模仿奖励为 -log(1-D)；此处不使用环境任务奖励。
        return F.softplus(self.logits(s, a)).clamp(max=20.0)


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)
