import torch
from torch import nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange

from tqdm.auto import tqdm

from dit import DiT


def normalize_to_neg1_1(x):
    return x * 2 - 1

def unnormalize_to_0_1(x):
    return (x + 1) * 0.5

class RectifiedFlow(nn.Module):
    def __init__(
        self,
        net: DiT,
        device="cuda",
        channels=3,
        image_size=32,
        num_classes=10,
        time_sampler="logit_normal",
        logit_normal_mu=0.0,
        logit_normal_sigma=1.0,
        loss_weighting="none",
    ):
        super().__init__()
        self.net = net
        self.device = device
        self.channels = channels
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_cond = num_classes is not None
        self.time_sampler = time_sampler
        self.logit_normal_mu = logit_normal_mu
        self.logit_normal_sigma = logit_normal_sigma
        self.loss_weighting = loss_weighting

    def sample_time(self, batch_size):
        if self.time_sampler == "logit_normal":
            t = (
                torch.randn((batch_size,), device=self.device)
                * self.logit_normal_sigma
                + self.logit_normal_mu
            ).sigmoid()
        elif self.time_sampler == "uniform":
            t = torch.rand((batch_size,), device=self.device)
        elif self.time_sampler == "beta":
            beta_dist = torch.distributions.Beta(
                torch.tensor(2.0, device=self.device),
                torch.tensor(2.0, device=self.device),
            )
            t = beta_dist.sample((batch_size,))
        else:
            raise ValueError(f"Unknown time sampler: {self.time_sampler}")
        return t.clamp(1e-4, 1 - 1e-4)

    def loss_weight(self, t):
        if self.loss_weighting == "none":
            return torch.ones_like(t)
        if self.loss_weighting == "bell":
            return 4.0 * t * (1.0 - t)
        if self.loss_weighting == "edge":
            return 1.0 / (4.0 * t * (1.0 - t) + 0.1)
        raise ValueError(f"Unknown loss weighting: {self.loss_weighting}")

    def forward(self, x, c=None):
        t = self.sample_time(x.shape[0])
        
        t_ = rearrange(t, "b -> b 1 1 1")
        z = torch.randn_like(x)
        x = normalize_to_neg1_1(x)
        z_t = (1 - t_) * x + t_ * z
        v_t = self.net(z_t, t, c)
        target = z - x
        loss = F.mse_loss(target, v_t, reduction="none")
        loss = loss.mean(dim=(1, 2, 3))
        loss = loss * self.loss_weight(t)
        return loss.mean()

    def velocity(self, z, t, y, cfg_scale):
        if self.use_cond:
            return self.net.forward_with_cfg(z, t, y, cfg_scale)
        return self.net(z, t)
    
    @torch.no_grad()
    def sample(
        self,
        batch_size,
        cfg_scale=5.0,
        sample_steps=50,
        return_all_steps=False,
        solver="euler",
    ):
        if self.use_cond:
            y = torch.randint(0, self.num_classes, (batch_size,), device=self.device)
        
        z = torch.randn((batch_size, self.channels, self.image_size, self.image_size), device=self.device)
        
        images = [z]
        t_span = torch.linspace(1, 0, sample_steps + 1, device=self.device)
        dt = 1.0 / sample_steps
        for i in tqdm(range(sample_steps)):
            t = t_span[i]
            v_t = self.velocity(z, t, y, cfg_scale)
            if solver == "heun" and i < sample_steps - 1:
                z_euler = z - v_t * dt
                v_next = self.velocity(z_euler, t_span[i + 1], y, cfg_scale)
                z = z - 0.5 * (v_t + v_next) * dt
            elif solver == "euler":
                z = z - v_t * dt
            else:
                z = z - v_t * dt
            images.append(z)
        
        z = unnormalize_to_0_1(z.clip(-1, 1))
        
        if return_all_steps:
            return z, torch.stack(images)
        return z
        
    
    @torch.no_grad()
    def sample_each_class(
        self,
        n_per_class,
        cfg_scale=5.0,
        sample_steps=50,
        return_all_steps=False,
        solver="euler",
    ):
        c = torch.arange(self.num_classes, device=self.device).repeat(n_per_class)
        z = torch.randn(self.num_classes * n_per_class, self.channels, self.image_size, self.image_size, device=self.device)
        
        images = []
        t_span = torch.linspace(1, 0, sample_steps + 1, device=self.device)
        dt = 1.0 / sample_steps
        for i in tqdm(range(sample_steps)):
            t = t_span[i]
            v_t = self.net.forward_with_cfg(z, t, c, cfg_scale)
            if solver == "heun" and i < sample_steps - 1:
                z_euler = z - v_t * dt
                v_next = self.net.forward_with_cfg(z_euler, t_span[i + 1], c, cfg_scale)
                z = z - 0.5 * (v_t + v_next) * dt
            elif solver == "euler":
                z = z - v_t * dt
            else:
                z = z - v_t * dt
            images.append(z)
        
        z = unnormalize_to_0_1(z.clip(-1, 1))
        
        if return_all_steps:
            return z, torch.stack(images)
        return z
