"""Training losses and samplers for Flow Matching (rectified flow) and DDPM/DDIM, with CFG."""
import math

import torch


class FM:
    """x_t = (1-t) x0 + t x1, x0 ~ N(0,I), x1 = data, v = x1 - x0."""

    def loss(self, net, x1, cond, drop):
        t = torch.rand(x1.shape[0], device=x1.device)
        x0 = torch.randn_like(x1)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        return ((net(xt, t, cond, drop) - (x1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, net, cond, shape, steps=50, w=1.0, method='euler'):
        x = torch.randn(shape, device=cond.device)
        ts = torch.linspace(0, 1, steps + 1, device=cond.device)
        v = lambda x, t: cfg(net, x, t, cond, w)
        for i in range(steps):
            t, dt = ts[i], ts[i + 1] - ts[i]
            d = v(x, t.expand(x.shape[0]))
            if method == 'heun' and i < steps - 1:
                d2 = v(x + dt * d, ts[i + 1].expand(x.shape[0]))
                d = (d + d2) / 2
            x = x + dt * d
        return x


class DDPM:
    """Cosine schedule, eps-prediction, T=1000. Net time input is t/T in [0,1)."""

    def __init__(self, T=1000):
        self.T = T
        s = torch.linspace(0, T, T + 1) / T
        ab = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        ab = ab / ab[0]
        self.ab = ab[1:].clamp(1e-5, 1.0)

    def loss(self, net, x0, cond, drop):
        ab = self.ab.to(x0.device)
        k = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)
        a = ab[k][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        return ((net(xt, k.float() / self.T, cond, drop) - eps) ** 2).mean()

    @torch.no_grad()
    def sample(self, net, cond, shape, steps=50, w=1.0, method='ddim'):
        ab = self.ab.to(cond.device)
        x = torch.randn(shape, device=cond.device)
        ks = torch.linspace(self.T - 1, 0, steps, device=cond.device).round().long()
        for i, k in enumerate(ks):
            a = ab[k]
            a_prev = ab[ks[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=x.device)
            eps = cfg(net, x, (k.float() / self.T).expand(x.shape[0]), cond, w)
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-20, 20)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x


def cfg(net, x, t, cond, w):
    if w == 1.0:
        return net(x, t, cond)
    B = x.shape[0]
    drop = torch.cat([torch.zeros(B, dtype=torch.bool), torch.ones(B, dtype=torch.bool)]).to(x.device)
    out = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([cond, cond]), drop)
    c, u = out.chunk(2)
    return u + w * (c - u)


METHODS = {'fm': FM, 'ddpm': DDPM}
