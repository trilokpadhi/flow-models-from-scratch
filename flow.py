import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)

def flow_pair(clean, t):
    # clean: [B, ...], t: [B]. One noise level per example.
    noise = torch.randn_like(clean)
    w = t.reshape(-1, *([1] * (clean.ndim - 1)))
    noisy = (1 - w) * clean + w * noise  # y_t
    velocity = noise - clean            # dy_t / dt
    return noisy, velocity

def sample_data(batch_size):
    theta = 2 * torch.pi * torch.rand(batch_size)
    radius = 1.0 + torch.randint(0, 2, (batch_size,)).float()
    points = radius[:, None] * torch.stack(
        [theta.cos(), theta.sin()], dim=-1
    )
    return points + 0.04 * torch.randn_like(points)

model = nn.Sequential(
    nn.Linear(3, 64), nn.SiLU(),   # x coordinate, y coordinate, flow time
    nn.Linear(64, 64), nn.SiLU(),
    nn.Linear(64, 2),              # velocity in each coordinate
)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(10_000):
    y = sample_data(256)                        # [256, 2]
    t = torch.rand(y.shape[0])                  # [256]
    y_t, target_v = flow_pair(y, t)
    pred_v = model(torch.cat([y_t, t[:, None]], dim=-1))
    loss = F.mse_loss(pred_v, target_v)

    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

# Generate fresh points: go from noise (t=1) to data (t=0).
with torch.no_grad():
    x = torch.randn(256, 2)
    for s, s_next in zip(torch.linspace(1, 0, 41)[:-1],
                         torch.linspace(1, 0, 41)[1:]):
        v = model(torch.cat([x, s.expand(len(x), 1)], dim=-1))
        x = x + (s_next - s) * v
# x now contains generated points.

import matplotlib.pyplot as plt

real = sample_data(256)
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].scatter(real[:, 0], real[:, 1], s=5); ax[0].set_title("real data")
ax[1].scatter(x[:, 0], x[:, 1], s=5); ax[1].set_title("generated")
for a in ax:
    a.set_aspect("equal"); a.set_xlim(-3, 3); a.set_ylim(-3, 3)
plt.savefig("rings_10k.png", dpi=150)
plt.show()