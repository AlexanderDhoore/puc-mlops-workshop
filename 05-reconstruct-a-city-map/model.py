"""Forward accepts only visible counts, the mask, past weekly medians and the clock."""
import torch
from torch import nn


class CityDenoiser(nn.Module):
    def __init__(self, scale, width=16):
        super().__init__()
        self.register_buffer("scale", scale)
        zones = len(scale)
        self.encoder = nn.Sequential(nn.Linear(3*zones+4, 128), nn.SiLU(), nn.Linear(128, width), nn.SiLU())
        self.decoder = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, zones))

    def encode(self, visible, hidden, baseline, clock):
        residual = torch.asinh((visible - baseline) / self.scale).masked_fill(hidden, 0)
        features = torch.cat([residual, hidden.float(), torch.log1p(baseline/self.scale), clock], dim=1)
        return self.encoder(features)

    def forward(self, visible, hidden, baseline, clock):
        embedding = self.encode(visible, hidden, baseline, clock)
        adjustment = self.scale * self.decoder(embedding)
        return (baseline + adjustment).clamp_min(0)


@torch.inference_mode()
def reconstruct_zone(net, actual, history, clock, zone):
    """Estimate one zone across a batch of hours without showing its observation."""
    hidden = torch.zeros_like(actual, dtype=torch.bool)
    hidden[:, zone] = True
    visible = actual.masked_fill(hidden, 0)
    return net(visible, hidden, history, clock)[:, zone]


def load_checkpoint(zones):
    from city import CHECKPOINT

    if not CHECKPOINT.exists():
        raise SystemExit("Train the autoencoder with python train.py first.")
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if saved["zones"] != zones.tolist():
        raise ValueError("Checkpoint uses different zones. Train again.")
    net = CityDenoiser(saved["weights"]["scale"], saved["width"])
    net.load_state_dict(saved["weights"])
    return net.eval(), saved
