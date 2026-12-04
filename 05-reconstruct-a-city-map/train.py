"""Train with fresh masks, select on October, then compare on the same held-out cells."""
import argparse
import csv
import copy
import os
from tempfile import NamedTemporaryFile

import torch

from city import CHECKPOINT, City
from model import CityDenoiser


def fixed_mask(shape, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, device=device, generator=generator) < 0.15


def reconstruction_loss(scaled_errors, hidden):
    # Assignment: average the errors at hidden positions only.
    return scaled_errors.mean()


def check_loss():
    # The middle zone was visible. Its large error should not affect the loss.
    errors = torch.tensor([[2.0, 100.0, 4.0]], requires_grad=True)
    hidden = torch.tensor([[True, False, True]])
    loss = reconstruction_loss(errors, hidden)
    if loss.ndim != 0 or not torch.isclose(loss, torch.tensor(3.0)):
        raise SystemExit(f"Loss check: got {loss.tolist()}, expected 3.0. "
                         "Edit reconstruction_loss() in train.py and try again.")
    if not loss.requires_grad:
        raise SystemExit("Keep the result as a differentiable PyTorch tensor.")
    loss.backward()
    if not torch.allclose(errors.grad, torch.tensor([[0.5, 0.0, 0.5]])):
        raise SystemExit("Check the mask: only hidden cells should contribute to the update.")
    print("Loss check passed: (2 + 4) / 2 = 3.0.")


def train(epochs, width):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    city = City()
    counts, baseline, clock = [torch.as_tensor(a, device=device) for a in (city.counts, city.baseline, city.clock)]
    fit, val, test = [torch.as_tensor(a, device=device) for a in (city.train, city.validation, city.test)]
    print(f"Training on {device}. Hours: {len(fit)} train / {len(val)} validation / {len(test)} test.", flush=True)
    scale = counts[fit].mean(dim=0) + 4
    net = CityDenoiser(scale, width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    validation_mask = fixed_mask(counts[val].shape, device, 31)
    history = []
    best = float("inf")

    def reconstruct(rows, hidden):
        return net(counts[rows].masked_fill(hidden, 0), hidden, baseline[rows], clock[rows])

    for epoch in range(1, epochs+1):
        net.train()
        for rows in fit[torch.randperm(len(fit), device=device)].split(128):
            hidden = torch.rand(counts[rows].shape, device=device) < 0.15
            errors = (reconstruct(rows, hidden) - counts[rows]).abs()
            loss = reconstruction_loss(errors / scale.sqrt(), hidden)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            mae = (reconstruct(val, validation_mask) - counts[val]).abs()[validation_mask].mean().item()
        history.append((epoch, mae))
        if mae < best:
            best, best_epoch, weights = mae, epoch, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:2d} · validation MAE {mae:.2f}", flush=True)

    net.load_state_dict(weights)
    test_mask = fixed_mask(counts[test].shape, device, 32)
    with torch.no_grad():
        guess = reconstruct(test, test_mask)
        errors = [(series-counts[test]).abs()[test_mask].mean().item() for series in (baseline[test], guess)]
    metrics = dict(epoch=best_epoch, validation_mae=best, baseline_mae=errors[0], model_mae=errors[1],
                   cells=int(test_mask.sum()), device=device)
    print(f"Selected epoch {best_epoch}. Nov–Dec · {metrics['cells']:,} hidden zone-hours")
    print(f"Baseline {errors[0]:.2f} | Autoencoder {errors[1]:.2f} pickups per hidden zone-hour")
    payload = dict(weights={k:v.cpu() for k,v in weights.items()}, width=width, zones=city.zones.tolist(), metrics=metrics)
    with NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False) as out:
        torch.save(payload, out)
    os.replace(out.name, CHECKPOINT)
    with (CHECKPOINT.parent / f"validation-width-{width}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch", "validation_mae"])
        writer.writerows(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60, choices=range(1, 201), metavar="1..200")
    parser.add_argument("--width", type=int, choices=[16,32], default=16)
    parser.add_argument("--check-loss", action="store_true", help="Check the exercise on three zones and exit")
    args = parser.parse_args()
    check_loss()
    if args.check_loss:
        raise SystemExit(0)
    train(args.epochs, args.width)
