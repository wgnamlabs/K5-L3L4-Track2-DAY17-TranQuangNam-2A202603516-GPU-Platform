"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        # Keep uint8 (N, C, H, W) in RAM; resize + normalize run batched on GPU.
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


_MEAN_T = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD_T = torch.tensor(STD).view(1, 3, 1, 1)


def _gpu_preprocess(x: torch.Tensor, half: bool = False, channels_last: bool = False) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.float().div_(255.0)
    if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean = _MEAN_T.to(device=x.device, dtype=x.dtype)
    std = _STD_T.to(device=x.device, dtype=x.dtype)
    x = x.sub_(mean).div_(std)
    if half:
        x = x.half()
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


class _TensorBatchLoader:
    """Slice contiguous tensor batches directly without per-sample Python __getitem__/collate."""

    def __init__(self, dataset: ParcelImages, batch_size: int, shuffle: bool):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.x = dataset.x.pin_memory() if torch.cuda.is_available() else dataset.x
        self.y = dataset.y.pin_memory() if torch.cuda.is_available() else dataset.y

    def __iter__(self):
        n = len(self.y)
        if self.shuffle:
            perm = torch.randperm(n)
            x, y = self.x[perm], self.y[perm]
        else:
            x, y = self.x, self.y
        for i in range(0, n, self.batch_size):
            yield x[i:i + self.batch_size], y[i:i + self.batch_size]


def train_loader():
    return _TensorBatchLoader(ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True)


def infer_loader():
    return _TensorBatchLoader(ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    if use_amp:
        model.to(memory_format=torch.channels_last)
    step_losses = []
    for x, y in loader:
        x = _gpu_preprocess(x.to(device, non_blocking=True), channels_last=use_amp)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step_losses.append(loss.detach())
    return [float(l.item()) for l in step_losses]


def prepare_for_inference(model, device):
    if device.type == "cuda":
        return model.to(device, memory_format=torch.channels_last).half().eval()
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    is_half = next(model.parameters()).dtype == torch.float16
    return model(_gpu_preprocess(x, half=is_half, channels_last=is_half))
