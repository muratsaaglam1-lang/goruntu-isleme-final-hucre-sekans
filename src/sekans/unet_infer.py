"""B yöntemi: UNet_Starter.ipynb ile eğitilen modelin yüklenmesi ve süre ölçümü.

Mimari ve ``predict`` fonksiyonu başlangıç defterindekiyle aynıdır. Bu modül yalnızca
kare başına süre ölçümü ve defterin yazdığı PNG maskelerle tutarlılık denetimi için kullanılır.
Eğitim yapılmaz.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from PIL import Image
from torch import nn

from . import config as C

P = 256
BS = 8


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(128, 256)
        sizes = [128, 64, 32, 16]
        self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
        self.decoder = nn.ModuleList([block(2 * b, b) for b in sizes])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)


def run_dir() -> "C.Path":
    return C.UNET_DIR / "final" / str(C.SEED)


class Predictor:
    def __init__(self, device: str | None = None):
        d = run_dir()
        self.cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.lo, self.hi = self.cfg["lo"], self.cfg["hi"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = UNet().to(self.device, memory_format=torch.channels_last)
        self.model.load_state_dict(torch.load(d / "best_model.pth", map_location=self.device,
                                              weights_only=True))
        self.model.eval()

    def tensor(self, x):
        return torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0)

    def norm(self, x):
        return ((self.tensor(x) - self.lo) / (self.hi - self.lo)).clamp(0, 1)

    @torch.inference_mode()
    def predict(self, x: np.ndarray) -> np.ndarray:
        H, W = x.shape
        pad = ((0, (-H) % P), (0, (-W) % P))

        def tiles(t):
            return t.unfold(1, P, P).unfold(2, P, P).reshape(-1, 1, P, P)

        patches = tiles(self.norm(np.pad(x, pad, mode="edge")))
        pred = []
        for j in range(0, len(patches), BS):
            z = self.model(patches[j:j + BS].to(self.device, memory_format=torch.channels_last))
            pred.append((z.sigmoid() >= 0.5).cpu().numpy())
        mask = (np.concatenate(pred).reshape(-1, (W + P - 1) // P, P, P).transpose(0, 2, 1, 3)
                .reshape(-1, ((W + P - 1) // P) * P))
        return mask[:H, :W]

    def timed(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m = self.predict(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return m, time.perf_counter() - t0


def read_png(seq: str, t: int) -> np.ndarray:
    p = run_dir() / "binary" / seq / f"t{t:03d}.png"
    return np.array(Image.open(p)) > 0
