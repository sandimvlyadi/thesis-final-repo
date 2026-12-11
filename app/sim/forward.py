"""Steps 4-9: the model's forward pass on one joint, layer by layer, with every intermediate kept.

The pass is written out module by module (timm ResNet: stem, four stages of BasicBlocks, global pooling, linear
head) with the model's own modules, so each number shown in the app is the number the model computes. CPU fp32;
the official logits of a run come from its stored ``*_logits.npz`` (computed on the training GPU) and may differ in
the last digits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class BlockTrace:
    stage: int  # 1..4
    index: int  # block number within the stage, 0-based
    stride: int
    inp: np.ndarray  # [C_in, H_in, W_in]
    conv1: np.ndarray  # [C, H, W]
    bn1: np.ndarray
    relu1: np.ndarray
    conv2: np.ndarray
    bn2: np.ndarray  # F(x)
    shortcut: np.ndarray  # x, or downsample(x)
    total: np.ndarray  # F(x) + shortcut
    out: np.ndarray  # ReLU(total)


@dataclass
class Trace:
    x: np.ndarray  # [1, 224, 224] model input
    conv1: np.ndarray  # [64, 112, 112]
    bn1: np.ndarray
    relu1: np.ndarray
    pool: np.ndarray  # [64, 56, 56]
    blocks: list[BlockTrace] = field(default_factory=list)
    gap: np.ndarray | None = None  # [512]
    logits: np.ndarray | None = None  # [num_classes]

    def stage_blocks(self, stage: int) -> list[BlockTrace]:
        return [b for b in self.blocks if b.stage == stage]


def checkpoint_path(weights_run: Path, seed: int) -> Path:
    """``s<seed>/model_best.pt``, or the checkpoint recorded in ``s<seed>/infer.json`` (relative to the working
    folder, as the pipeline resolves it)."""
    sdir = weights_run / f's{seed}'
    ckpt = sdir / 'model_best.pt'
    if ckpt.is_file():
        return ckpt
    info = sdir / 'infer.json'
    if not info.is_file():
        raise FileNotFoundError(f'neither {ckpt} nor {info} exists')
    path = Path(json.loads(info.read_text())['checkpoint'])
    return path if path.is_absolute() else Path.cwd() / path


def load_model(checkpoint: Path, backbone, num_classes: int):
    from thesis_final.infer.core import load_checkpoint

    model, _ = load_checkpoint(checkpoint, backbone, num_classes)
    return model.eval()


def run_trace(model, x: np.ndarray) -> Trace:
    """``x``: ``[1, H, W]`` or ``[C, H, W]`` float32 input (one image, no batch axis)."""
    import torch

    def np_(t):
        return t[0].detach().cpu().numpy().copy()

    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
        c1 = model.conv1(t)
        b1 = model.bn1(c1)
        r1 = model.act1(b1.clone())  # timm activations are in-place
        p = model.maxpool(r1)
        tr = Trace(x=x, conv1=np_(c1), bn1=np_(b1), relu1=np_(r1), pool=np_(p))
        h = p
        for s in range(1, 5):
            for i, blk in enumerate(getattr(model, f'layer{s}')):
                inp = h
                a = blk.conv1(inp)
                b = blk.bn1(a)
                b = blk.drop_block(b)
                r = blk.act1(b.clone())
                r = blk.aa(r)
                c = blk.conv2(r)
                d = blk.bn2(c)
                if blk.se is not None:
                    d = blk.se(d)
                if blk.drop_path is not None:
                    d = blk.drop_path(d)
                short = blk.downsample(inp) if blk.downsample is not None else inp
                tot = d + short
                out = blk.act2(tot.clone())
                tr.blocks.append(
                    BlockTrace(
                        stage=s,
                        index=i,
                        stride=int(blk.conv1.stride[0]),
                        inp=np_(inp),
                        conv1=np_(a),
                        bn1=np_(b),
                        relu1=np_(r),
                        conv2=np_(c),
                        bn2=np_(d),
                        shortcut=np_(short),
                        total=np_(tot),
                        out=np_(out),
                    )
                )
                h = out
        g = model.global_pool(h)
        tr.gap = g[0].detach().cpu().numpy().copy()
        tr.logits = model.fc(g)[0].detach().cpu().numpy().copy()
    return tr


# ------------------------------------------------------------------ geometry: positions and receptive fields


@dataclass(frozen=True)
class Geometry:
    """Where a feature-map cell sits on the 224x224 input: centre ``jump * index``, field ``rf`` pixels wide."""

    size: int  # feature map side
    jump: int  # input pixels between neighbouring cells
    rf: int  # receptive field side in input pixels

    def index(self, p: int) -> int:
        """Cell whose centre is nearest to input pixel ``p``."""
        return min(max((p + self.jump // 2) // self.jump, 0), self.size - 1)

    def centre(self, i: int) -> int:
        return self.jump * i

    def box(self, i: int, j: int, input_size: int) -> tuple[int, int, int, int]:
        """(x, y, w, h) of the receptive field of cell (row i, column j), clipped to the input."""
        half = (self.rf - 1) // 2
        y0, x0 = max(self.centre(i) - half, 0), max(self.centre(j) - half, 0)
        y1 = min(self.centre(i) + half, input_size - 1)
        x1 = min(self.centre(j) + half, input_size - 1)
        return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def geometries(model, input_size: int) -> dict[str, Geometry]:
    """Receptive field and jump after conv1, maxpool and every block (keys ``conv1``, ``pool``, ``s<stage>b<i>``)."""
    rf, jump, size = 1, 1, input_size
    out = {}

    def apply(k: int, s: int, p: int) -> None:
        nonlocal rf, jump, size
        rf += (k - 1) * jump
        jump *= s
        size = (size + 2 * p - k) // s + 1

    c = model.conv1
    apply(c.kernel_size[0], c.stride[0], c.padding[0])
    out['conv1'] = Geometry(size, jump, rf)
    mp = model.maxpool
    apply(int(np.atleast_1d(mp.kernel_size)[0]), int(np.atleast_1d(mp.stride)[0]), int(np.atleast_1d(mp.padding)[0]))
    out['pool'] = Geometry(size, jump, rf)
    for s in range(1, 5):
        for i, blk in enumerate(getattr(model, f'layer{s}')):
            for conv in (blk.conv1, blk.conv2):
                apply(conv.kernel_size[0], conv.stride[0], conv.padding[0])
            out[f's{s}b{i}'] = Geometry(size, jump, rf)
    return out


# ------------------------------------------------------------------ arithmetic at one position


def conv_window(inp: np.ndarray, weight: np.ndarray, i: int, j: int, stride: int, pad: int) -> np.ndarray:
    """The ``[C_in, k, k]`` input window that output cell (i, j) multiplies with ``weight[c_out]`` (zeros = padding)."""
    k = weight.shape[-1]
    c, h, w = inp.shape
    win = np.zeros((c, k, k), dtype=np.float32)
    y0, x0 = i * stride - pad, j * stride - pad
    ys, xs = slice(max(y0, 0), min(y0 + k, h)), slice(max(x0, 0), min(x0 + k, w))
    win[:, ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0] = inp[:, ys, xs]
    return win


def window_mask(size: int, i: int, j: int, k: int, stride: int, pad: int) -> np.ndarray:
    """``[k, k]`` True where the window lies inside the map (False = padding)."""
    y0, x0 = i * stride - pad, j * stride - pad
    ys, xs = np.arange(y0, y0 + k), np.arange(x0, x0 + k)
    return ((ys >= 0) & (ys < size))[:, None] & ((xs >= 0) & (xs < size))[None, :]


def bn_affine(bn) -> tuple[np.ndarray, np.ndarray]:
    """BatchNorm in eval mode as ``a * z + b`` per channel: a = gamma / sqrt(var + eps), b = beta - a * mean."""
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    a = gamma / np.sqrt(var + bn.eps)
    return a, beta - a * mean
