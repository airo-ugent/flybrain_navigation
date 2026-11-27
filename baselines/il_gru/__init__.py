"""IL-GRU: a GRU fitted by imitation (DAgger) on the teacher, a residual on u_goal (docs/06 section 2.1;
docs/05 sections 6.4 and 6.6; docs/04 E7). Smoke stage: the sizes and grid below are stand-ins.

Input per frame (baselines/common.observation): a sensor part, f_c and the measured twist. The sensor is
the docs/05 6.6 GRU arm's normalised column luminance (``lum``: 64 sectors at matched size, all 1,442 columns
at standard size), or its front-end variant, flyvis's max(V, 0) pooled in the same sectors per cell type
(``fv``), or the VPN currents I_k / g_fe (``vpn``, an extra control). Each input is standardised on the
training samples; at matched size a sensor wider than 64 is projected to 64 by a fixed seeded Gaussian
matrix [design]. Hold rule as the core: the command at step k reads the observation of frame k - 1 (zero,
the training mean, at k = 0). Output: the residual e = y - u_goal (v_x, omega), fitted in units of its
training SD.

Sizes (baselines/common.gru_size): trainable parameters nearest to RO-lin's 2(N_DN + 1) = 2,634 at
matched size (70 inputs: 11 units, 2,763) and to one million at standard size [stand-in]. Tuning: 16
evaluations (4 learning rates x 2 weight decays x 2 step counts), scored by the readout's inner scene-block
folds; the step counts are read off one run per (lr, wd).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baselines.common import N_GOAL, gru_size, projection
from flybrain.readout.ridge import INNER, block_folds

LRS, DECAYS, STOPS = (1e-4, 3e-4, 1e-3, 3e-3), (0.0, 0.1), (100, 300)  # [design]
GRID = tuple((lr, wd, s) for lr, wd in itertools.product(LRS, DECAYS) for s in STOPS)
SEED, CLIP, MICRO = 0, 1.0, 4  # MICRO: sequences per gradient chunk (memory only)


class Net(nn.Module):
    """One GRU layer and a linear head to the residual (v_x, omega)."""

    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        self.gru, self.head = nn.GRU(n_in, hidden, batch_first=True), nn.Linear(hidden, 2)

    def forward(self, z, h=None):
        o, h = self.gru(z, h)
        return self.head(o), h


def _net(model: dict) -> Net:
    """The model's GRU with its trained weights."""
    net = Net(model["n_in"], model["hidden"])
    net.load_state_dict({k: torch.as_tensor(v) for k, v in model["net"].items()})
    return net


def features(model: dict, x: np.ndarray) -> np.ndarray:
    """Standardised observations (T, n_in), the sensor part projected where the model has a projection."""
    z = ((x - model["mu"]) / model["sd"]).astype(np.float32)
    return z if model["P"].size == 0 else np.c_[z[:, :-N_GOAL] @ model["P"].T, z[:, -N_GOAL:]]


def held(z: np.ndarray, blocks: np.ndarray) -> list[np.ndarray]:
    """Per block (sorted ids) the inputs the command at each step reads: frame k - 1, zero at k = 0."""
    return [np.concatenate([np.zeros_like(z[:1]), z[blocks == b][:-1]]) for b in np.unique(blocks)]


def _padded(seqs: list[np.ndarray], device) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T_max, D) zero-padded tensor and its (B, T_max) mask."""
    n = max(len(s) for s in seqs)
    x = np.zeros((len(seqs), n, seqs[0].shape[1]), np.float32)
    m = np.zeros((len(seqs), n), np.float32)
    for i, s in enumerate(seqs):
        x[i, : len(s)], m[i, : len(s)] = s, 1.0
    return torch.as_tensor(x, device=device), torch.as_tensor(m, device=device)


def train(n_in: int, hidden: int, zs, ys, lr: float, wd: float, stops, device) -> list[dict]:
    """AdamW on the masked full-batch MSE from seed SEED, the gradient accumulated over chunks of MICRO
    sequences (memory); the state dict at each count in ``stops``."""
    torch.manual_seed(SEED)
    net = Net(n_in, hidden).to(device)
    chunks = [
        (_padded(zs[i : i + MICRO], device), _padded(ys[i : i + MICRO], device)[0])
        for i in range(0, len(zs), MICRO)
    ]
    total = sum(len(z) for z in zs)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    out = []
    for i in range(1, max(stops) + 1):
        opt.zero_grad()
        for (x, m), y in chunks:
            ((((net(x)[0] - y) ** 2).sum(-1) * m).sum() / total).backward()
        nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()
        if i in stops:
            out.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    return out


def _fit_rows(x, y, blocks, rows, arch: dict, cfgs, device) -> list[dict]:
    """Models of ``arch`` (P, n_in, hidden) trained on the samples in ``rows`` (whole blocks), one per config
    sharing (lr, wd); the standardiser and target scale come from these rows."""
    sd = x[rows].std(0)
    base = arch | {
        "mu": x[rows].mean(0).astype(np.float32),
        "sd": np.where(sd > 0, sd, 1.0).astype(np.float32),
        "e_sd": y[rows].std(0),
    }
    zs = held(features(base, x[rows]), blocks[rows])
    ys = [(y[rows][blocks[rows] == b] / base["e_sd"]).astype(np.float32) for b in np.unique(blocks[rows])]
    out = []
    for (lr, wd), group in itertools.groupby(cfgs, key=lambda c: c[:2]):
        stops = [c[2] for c in group]
        nets = train(arch["n_in"], arch["hidden"], zs, ys, lr, wd, stops, device)
        out += [base | {"net": s, "config": (lr, wd, n)} for s, n in zip(nets, stops, strict=True)]
    return out


def predict(model: dict, x: np.ndarray, blocks: np.ndarray, device="cpu") -> np.ndarray:
    """Residual (T, 2) of each block run from a zero state, in sample order and the target's units."""
    zs = held(features(model, x), blocks)
    padded, _ = _padded(zs, device)
    with torch.no_grad():
        res = _net(model).to(device)(padded)[0].cpu().numpy() * model["e_sd"]
    out = np.empty((len(x), 2))
    for b, r, z in zip(np.unique(blocks), res, zs, strict=True):
        out[blocks == b] = r[: len(z)]
    return out


def fit(x, y, blocks, matched: bool, tag: str, device="cpu", config=None) -> dict:
    """Tune over GRID by inner scene-block folds (unless ``config`` is given), then train on all samples.
    x: observation rows; ``tag``, the sensor kind, seeds the matched-size projection; the width and size
    set the hidden units."""
    size, n_sensor = ("matched" if matched else "standard"), x.shape[1] - N_GOAL
    n_in, hidden, _ = gru_size(n_sensor, size)
    P = projection(n_sensor, SEED, tag) if n_in - N_GOAL < n_sensor else np.zeros((0, 0), np.float32)
    arch, err = {"P": P, "n_in": n_in, "hidden": hidden}, None
    if config is None:
        folds, err = block_folds(blocks, INNER), np.zeros(len(GRID))
        for f in np.unique(folds):
            te = folds == f
            for i, m in enumerate(_fit_rows(x, y, blocks, ~te, arch, GRID, device)):
                err[i] += (((y[te] - predict(m, x[te], blocks[te], device)) / m["e_sd"]) ** 2).sum()
        config = GRID[int(np.argmin(err))]
    (model,) = _fit_rows(x, y, blocks, np.ones(len(x), bool), arch, [tuple(config)], device)
    return model | {"kind": tag, "size": size, "tune": None if err is None else (err / len(x)).tolist()}


def trainable(model: dict) -> int:
    return int(sum(np.asarray(v).size for v in model["net"].values()))


def save(model: dict, path: Path) -> Path:
    """npz of the weights (net.*), standardiser, projection, scale, sizes, sensor kind and size (no
    pickle)."""
    fields = ("mu", "sd", "P", "e_sd", "n_in", "hidden", "config", "kind", "size")
    np.savez(
        path,
        **{f"net.{k}": np.asarray(v) for k, v in model["net"].items()},
        **{k: np.asarray(model[k]) for k in fields},
    )
    return Path(path)


def load(path: Path) -> dict:
    """The model ``save`` wrote. A policy without its sensor ``kind`` or ``size`` is of the form before the
    sprint 12 quality pass (its input the sensor alone, no f_c or twist): refused, naming the missing field,
    since no current observation fits it; such a policy is refitted, not converted."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    missing = [k for k in ("kind", "size") if k not in d]
    if missing:
        raise ValueError(f"{path}: no {' or '.join(map(repr, missing))} field: a policy of the form "
                         f"before the sprint 12 quality pass (input the sensor alone, {int(d['n_in'])} wide, "
                         "without f_c and twist); refit it (baselines/il_gru/run.py)")  # fmt: skip
    return {
        "net": {k[4:]: v for k, v in d.items() if k.startswith("net.")},
        **{k: d[k] for k in ("mu", "sd", "P", "e_sd")},
        **{k: int(d[k]) for k in ("n_in", "hidden")},
        **{k: str(d[k]) for k in ("kind", "size")},
        "config": tuple(d["config"].tolist()),
    }


class Stepper:
    """The policy in the loop, one frame at a time: ``step(x_prev)`` returns the residual (2,) from the
    previous frame's observation row (d,), or (n, 2) from rows (n, d) of ``n`` environments in lockstep
    (None at the first step: the training mean), and carries the GRU state."""

    def __init__(self, model: dict, n: int | None = None):
        self.m, self.h, self.net, self.n = model, None, _net(model), n

    def step(self, x_prev: np.ndarray | None) -> np.ndarray:
        z = (np.zeros((self.n or 1, self.m["n_in"]), np.float32) if x_prev is None
             else features(self.m, np.atleast_2d(x_prev)))  # fmt: skip
        with torch.no_grad():
            o, self.h = self.net(torch.as_tensor(z)[:, None], self.h)
        r = o[:, 0].numpy().astype(np.float64) * self.m["e_sd"]
        return r if self.n else r[0]
