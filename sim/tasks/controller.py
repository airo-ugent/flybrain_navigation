"""The in-process closed-loop controller (docs/06 section 3.1 mode 2; docs/05 sections 2, 6.1, 6.4, 6.7).

Per 20 ms control step, in the simulator's own Python and on its GPU: the four fisheye images (uint8 RGB on
the device) -> linear luminance -> the frozen W as one torch sparse CSR matrix -> (2, 721) columns ->
luminance adaptation (tau_ad 1 s, as the front-end cache, on the host) -> one step of the pinned flyvis
member at its native 20 ms on its own device (``FlyvisFrontEnd.load(device)``: CPU or the GPU) -> I_k / g_fe
through the frozen VPN operator composed onto flyvis' node activity, on the same device. The core (the
compiled, graph-captured sync-free step of the open-loop pilot) runs one 20-step chunk with the previous
frame's currents (the pilot's hold rule: image k drives the core during frame k + 1), the DN-pool rates are
filtered with tau_r 50 ms, and the command is u_goal + W'x + b, saturated under HM-c. The arm's W and b
are RO-lin refitted on the sprint 8 pilot's stored states; the "goal" arm (GOAL) is u_goal alone: the
connectome's core runs (its rates are recorded) and the readout is W = 0, b = 0, so its velocity proposal is
zero. Every bundle carries it (``arms_of``) unless its config names its own. An arm of kind N6 ("n6", its
state name, its projection seed) has no core (``NoCore``, docs/04 1.6): the held currents, filtered with
tau_r and projected to N_DN dimensions, take the DN rates' place; its readout is RO-lin refitted on its
stored states (<pilot>/states_n6/<name>/, written by scripts/run_openloop_pilot.py), the same contract. An
arm of kind IL-GRU ("il_gru", its policy npz) has no core either (``Gru``, docs/04 "Learned baselines"): the
GRU reads the previous frame's docs/05 6.6 observation (luminance sectors, f_c, the measured twist) and its
residual reaches u_goal through an identity readout; the bundle holds a copy of the policy. An arm of kind
NAV2_STANDIN ("nav2_standin", None; PI decision 43, option B) is a declared stand-in for Nav2, not Nav2
(``Standin``): the frozen teacher's MPPI chain on the lidar scan, the floor plan, the floor-plan carrot and
the measured twist, people only as scan occupancy; its command passes an identity readout with no u_goal
added (``command`` with no law), then the saturation every arm's command passes.

u_goal is the twist-free linear law of docs/05 6.4 on f_c (declared there as the fallback when the chain
does not fit the budget), fitted on the pilot's y_free labels: the online MPPI chain is not in the loop.
The readout is refitted on y - u_goal with u_goal that law (docs/05 6.4: the labels follow the law that
replaces the chain), so W'x + b in the loop corrects the law it is added to.

``python -m sim.tasks.controller <config>`` (project env) writes the bundle the simulator reads:
data/derived/closed_loop_bundle/<hash>/ with the core weights per arm, the readouts, the law and
bundle.yaml (config, source hashes, git state). The simulator's venv lacks flyvis and pyarrow; ``overlay``
puts a --no-deps install of them (outside the venv) on sys.path. Smoke, not a result.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.metrics.navigation import path_length, readout_share
from flybrain.readout.ridge import refit

REPO = Path(__file__).resolve().parents[2]
OVERLAY = Path.home() / "data" / "flybrain" / "sim" / "isaaclab-3.0-flybrain-overlay" / "site"
BUNDLES = REPO / "data" / "derived" / "closed_loop_bundle"
LABELS = "y - u_goal, u_goal the linear law on f_c (teacher seed 0, g_hat zeroed)"
REC709 = (0.2126, 0.7152, 0.0722)  # as flybrain/openloop/cache.py [stand-in for Rh1]
TAU_AD, FRAME_S = 1.0, 0.020
# Stage wall times of a control step (summed by ``tally``). render: the camera reads and the rendering physics
# step; base: HM-c, smoothing, the command delay, the other physics steps, the GPU base and the people writes;
# other: the rest (rays, odometry, carrot, L0, recording, the controller outside its own stages).
STAGES = ("render", "sampler", "flyvis", "currents", "core", "readout", "base", "other")
A1_A2_GPU_S = 0.125  # docs/04 section 3.1: GPU-s per robot second of a closed-loop core run
KICK_STEPS = 1000  # Poisson kicks go to the engine 1 s at a time (its schedule holds every trial)
GOAL = "goal"  # the goal-controller-only arm (PI decision 6, 2026-10-12): the closed-loop floor
N6 = "n6"  # the kind of an arm with no core (docs/04 1.6): (N6, state name, projection seed)
IL_GRU = "il_gru"  # the kind of an IL-GRU arm (docs/04 Learned baselines): (IL_GRU, policy npz)
NAV2_STANDIN = "nav2_standin"  # the kind of the declared Nav2 stand-in (PI decision 43): (NAV2_STANDIN, None)
NO_CORE = (N6, IL_GRU, NAV2_STANDIN)  # the kinds of an arm with no core instance


def overlay() -> None:
    """Make flyvis, datamate and pyarrow importable in the simulator's Python (appended: its torch wins)."""
    if OVERLAY.is_dir() and str(OVERLAY) not in sys.path:
        sys.path.append(str(OVERLAY))


# -- pure stages (tested in sim/tests/test_closed_loop.py) ---------------------------------------------------


def luminance(rgb):
    """uint8 sRGB torch tensor (..., 3) -> linear luminance in [0, 1] (as flybrain/openloop/cache.py)."""
    import torch

    c = rgb.float() / 255.0
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ torch.tensor(REC709, device=rgb.device)


def csr(w, device, dtype=None):
    """A scipy CSR matrix as a torch sparse CSR tensor on ``device`` (float32 unless ``dtype``)."""
    import torch

    return torch.sparse_csr_tensor(
        torch.as_tensor(w.indptr, dtype=torch.int64), torch.as_tensor(w.indices, dtype=torch.int64),
        torch.as_tensor(w.data, dtype=dtype or torch.float32), size=w.shape, device=device,
    )  # fmt: skip


def sync(device) -> None:
    """Wait for a CUDA device (stage boundaries of the timing split); nothing on the CPU."""
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def cuda(x, dtype=None):
    """``x`` as a torch tensor on the simulator's GPU (float32 unless ``dtype``)."""
    import torch

    return torch.as_tensor(x, device="cuda:0", dtype=dtype or torch.float32)


def own_gpu_mib() -> int:
    """This process's GPU memory in MiB (nvidia-smi per-process samples; 0 when it holds none)."""
    q = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    rows = subprocess.run(q, capture_output=True, text=True).stdout.strip().splitlines()
    return max([int(m) for p, m in (r.split(",") for r in rows) if int(p) == os.getpid()], default=0)


def tally(sec: dict, times: dict, step_s: float, render_s: float, base_s: float) -> None:
    """Add one control step's wall seconds to ``sec`` by stage (STAGES): the controller's own ``times``,
    render, base, and other as what remains of the step's ``step_s``."""
    for k, v in times.items():
        sec[k] += v
    sec["render"] += render_s
    sec["base"] += base_s
    sec["other"] += step_s - render_s - base_s - sum(times.values())


class Sampler:
    """The frozen W of the four cameras as one torch sparse CSR matrix: (..., 4, h, w) -> columns
    (..., 2, 721), every environment of a batch in one product."""

    def __init__(self, s, device):
        import scipy.sparse as sp
        import torch

        self.W = csr(sp.hstack([s.W[k] for k in s.cam_ids]).tocsr(), device)
        self.covered = torch.as_tensor(s.covered.ravel(), device=device)
        self.grey, self.shape = float(s.params.grey), s.covered.shape

    def __call__(self, lum):
        import torch

        x = (self.W @ lum.reshape(-1, self.W.shape[1]).T).T
        return torch.where(self.covered, x, self.grey).reshape(*lum.shape[:-3], *self.shape)


class Adaptation:
    """cache.adapt one frame at a time: covered columns over their low-passed frame mean, times grey; frames
    (..., 2, 721), one low-pass per leading index (environment)."""

    def __init__(self, covered: np.ndarray, grey: float):
        self.covered, self.grey, self.a, self.lp = covered, grey, np.exp(-FRAME_S / TAU_AD), None

    def __call__(self, cols: np.ndarray) -> np.ndarray:
        if not self.covered.any():
            return cols
        m = cols[..., self.covered].mean(-1)
        self.lp = m if self.lp is None else self.a * self.lp + (1 - self.a) * m
        out = cols.copy()
        out[..., self.covered] *= np.expand_dims(self.grey / self.lp, -1)
        return out


def node_sources(op, slot: np.ndarray, col: np.ndarray, n_types: int):
    """The VPN operator's sources from flyvis node activity as a sparse map M (each node at its type and
    column per eye, and 1 / count into its type's pooled mean per eye), so that for nodes (2, n_nodes)
    op(activity) = op.A @ (M @ relu(nodes).ravel()). ``slot``, ``col``: each node's type slot and column.
    Kept apart from op.A: the product is dense in the pooled rows (72 M entries with the placeholder map)."""
    import scipy.sparse as sp

    n, n_cols = len(slot), op.n_columns
    if len(np.unique(slot * n_cols + col)) != n:
        raise ValueError("two nodes share a type and column")
    eye, s, c = np.repeat([0, 1], n), np.tile(slot, 2), np.tile(col, 2)
    rows = np.r_[(eye * n_types + s) * n_cols + c, 2 * n_types * n_cols + eye * n_types + s]
    vals = np.r_[np.ones(2 * n), 1.0 / np.bincount(slot, minlength=n_types)[s]]
    return sp.csr_matrix((vals, (rows, np.tile(np.arange(2 * n), 2))), shape=(op.A.shape[1], 2 * n))


def arms_of(arms: dict) -> dict:
    """A config's arms (arm -> (instance, readout name or None)) with the goal arm: u_goal alone on the
    connectome's instance (readout None), unless the config names its own "goal"."""
    if GOAL in arms or "connectome" not in arms:
        return dict(arms)
    return {**arms, GOAL: (arms["connectome"][0], None)}


def instances(arms: dict) -> set:
    """The core instances of a config's arms (an N6, IL-GRU or stand-in arm has none)."""
    return {a[0] for a in arms.values() if a[0] not in NO_CORE}


def readout_file(name: str, dagger: int = 0) -> str:
    """A bundle's readout file of state name ``name``: the bundle's fit (round 0) or DAgger round k's."""
    return f"readout_{name}.npz" if dagger == 0 else f"readout_{name}.dagger{dagger}.npz"


def zero_readout(n_dn: int) -> dict:
    """The goal arm's readout: W = 0, b = 0 on ``n_dn`` rates (its velocity proposal is zero)."""
    return {"mu": np.zeros(n_dn), "sd": np.ones(n_dn), "W": np.zeros((n_dn, 2)), "b": np.zeros(2)}


def identity_readout() -> dict:
    """An IL-GRU arm's readout: its residual (n, 2) passed to u_goal unchanged (W = I, b = 0); the stand-in's:
    its own command passed on unchanged."""
    return {"mu": np.zeros(2), "sd": np.ones(2), "W": np.eye(2), "b": np.zeros(2)}


def command(law, readout: dict, r: np.ndarray, f_c: np.ndarray) -> dict:
    """The command of DN rates ``r`` (n, n_dn) and goal features ``f_c`` (n, 3): u_goal (the linear law) plus
    the readout W'x + b on the standardised rates, saturated under HM-c. The goal arm's zero readout makes
    it u_goal alone; ``law`` None (the stand-in) makes u_goal zero, so the command is the readout's alone."""
    from flybrain.readout import hmc
    from flybrain.readout.goal import linear_law

    goal = np.zeros((len(r), 2)) if law is None else linear_law(law, np.atleast_2d(f_c))
    x = (r - readout["mu"]) / readout["sd"]
    ro = x @ readout["W"] + readout["b"]
    raw = goal + ro
    return {"u_goal": goal, "readout": ro, "raw": raw, "cmd": hmc.saturate(raw)}


def summary(arr: dict, sec: dict, kind: str) -> dict:
    """Per episode (streams of sim/tasks/closed_loop.py, stage seconds) of an arm of ``kind`` (its
    instance, or a NO_CORE kind): route progress, clearances, L0, contact, the readout's share and the stage
    times; wall seconds on a shared card, not GPU seconds. The mean DN rate only for a core arm: an N6
    arm's dn_hz is its filtered projected current, an IL-GRU arm's its residual, the stand-in's its
    command, none a rate."""
    n, t = len(arr["t"]), arr["t"]
    first = np.flatnonzero(arr["l0_protective"] | arr["contact"])
    wall_per_robot_s = sec["wall"] / (n * FRAME_S)
    return {
        "control_steps": n,
        "route_progress_m": float(arr["progress"][-1]),
        "path_length_m": path_length(arr["odom_pose"]),
        "arrived": bool(arr["arrived"].any()),
        "clearance_static_min_m": float(arr["clearance_static"].min()),
        "clearance_people_min_m": float(arr["clearance_people"].min()),
        "l0_protective_steps": int(arr["l0_protective"].sum()),
        "l0_warning_steps": int(arr["l0_warning"].sum()),
        "l0_failure_t": float(t[first[0]]) if len(first) else None,
        "contact": bool(arr["contact"].any()),
        "readout_share": readout_share(arr["u_goal"], arr["readout"]).tolist(),
        "readout_mean_abs": np.abs(arr["readout"]).mean(0).tolist(),
        "u_goal_mean_abs": np.abs(arr["u_goal"]).mean(0).tolist(),
        "stage_s_per_step": {k: sec[k] / n for k in STAGES},
        "loop_s_per_step": sec["wall"] / n,
        "wall_s_per_robot_s": wall_per_robot_s,
        "over_A1_plus_A2": wall_per_robot_s / A1_A2_GPU_S,
        "pose_err": sec["pose_err"],
    } | ({} if kind in NO_CORE else {"dn_mean_hz": float(arr["dn_hz"].mean())})


# -- the controller (simulator process) ---------------------------------------------------------------------


class FrontEnd:
    """Sampler (on ``device``), adaptation (host), flyvis and the VPN operator (on the member's device) of
    one lost-camera condition, for ``n`` environments (flyvis state of 2n eyes)."""

    def __init__(self, m, fe, lost, device, n: int = 1):
        import torch

        from baselines.common import sectors
        from flybrain.interfaces.input_map import FrontEndChain

        self.chain = FrontEndChain(m, fe, 1.0, lost)  # node layout, the VPN operator; the state is held here
        self.sampler = Sampler(self.chain.sampler, device)
        self.fe, self.n = fe, n
        d = m.directions()
        self.sec = sectors(d.azimuth_elevation_deg()[0], d.valid)  # the GRU sensor's sectors (Gru)
        src = node_sources(self.chain.op, self.chain._slot, self.chain._col, len(fe.cell_types))
        self.src = csr(src, fe.device, torch.float64)  # node activity -> the operator's sources
        self.op = csr(self.chain.op.A, fe.device, torch.float64)  # sources -> I / g_fe
        self.reset()

    def reset(self) -> None:
        """Grey steady state (the chain's: 1 s of grey 0.5, both eyes) on the member's device, computed for
        one environment and copied into a one-step state of 2n eyes (1 s at 2n eyes holds every step: 5.5 GB
        at n = 8); adaptation restarted."""
        import torch

        s, net, dt = self.chain.sampler, self.fe.network, self.fe.dt
        with torch.no_grad(), torch.device(self.fe.device):
            grey = net.steady_state(1.0, dt, 2, value=0.5).nodes.activity
            self.chain.state = net.steady_state(dt, dt, 2 * self.n, value=0.5)
            self.chain.state.nodes.activity.copy_(grey.repeat(self.n, 1))  # in place: sources refer to it
        self.adapt = Adaptation(s.covered, s.params.grey)

    def nodes(self, cols: np.ndarray):
        """One native step of the member on adapted columns (..., 2, 721); node activity (..., 2, n_nodes),
        a tensor on the member's device."""
        import torch

        x = torch.as_tensor(cols, dtype=torch.float32, device=self.fe.device)
        x = x.reshape(-1, x.shape[-1])[:, None, None, :]
        with torch.no_grad(), torch.device(self.fe.device):
            st = self.fe.network.simulate(x, self.fe.dt, initial_state=self.chain.state, as_states=True)
        self.chain.state = st[-1]
        return self.chain.state.nodes.activity.reshape(*cols.shape[:-1], -1)

    def flyvis(self, cols: np.ndarray) -> np.ndarray:
        """``nodes`` on the host (2, n_nodes) float32."""
        return self.nodes(cols).cpu().numpy()

    def currents(self, nodes):
        """I / g_fe (..., n_vpn) float64 on the member's device from node activity (..., 2, n_nodes), array
        or tensor: ``chain.op(chain._activity(nodes))`` as two sparse products."""
        import torch

        x = torch.as_tensor(nodes, dtype=torch.float64, device=self.op.device)
        y = self.op @ (self.src @ torch.relu(x).reshape(-1, self.src.shape[1]).T)
        return y.T.reshape(*x.shape[:-2], -1)

    def grey_current(self):
        """I / g_fe (n_vpn,) after one grey frame from the grey steady state (the pilot's grey_current)."""
        s = self.chain.sampler
        cur = self.currents(self.nodes(np.full((self.n, *s.covered.shape), s.params.grey)))[0]
        self.reset()
        return cur


def kicks(ev, start: int, n: int, batch: int):
    """The single-trial Poisson events ``ev`` in steps [start, start + n), relative to ``start``, the same
    in each of ``batch`` trials (as ``poisson_events`` gives them)."""
    from flybrain.core.engine import SpikeEvents

    keep = (ev.step >= start) & (ev.step < start + n)
    step, neuron = ev.step[keep] - start, ev.neuron[keep]
    return SpikeEvents(np.repeat(np.arange(batch), step.size), np.tile(neuron, batch), np.tile(step, batch))


class Core:
    """One core instance on the GPU step at ``batch`` environments, a fresh engine per episode (same seed in
    every arm). Every row starts from row 0's state and gets the same Poisson events (common random
    numbers), so environment e differs from a one-environment run only by its input and the arithmetic.
    ``cfg.seed`` draws the initial state; ``poisson_seed`` the kicks (None: ``cfg.seed``, as before it
    existed)."""

    def __init__(self, w, vpn_idx, dn_idx, g_fe: float, cfg, n_frames: int, grey, batch: int = 1,
                 poisson_seed: int | None = None):  # fmt: skip
        import torch
        import torch._inductor.config

        from flybrain.core.operating_point import driven_engine, poisson_events
        from flybrain.openloop import states

        torch._dynamo.reset()
        torch._inductor.config.compile_threads = 1
        warm, self.spf = round(cfg.warmup_ms / cfg.dt), round(states.FRAME_MS / cfg.dt)
        kw = states.gpu_step(batch, cfg.dt, cfg.capacity, cfg.step)
        n_steps, every = warm + n_frames * self.spf, np.ones(w.shape[0], bool)
        self.eng = driven_engine(w, cfg.gain_mv, "constant", 0.0, every, dt_ms=cfg.dt, n_steps=n_steps,
                                 seed=cfg.seed, batch=batch, **kw)  # fmt: skip
        self.eng.v.copy_(self.eng.v[:1].expand_as(self.eng.v))
        self.poisson_seed = cfg.seed if poisson_seed is None else poisson_seed
        self.ev = poisson_events(every, cfg.drive_hz, n_steps, dt_ms=cfg.dt, batch=1, seed=self.poisson_seed)
        self.until = 0  # the engine holds the kicks of steps before this one
        self.idx = torch.as_tensor(vpn_idx, device=self.eng.device)
        self.scale = g_fe * self.eng.dt_ms / self.eng.params.tau_ms
        self.pos = np.full(self.eng.n_neurons, -1)
        self.pos[dn_idx] = np.arange(len(dn_idx))
        self.r = np.zeros((batch, len(dn_idx)))
        self.s = cfg.s
        self.drive(grey, warm)

    def drive(self, cur, n_steps: int) -> None:
        """``n_steps`` engine steps under currents ``cur``, the next second of kicks loaded when due."""
        import torch

        k = self.eng.step_count
        if k + n_steps > self.until:
            self.eng.set_input(input_spikes=kicks(self.ev, k, KICK_STEPS + n_steps, self.eng.batch))
            self.until = k + KICK_STEPS + n_steps
        x = torch.as_tensor(cur, dtype=self.eng.dtype, device=self.eng.device) * self.scale
        self.eng.g_drive[:, self.idx] = x
        self.eng.step(n_steps)

    def step(self, cur) -> np.ndarray:
        """One 20 ms frame with currents ``cur`` ((batch, n_vpn) or (n_vpn,), array or tensor, any
        device); the filtered DN-pool rates (batch, n_dn) at its end."""
        from flybrain.openloop.states import filter_frame

        self.eng.reset_recording()
        self.drive(cur, self.spf)
        ev = self.eng.spike_events()
        p = self.pos[ev.neuron]
        keep = p >= 0
        self.r = filter_frame(self.r, ev.trial[keep], p[keep], ev.step[keep], self.eng.step_count, self.spf,
                              self.eng.dt_ms, self.s)  # fmt: skip
        return self.r


class NoCore:
    """N6 in the core's place (docs/04 1.6), for ``batch`` environments: per frame the held currents (cast to
    float32 as the pilot's held currents are) are filtered with tau_r at unit gain (features.n6_step, from
    zero) and projected by the fixed, seeded projection (ladder/n6.projection); ``step`` returns that state
    (batch, n_dn), which the readout reads as a core arm's DN rates (and the streams record as dn_hz)."""

    def __init__(self, n_vpn: int, n_dn: int, seed: int, batch: int = 1):
        from flybrain.ladder.n6 import projection

        self.proj, self.x = projection(n_vpn, n_dn, seed), np.zeros((batch, n_vpn))

    def step(self, cur) -> np.ndarray:
        """One 20 ms frame with currents ``cur`` ((batch, n_vpn) or (n_vpn,), array or tensor, any device)."""
        import torch

        from flybrain.readout.features import n6_step

        held = torch.as_tensor(cur).to("cpu", torch.float32).double().numpy()
        self.x = n6_step(self.x, held)
        return self.x @ self.proj


class Gru:
    """IL-GRU in the core's place (docs/04 Learned baselines; sim/tasks/dagger.py's policy before sprint 30a,
    batched): ``step`` reads the previous frame's observation rows (None before the first frame: the
    training mean) and returns the residual (batch, 2), which the arm's identity readout adds to u_goal;
    ``observe`` makes this frame's rows (baselines/common.observation: the docs/05 6.6 luminance sectors of
    the adapted columns, f_c and the measured twist). The -fv and VPN-current sensors need flyvis outputs
    the arm does not compute, so a policy of those kinds is refused."""

    def __init__(self, model: dict, sec: np.ndarray, batch: int = 1):
        from baselines.il_gru import Stepper

        if model["kind"] != "lum":
            raise ValueError(f"IL-GRU arm: sensor {model['kind']!r}, the arm reads 'lum' (docs/05 6.6)")
        self.size, self.sec = model["size"], sec
        self.step = Stepper(model, batch).step  # rows (batch, n_obs) or None -> residual (batch, 2)

    def observe(self, cols: np.ndarray, f_c: np.ndarray, twist: np.ndarray) -> np.ndarray:
        """Observation rows (batch, n_obs) of adapted columns (batch, 2, 721), f_c and twist (batch, 3)."""
        from baselines.common import observation, sensor

        return observation(sensor("lum", self.size, {"columns": cols}, self.sec), f_c, twist)


class Standin:
    """nav2_standin in the core's slot (PI decision 43, option B): a declared stand-in for Nav2, never Nav2.
    Per environment the frozen teacher's chain (flybrain/teacher/drive.Driver, unchanged; seeded with the
    room's episode seed, as t1_batch seeds the teacher; no DART noise) reads the floor plan, this step's
    lidar scan as occupancy, the measured twist and the floor-plan carrot, with an empty people array: a
    person reaches it only as scan hits, never as a person disc or social cost. ``scenes``: per environment
    floor_rects, floor_bounds, lidar_origin (closed_loop_batch.scene_streams) and seed; no people state, no
    clutter list. ``step`` returns the chain's command (batch, 2), (v_x, omega) before saturation."""

    def __init__(self, scenes: list[dict]):
        from concurrent.futures import ThreadPoolExecutor

        from flybrain.teacher.drive import Driver

        self.drivers = [Driver(s["floor_rects"], s["floor_bounds"], s["lidar_origin"], int(s["seed"]), False)
                        for s in scenes]  # fmt: skip
        self.k, self.pool = 0, ThreadPoolExecutor(8)

    def step(self, view: dict) -> np.ndarray:
        """One control step on ``view`` (batch first): pose (x, y, yaw) and carrot (x, y) in the map frame,
        twist (v_x, v_y, omega) measured at the observation, scan (S, R) in base_link, and azimuth (S, R)."""
        none = np.empty((0, 4))

        def one(e: int) -> np.ndarray:
            pose, twist, carrot, scan = (view[k][e] for k in ("pose", "twist", "carrot", "scan"))
            return self.drivers[e].step(self.k, pose, twist[[0, 2]], carrot, scan, view["azimuth"], none)[0]

        y = np.array(list(self.pool.map(one, range(len(self.drivers)))))
        self.k += 1
        return y


class Controller:
    """Front end, core (or N6's ``NoCore``, IL-GRU's ``Gru`` or the stand-in's ``Standin``, by the arm's
    kind), readout and goal law of one arm and condition for ``front.n`` environments in lockstep (one core
    instance, batch n); ``step`` once per control period. ``poisson_seed``: the core's kick seed (None: the
    config's seed); ``scenes``: the rooms' scene facts a stand-in arm reads (``Standin``)."""

    def __init__(self, b: Bundle, front: FrontEnd, arm: str, n_frames: int, poisson_seed: int | None = None,
                 scenes: list[dict] | None = None):  # fmt: skip
        front.reset()
        self.front, self.law, self.ro, self.cur = front, b.law, b.readouts[arm], b.grey
        a = b.arms[arm]
        if a[0] == N6:
            self.core = NoCore(len(b.vpn_idx), len(b.dn_idx), a[2], front.n)
        elif a[0] == IL_GRU:
            self.core, self.cur = Gru(b.policies[arm], front.sec, front.n), None
        elif a[0] == NAV2_STANDIN:
            if scenes is None or len(scenes) != front.n:
                raise ValueError(f"arm {arm}: the stand-in needs the scene facts of each of {front.n} rooms")
            self.core, self.cur, self.law = Standin(scenes), None, None  # no u_goal: the chain steers itself
        else:
            self.core = Core(b.weights[a[0]], b.vpn_idx, b.dn_idx, b.g_fe, b.cfg, n_frames, b.grey, front.n,
                             poisson_seed)  # fmt: skip

    def step(self, rgb, f_c: np.ndarray, twist: np.ndarray, lidar: dict | None = None) -> dict:
        """rgb: four (h, w, 3) uint8 device tensors (C01..C04), or one (n, 4, h, w, 3) tensor; f_c: goal
        features (3,) or (n, 3); twist: the measured twist (3,) or (n, 3), which the IL-GRU arm and the
        stand-in read; lidar: what the stand-in alone reads this step (``Standin.step``'s pose, carrot, scan
        and azimuth, batched; no hold: it acts on this step's scan, as the teacher does).
        Returns the command (v_x, omega) after saturation and every intermediate (a leading environment axis
        with the batched form; an IL-GRU arm adds ``obs``, this frame's observation rows), with the stage
        wall times."""
        import torch

        one = isinstance(rgb, list | tuple)
        rgb = torch.stack(rgb)[None] if one else rgb
        t = [time.perf_counter()]
        stand_in = isinstance(self.core, Standin)
        r = self.core.step(lidar | {"twist": twist} if stand_in else self.cur)  # else the hold rule's input
        t.append(time.perf_counter())
        u = command(self.law, self.ro, r, f_c)
        t.append(time.perf_counter())
        cols = self.front.sampler(luminance(rgb))
        cols = self.front.adapt(cols.cpu().numpy().astype(np.float64))
        t.append(time.perf_counter())
        out = u | {"dn_hz": r.astype(np.float32), "columns": cols.astype(np.float16)}
        if isinstance(self.core, Gru):  # luminance only: flyvis does not run (its stage time is zero)
            t.append(t[-1])
            self.cur = out["obs"] = self.core.observe(cols, np.atleast_2d(f_c), np.atleast_2d(twist))
        elif stand_in:  # the columns are recorded; flyvis does not run
            t.append(t[-1])
        else:
            dev = self.front.fe.device
            nodes = self.front.nodes(cols)
            sync(dev)
            t.append(time.perf_counter())
            self.cur = self.front.currents(nodes)  # stays on the member's device; the core reads it there
            sync(dev)
        t.append(time.perf_counter())
        d = np.diff(t)
        times = {"core": d[0], "readout": d[1], "sampler": d[2], "flyvis": d[3], "currents": d[4]}
        return {k: v[0] if one else v for k, v in out.items()} | {"times": times}


class Bundle:
    """The prepared bundle, read in the simulator: weights, indices, readouts, IL-GRU policies, law, g_fe,
    grey current; its arms are the config's with the goal arm (``arms_of``). ``dagger`` k > 0 reads the
    fitted readouts of DAgger round k (sim/tasks/dagger.py: readout_<name>.dagger<k>.npz beside the
    bundle's, their SHA-256 in dagger<k>.yaml)."""

    def __init__(self, path: Path, cfg, front: FrontEnd, dagger: int = 0):
        import scipy.sparse as sp

        from baselines import il_gru
        from flybrain.readout.goal import law_of

        self.path, self.cfg, self.arms = Path(path), cfg, arms_of(cfg.arms)
        doc = yaml.safe_load((self.path / "bundle.yaml").read_text())
        files = dict(doc["files"])
        if dagger:
            files |= yaml.safe_load((self.path / f"dagger{dagger}.yaml").read_text())["files"]
        for f, h in files.items():
            if sha256_file(self.path / f) != h:
                raise ValueError(f"{self.path / f}: SHA-256 differs from bundle.yaml or its DAgger round's")
        self.doc, self.g_fe = doc, doc["g_fe"]
        z = np.load(self.path / "indices.npz")
        self.vpn_idx, self.dn_idx = z["vpn_idx"], z["dn_idx"]
        self.weights = {}
        for inst in instances(self.arms):
            w = np.load(self.path / f"weights_{Path(inst).name}.npz")
            self.weights[inst] = sp.csr_matrix(
                (w["data"], w["indices"], w["indptr"]), shape=tuple(w["shape"])
            )
        zero = zero_readout(len(self.dn_idx))  # the goal arm's
        self.readouts = {arm: identity_readout() if a[0] in (IL_GRU, NAV2_STANDIN) else zero if a[1] is None
                         else dict(np.load(self.path / readout_file(a[1], dagger)))
                         for arm, a in self.arms.items()}  # fmt: skip
        self.policies = {arm: il_gru.load(self.path / f"policy_{arm}.npz")
                         for arm, a in self.arms.items() if a[0] == IL_GRU}  # fmt: skip
        self.law = law_of(self.path)[0]  # the one bundle-law loader
        self.grey = front.grey_current()
        if not np.array_equal(front.chain.op.vpn_ids, z["vpn_ids"]):
            raise ValueError("VPN operator order differs from the bundle's")


# -- the bundle (project env) --------------------------------------------------------------------------------


def load_config(path: Path):
    """The validated config; the schema is built here, so importing this module (before the simulator
    starts) does not import pydantic."""
    from typing import Literal

    from flybrain.config import RunConfig

    class ClosedLoopConfig(RunConfig):
        """experiments/E3_closedloop/closed_loop.yaml."""

        input_map: str
        input_map_anatomy: str
        input_map_calibration: str
        pilot: str
        weights_variant: str
        arms: dict[str, tuple[str, str | None] | tuple[Literal["n6"], str, int]]  # core, IL-GRU or N6 arm
        gain_mv: float
        drive_hz: float
        warmup_ms: float
        s: float
        capacity: int
        law_lambda: float
        cmd_delay_s: float
        conditions: dict[str, str | None]

    return ClosedLoopConfig.from_yaml(path)


def state_files(pilot: Path, arms: dict, eps: list[Path]) -> dict[str, list[Path]]:
    """Per readout's state name (sorted) the pilot's stored states of the episodes ``eps``, in order:
    <pilot>/states/<name>/ for a core arm, <pilot>/states_n6/<name>/ for an N6 arm."""
    where = {a[1]: "states_n6" if a[0] == N6 else "states" for a in arms.values() if a[1] and a[0] != IL_GRU}
    return {n: [Path(pilot) / where[n] / n / f"{d.name}.npz" for d in eps] for n in sorted(where)}


def stored_states(files: dict, seeds: dict) -> dict[str, np.ndarray]:
    """Per state name the first (nominal) row of its stored states (``features`` (rows, T, n_dn)), the
    episodes' files concatenated in order, as float64; an N6 state name (in ``seeds``) must carry its
    projection seed in every file."""
    out = {}
    for n, fs in files.items():
        rows = []
        for f in fs:
            with np.load(f) as z:
                if n in seeds and int(z["seed"]) != seeds[n]:
                    raise ValueError(f"{f}: projection seed {int(z['seed'])}, the arm's is {seeds[n]}")
                rows.append(z["features"][0])
        out[n] = np.concatenate(rows).astype(np.float64)
    return out


def n6_seeds(arms: dict) -> dict[str, int]:
    """The projection seed of each N6 arm's state name."""
    return {a[1]: a[2] for a in arms.values() if a[0] == N6}


def fit_readouts(files: dict, e: np.ndarray, blocks: np.ndarray, seeds: dict) -> dict:
    """RO-lin (ridge.refit) per state name on its stored states (``stored_states``) against labels ``e``."""
    return {n: refit(x, e, blocks) for n, x in stored_states(files, seeds).items()}


def prepare(path: Path) -> Path:
    """Write the bundle of the config at ``path`` (reused when it exists); returns its directory."""
    import pandas as pd

    from flybrain.config import canonical_json
    from flybrain.connectome.malecns import load_malecns
    from flybrain.core.operating_point import core_neurons, instance_weights
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd
    from flybrain.interfaces import input_map as im
    from flybrain.openloop.blocks import episode_blocks
    from flybrain.provenance.run_card import build_run_card, log
    from flybrain.readout.goal import fit_linear_law, linear_law
    from flybrain.teacher import run_labels

    cfg = load_config(path)
    m = im.load(REPO / cfg.input_map, expect_anatomy=cfg.input_map_anatomy,
                expect_calibration=cfg.input_map_calibration)  # fmt: skip
    eps, labs, res = run_labels.pilot(REPO / cfg.pilot)
    policies = {arm: REPO / a[1] for arm, a in cfg.arms.items() if a[0] == IL_GRU}
    files = state_files(REPO / cfg.pilot, cfg.arms, eps)
    sources = {"input_map": m.hashes(), "pilot_results": sha256_file(REPO / cfg.pilot / "results.yaml"),
               "states": {n: [sha256_file(f) for f in fs] for n, fs in files.items()},
               "instances": {p: yaml.safe_load((REPO / p / "manifest.yaml").read_text())
                             ["edges_content_sha256"] for p in instances(cfg.arms)},
               "labels": LABELS}  # fmt: skip
    if policies:  # an IL-GRU arm's policy (absent otherwise, so no other bundle's key moves)
        sources["policies"] = {a: sha256_file(p) for a, p in policies.items()}
    h = hashlib.sha256(canonical_json({"config": cfg.model_dump(mode="json"), "sources": sources}).encode())
    out = BUNDLES / h.hexdigest()[:16]
    if (out / "bundle.yaml").exists():
        return out
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    card = build_run_card(cfg)

    graph = load_malecns(variant=cfg.weights_variant)
    core = core_neurons(graph)
    del graph
    ids = pd.Index(core["neuron_id"])
    vpn_ids = im.VpnCurrentOperator.from_map(m, FlyvisFrontEnd.load().cell_types).vpn_ids
    vpn_idx, dn_idx = ids.get_indexer(vpn_ids), ids.get_indexer(m.table("dn_pool")["neuron_id"])
    if (vpn_idx < 0).any() or (dn_idx < 0).any():
        raise SystemExit("VPNs or DN-pool neurons outside the core")
    np.savez(tmp / "indices.npz", vpn_idx=vpn_idx, dn_idx=dn_idx, vpn_ids=vpn_ids)
    for p in sorted(instances(cfg.arms)):
        w, _ = instance_weights(REPO / p, core)
        np.savez(tmp / f"weights_{Path(p).name}.npz", data=w.data, indices=w.indices, indptr=w.indptr,
                 shape=np.array(w.shape))  # fmt: skip
        log(f"weights {p}: {w.nnz} edges")
    for arm, p in policies.items():
        shutil.copyfile(p, tmp / f"policy_{arm}.npz")  # the bundle's own copy (its SHA-256 in "files")

    f_c, y_free, y = (np.concatenate([lb[k] for lb in labs]) for k in ("f_c", "y_free", "y"))
    a, c = fit_linear_law(f_c, y_free, cfg.law_lambda)
    np.savez(tmp / "law.npz", A=a, c=c)
    log(f"linear law A {a.tolist()}, c {c.tolist()}")
    blocks = episode_blocks([len(lb["t"]) for lb in labs])
    e = y - linear_law((a, c), f_c)  # y - u_goal with u_goal the law in the loop
    fits = fit_readouts(files, e, blocks, n6_seeds(cfg.arms))
    for n, f in fits.items():
        np.savez(tmp / readout_file(n), **f)
        log(f"readout {n}: lambda {f['lam']:g}, |W| {np.abs(f['W']).sum(0)}")
    doc = {
        "built_by": "sim/tasks/controller.py", "config": cfg.model_dump(mode="json"), "sources": sources,
        "git": {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty},
        "g_fe": float(res["g_fe"]["g_fe"]), "lambdas": {n: float(f["lam"]) for n, f in fits.items()},
        "law": {"A": a.tolist(), "c": c.tolist(), "inputs": "(sin phi_c, cos phi_c, min(d_c, 2.5 m))"},
        "labels": LABELS, "pilot_episodes": [d.name for d in eps], "n_samples": len(e),
        "files": {f.name: sha256_file(f) for f in sorted(tmp.glob("*.npz"))},
        "status": "smoke, not a result; stand-ins for the PI's open decisions throughout",
    }  # fmt: skip
    (tmp / "bundle.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    card.write(tmp / "run_card.yaml")
    tmp.rename(out)
    return out


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1])))
