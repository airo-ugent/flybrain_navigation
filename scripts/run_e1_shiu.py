"""E1 item 1: the Shiu et al. 2024 replication on FlyWire v783 with the Brian2 reference (docs/04 E1).

Loads FlyWire v783 once per sign rule the conditions need (``sign_source: loader`` uses
``load_flywire(signs="docs05")``, ``shiu_table`` uses ``load_flywire(signs="shiu")``), runs every
registered condition of an ``E1ShiuConfig`` YAML as independent 1 s trials from rest, one process per
trial (Shiu's ``run_exp``), and writes per-neuron trial counts, results.yaml and the run card. Trial k of
every condition uses seed ``config.seed * 1000 + k`` (common random numbers). The run card, readout rates
and results go to MLflow (experiment "E1"; a dry run logs to "E1-dryrun").

Figures (flybrain.viz) go to data/figures/E1_engine_gate/<run>/ and MLflow, redrawn every
``--figure-every`` trials of a condition: ``outcome_<readout>`` (trial rates against the Shiu repository's
example output, v630, 30 trials, not a value printed in the paper), ``rate_histogram_<condition>`` and
``rates_by_superclass_<condition>`` (docs/04 E1 item 4 lines for reference only, no verdict: that check
runs under the D1 stimuli). ``activity_<condition>.mp4`` in data/animations/E1_engine_gate/<run>/ shows
trial 0's first ``--movie-ms`` at 1/``--slowdown`` speed. ``--redraw DIR`` redraws the figures of a
finished run from its saved counts (not the movies: spike events are not saved).

    scripts/polite_run.sh -c 16 -m 96G -t e1-shiu -- uv run --frozen python -I scripts/run_e1_shiu.py \\
        --config experiments/E1_engine_gate/shiu_v783_brian2.yaml

``--dry-run`` takes the first condition, one trial of 50 ms and one worker.

``--predictions FILE`` (experiments/E1_engine_gate/shiu_predictions.yaml) runs the conditions of Shiu's
experimentally tested predictions instead (``--first N``: only the first N), with Shiu's signs, silencing as
Shiu (outgoing synapses zeroed), and scores each prediction by the rule in the file: the docs/04 E1
"fraction reproduced on v783 >= 0.85". Output: results.yaml, ``predictions_reproduced`` figure, MLflow.
"""

from __future__ import annotations

import argparse
import datetime as dt
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing.connection import wait as wait_sentinels
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from flybrain.config import E1Condition, E1ShiuConfig, PredictionCondition, ShiuPredictions
from flybrain.connectome.graph import ConnectomeGraph
from flybrain.connectome.sources import RAW_ROOT
from flybrain.core.shiu_predictions import reproduced_by_expect, score_predictions
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, default_tracking_uri, mlflow_run


class _NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def dump_yaml(data: dict[str, Any], path: Path) -> None:
    path.write_text(yaml.dump(data, Dumper=_NoAliasDumper, sort_keys=False), encoding="utf-8")


DERIVED = REPO_ROOT / "data" / "derived" / "E1_engine_gate"
DRY_RUN_MS = 50.0
SIGN_RULES = {"loader": "docs05", "shiu_table": "shiu"}  # condition sign_source -> load_flywire(signs=)


# graph and drive -------------------------------------------------------------------------------------
def shiu_root(cfg: E1ShiuConfig) -> Path:
    return RAW_ROOT / "shiu_model" / cfg.shiu_commit


def check_same_structure(a: ConnectomeGraph, b: ConnectomeGraph) -> None:
    """Graphs loaded under two sign rules must share neurons (in order) and edges; only signs differ."""
    if not np.array_equal(a.neurons["neuron_id"].to_numpy(), b.neurons["neuron_id"].to_numpy()):
        raise ValueError("graphs differ in neurons or neuron order")
    for col in ("pre", "post", "count"):
        if not np.array_equal(a.edges[col].to_numpy(), b.edges[col].to_numpy()):
            raise ValueError(f"graphs differ in edge column {col!r}")


def condition_graphs(
    conditions: list[E1Condition], load: Any
) -> tuple[ConnectomeGraph, dict[str, ConnectomeGraph]]:
    """(docs05 graph, graph per sign rule the conditions need), each from ``load(signs=rule)``.

    The docs05 graph is always loaded: neuron sets, labels and sign differences refer to it.
    """
    rules = ["docs05", *sorted({SIGN_RULES[c.sign_source] for c in conditions} - {"docs05"})]
    graphs = {rule: load(signs=rule) for rule in rules}
    for g in list(graphs.values())[1:]:
        check_same_structure(graphs["docs05"], g)
    return graphs["docs05"], graphs


def weight_matrix(graph: ConnectomeGraph, sign: np.ndarray) -> sp.csr_matrix:
    """Pre x post CSR of signed synapse counts (count x sign[pre]), the engines' input."""
    pre, post = graph.edges["pre"].to_numpy(), graph.edges["post"].to_numpy()
    data = (sign[pre] * graph.edges["count"].to_numpy()).astype(np.float64)
    w = sp.csr_matrix((data, (pre, post)), shape=(graph.n_neurons, graph.n_neurons))
    w.sort_indices()
    return w


def silenced(w: sp.csr_matrix, index: np.ndarray | None) -> sp.csr_matrix:
    """``w`` with the outgoing synapses of ``index`` set to zero (Shiu ``silence``); ``w`` itself if none."""
    if index is None or len(index) == 0:
        return w
    w = w.copy()
    mask = np.zeros(w.shape[0], dtype=bool)
    mask[index] = True
    w.data[np.repeat(mask, np.diff(w.indptr))] = 0.0
    w.eliminate_zeros()
    return w


@dataclass(frozen=True)
class ResolvedSet:
    name: str
    ids: list[int]
    index: np.ndarray
    missing: list[int]


def resolve_sets(graph: ConnectomeGraph, sets: dict[str, list[int]]) -> dict[str, ResolvedSet]:
    """Neuron sets as graph indices; ids absent from this graph are dropped and listed."""
    known = graph.neurons["neuron_id"].to_numpy()
    out = {}
    for name, ids in sets.items():
        arr = np.asarray(ids, dtype=np.int64)
        present = np.isin(arr, known)
        kept = arr[present]
        index = graph.index_of(kept) if kept.size else np.zeros(0, dtype=np.int64)
        out[name] = ResolvedSet(name, kept.tolist(), index, arr[~present].tolist())
    return out


def poisson_rates(
    n: int, cond: E1Condition | PredictionCondition, sets: dict[str, ResolvedSet]
) -> np.ndarray:
    """Per-neuron Poisson rate vector for a condition; a neuron in two sets takes the larger rate."""
    rate = np.zeros(n, dtype=np.float64)
    for name, hz in cond.stimulate.items():
        idx = sets[name].index
        if idx.size == 0:
            raise ValueError(f"condition {cond.name}: stimulated set {name} has no neuron in this graph")
        rate[idx] = np.maximum(rate[idx], hz)
    return rate


# reference (published Shiu output) -------------------------------------------------------------------
def reference_rates(path: Path) -> tuple[pd.Series, int]:
    """(mean rate per FlyWire id, number of trials) of a Shiu spike parquet of 1 s trials."""
    df = pd.read_parquet(path, columns=["t", "trial", "flywire_id"])
    n_trials = int(df["trial"].max()) + 1 if len(df) else 0
    if len(df) and float(df["t"].max()) > 1.0:
        raise ValueError(f"{path.name}: spike after 1.0 s; not a 1 s Shiu trial")
    return df.groupby("flywire_id").size() / n_trials, n_trials


def reference_trial_rates(path: Path, ids: list[int]) -> np.ndarray:
    """Per-trial mean rate (Hz) over ``ids`` in a Shiu spike parquet (1 s trials; silent trials count 0)."""
    df = pd.read_parquet(path, columns=["trial", "flywire_id"])
    n_trials = int(df["trial"].max()) + 1 if len(df) else 0
    sub = df[df["flywire_id"].isin(list(ids))]
    per_trial = sub.groupby("trial").size().reindex(range(n_trials), fill_value=0).to_numpy(np.float64)
    return per_trial / max(len(ids), 1)


def compare_to_reference(
    ours: pd.Series, ref: pd.Series, active_hz: float, readout: dict[str, list[int]]
) -> dict[str, Any]:
    """Descriptive comparison with a published Shiu output (another FlyWire version; not a parity test).

    Neurons are matched by root id; ids that changed between versions drop out of the comparison.
    """
    o = ours.sort_index()
    r = ref.reindex(o.index, fill_value=0.0)
    act = (o >= active_hz) | (r >= active_hz)
    a_o, a_r = o[act].to_numpy(), r[act].to_numpy()
    r_val = float(np.corrcoef(a_o, a_r)[0, 1]) if act.sum() > 1 and a_o.std() > 0 and a_r.std() > 0 else None
    ours_ids = set(o.index)
    ref_active = set(ref[ref >= active_hz].index)
    ref_here = ref_active & ours_ids
    our_active = set(o[o >= active_hz].index)
    either = our_active | ref_here
    return {
        "reference_active": len(ref_active),
        "reference_active_ids_in_graph": len(ref_here),
        "ours_active": len(our_active),
        "active_both": len(our_active & ref_here),
        "jaccard_active": len(our_active & ref_here) / len(either) if either else None,
        "pearson_r_active": r_val,
        "readout": {
            name: {
                str(i): {
                    "ours_hz": float(ours[i]) if i in ours_ids else None,
                    "reference_hz": float(ref.get(i, 0.0)),
                }
                for i in ids
            }
            for name, ids in readout.items()
        },
    }


def load_references(
    cfg: E1ShiuConfig, conditions: list[E1Condition], sets: dict[str, ResolvedSet]
) -> tuple[dict[str, pd.Series], dict[str, int], dict[str, dict[str, np.ndarray]]]:
    """Per reference file: mean rate per id, trial count, and per-trial rates of each readout set."""
    rates: dict[str, pd.Series] = {}
    n_trials: dict[str, int] = {}
    trial_rates: dict[str, dict[str, np.ndarray]] = {}
    for c in conditions:
        if not c.reference:
            continue
        path = shiu_root(cfg) / c.reference
        if c.reference not in rates:
            rates[c.reference], n_trials[c.reference] = reference_rates(path)
        per = trial_rates.setdefault(c.reference, {})
        for name in c.readout:
            if name not in per and sets[name].ids:
                per[name] = reference_trial_rates(path, sets[name].ids)
    return rates, n_trials, trial_rates


# trials ----------------------------------------------------------------------------------------------
_SHARED: dict[str, Any] = {}  # set in the parent before the fork; read by the workers


def run_trial(job: tuple[str, int, int, float]) -> dict[str, Any]:
    """One independent trial from rest (Shiu run_trial): build, drive, step, count spikes."""
    from flybrain.core.brian2_reference import Brian2ReferenceEngine
    from flybrain.core.params import LIFParams, steps_for

    cond_name, trial, seed, t_run_ms = job
    cfg: E1ShiuConfig = _SHARED["cfg"]
    w = silenced(_SHARED["weights"][cond_name], _SHARED.get("silence", {}).get(cond_name))
    tag = f"[{cond_name} trial {trial} pid {os.getpid()}]"
    t0 = time.perf_counter()
    eng = Brian2ReferenceEngine.from_graph(
        w, LIFParams(), dt_ms=cfg.dt, batch=1, seed=seed, codegen_target=cfg.codegen_target
    )
    eng.set_input(poisson_rate_hz=_SHARED["rates"][cond_name])
    build_s = time.perf_counter() - t0
    print(f"{tag} network built: {eng.n_neurons:,} neurons, {w.nnz:,} synapses, {build_s:.1f} s", flush=True)
    total = steps_for(t_run_ms, cfg.dt)
    chunk = max(1, steps_for(min(cfg.progress_chunk_ms, t_run_ms), cfg.dt))
    done = 0
    t_run0 = time.perf_counter()
    while done < total:
        n = min(chunk, total - done)
        eng.step(n)
        done += n
        wall = time.perf_counter() - t_run0
        model_ms = done * cfg.dt
        print(
            f"{tag} t={model_ms:7.1f} ms  wall={wall:8.1f} s  "
            f"{60.0 * model_ms / wall:8.1f} model ms per wall min  spikes={int(eng.spike_counts().sum()):,}",
            flush=True,
        )
    out = {
        "condition": cond_name,
        "trial": trial,
        "seed": seed,
        "counts": eng.spike_counts()[0].astype(np.int32),
        "build_s": build_s,
        "run_s": time.perf_counter() - t_run0,
        "qrtf": eng.qrtf(),
    }
    movie_ms = _SHARED.get("movie_ms", 0.0)
    if trial == 0 and movie_ms > 0:  # spikes of the first movie_ms for the activity movie
        ev = eng.spike_events()
        t_ms = ev.step * cfg.dt
        keep = (ev.trial == 0) & (t_ms < movie_ms)
        out["events"] = (t_ms[keep].astype(np.float64), ev.neuron[keep].astype(np.int64))
    return out


# per-trial persistence and a dispatch that survives a lost worker (predictions mode) ---------------------
TRIALS_DIR = "trials"
TRIAL_TIMEOUT_S = 900.0  # a 1000 ms trial takes about 13 s wall; a trial past this is hung and is rerun
RETRIES = 1  # reruns of a lost trial before the dispatch gives up on it


def trial_file(out: Path, cond: str, trial: int) -> Path:
    """Where one finished trial's counts live: <out>/trials/<condition>__trial<NNN>.npz."""
    return out / TRIALS_DIR / f"{cond}__trial{trial:03d}.npz"


def save_trial(path: Path, res: dict[str, Any], t_run_ms: float) -> None:
    """Write one trial's counts and timings atomically (a partial file never has the final name)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(
        tmp,
        counts=np.asarray(res["counts"], dtype=np.int32),
        condition=np.str_(res["condition"]),
        trial=np.int64(res["trial"]),
        seed=np.int64(res["seed"]),
        t_run_ms=np.float64(t_run_ms),
        qrtf=np.float64(res["qrtf"]),
        build_s=np.float64(res["build_s"]),
        run_s=np.float64(res["run_s"]),
    )
    os.replace(tmp, path)


def load_trial(path: Path) -> dict[str, Any]:
    """A trial written by save_trial, as the dict run_trial returns (without events)."""
    with np.load(path) as z:
        return {
            "condition": str(z["condition"]),
            "trial": int(z["trial"]),
            "seed": int(z["seed"]),
            "t_run_ms": float(z["t_run_ms"]),
            "counts": z["counts"].astype(np.int32),
            "qrtf": float(z["qrtf"]),
            "build_s": float(z["build_s"]),
            "run_s": float(z["run_s"]),
        }


def _trial_child(target: Callable[[tuple], dict[str, Any]], job: tuple, path: Path) -> None:
    save_trial(path, target(job), job[3])


def dispatch_trials(
    target: Callable[[tuple], dict[str, Any]],
    jobs: list[tuple[str, int, int, float]],
    out: Path,
    workers: int,
    *,
    timeout_s: float = TRIAL_TIMEOUT_S,
    poll_s: float = 1.0,
) -> Iterator[dict[str, Any]]:
    """Yield each job's result (``resumed`` True when it was read from disk), every one persisted first.

    Jobs are (condition, trial, seed, t_run_ms). A job whose trial file exists is read, not rerun (resume).
    The others run one forked process per trial, at most ``workers`` at once (as Pool maxtasksperchild=1
    did), and the child writes the trial file. A child that exits without its file (crash, signal, OOM
    kill) or runs past ``timeout_s`` is logged as a worker death and rerun up to ``RETRIES`` times, so the
    parent never waits on a lost task. Trials still missing after that raise RuntimeError after the rest
    have finished; their files are absent, so ``--resume`` redoes only them.
    """
    ctx = mp.get_context("fork")
    pending: deque[tuple[tuple, int]] = deque()
    for job in jobs:
        path = trial_file(out, job[0], job[1])
        if path.exists():
            res = load_trial(path)
            if (res["condition"], res["trial"], res["seed"], res["t_run_ms"]) != tuple(job):
                raise ValueError(f"{path} holds {res['condition']} trial {res['trial']} seed {res['seed']} "
                                 f"{res['t_run_ms']} ms, not the job {job}")  # fmt: skip
            yield {**res, "resumed": True}
        else:
            pending.append((job, 0))
    running: dict[Any, tuple[tuple, int, float]] = {}
    failed: list[tuple] = []
    try:
        while pending or running:
            while pending and len(running) < max(1, workers):
                job, attempt = pending.popleft()
                sys.stdout.flush()
                sys.stderr.flush()
                proc = ctx.Process(target=_trial_child, args=(target, job, trial_file(out, job[0], job[1])))
                proc.start()
                running[proc] = (job, attempt, time.monotonic())
            wait_sentinels([p.sentinel for p in running], timeout=poll_s)
            for proc in list(running):
                job, attempt, t_start = running[proc]
                path = trial_file(out, job[0], job[1])
                if proc.exitcode is None:
                    if time.monotonic() - t_start <= timeout_s:
                        continue
                    proc.terminate()
                    proc.join(10)
                    if proc.exitcode is None:
                        proc.kill()
                        proc.join()
                    reason = f"no result after {timeout_s:.0f} s, terminated"
                else:
                    proc.join()
                    if proc.exitcode == 0 and path.exists():
                        del running[proc]
                        yield {**load_trial(path), "resumed": False}
                        continue
                    code = proc.exitcode
                    reason = f"exit code {code}" + (f" (signal {-code})" if code < 0 else "")
                    reason += "" if path.exists() or code != 0 else ", no trial file"
                del running[proc]
                again = attempt < RETRIES
                print(
                    f"worker death: pid {proc.pid}, {job[0]} trial {job[1]} (attempt {attempt + 1}): "
                    f"{reason}; " + ("rerunning it" if again else "giving up on it"),
                    file=sys.stderr,
                    flush=True,
                )
                if again:
                    pending.appendleft((job, attempt + 1))
                else:
                    failed.append(job)
    finally:
        for proc in running:
            proc.terminate()
        for proc in running:
            proc.join(10)
    if failed:
        names = ", ".join(f"{j[0]} trial {j[1]}" for j in failed)
        raise RuntimeError(
            f"{len(failed)} trial(s) failed {RETRIES + 1} time(s): {names}; rerun with --resume {out}"
        )


# MLflow ----------------------------------------------------------------------------------------------
class Tracker:
    """Logs to one MLflow run; without a run id (--no-mlflow) every call does nothing."""

    def __init__(self, run_id: str | None = None):
        self.run_id = run_id
        if run_id is not None:
            import mlflow

            self.client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())

    def params(self, params: dict[str, Any]) -> None:
        if self.run_id:
            for k, v in params.items():
                self.client.log_param(self.run_id, k, str(v)[:6000])

    def metric(self, key: str, value: float, step: int = 0) -> None:
        if self.run_id and value is not None and np.isfinite(value):
            self.client.log_metric(self.run_id, key, float(value), step=step)

    def artifact(self, path: Path, subdir: str | None = None) -> None:
        if self.run_id:
            self.client.log_artifact(self.run_id, str(path), subdir)

    def tag(self, key: str, value: str) -> None:
        if self.run_id:
            self.client.set_tag(self.run_id, key, value)

    def end(self, status: str) -> None:
        if self.run_id:
            self.client.set_terminated(self.run_id, status=status)


# figures and movies ----------------------------------------------------------------------------------
VIZ_EXPERIMENT = "E1_engine_gate"
SUPERCLASS_BAND_HZ = (0.5, 5.0)  # docs/04 E1 operating-point targets: per-superclass band (design)
DRIVEN_GROUP = "sugar GRN (driven)"
DRIVEN_LABEL = "sugar GRNs (Poisson-driven)"
REFERENCE_LABEL = "Shiu repo example output, v630, 30 trials"
MOVIE_FPS = 25.0
MOVIE_MAX_S = 30.0
MOVIE_MAX_BYTES = 20 * 1024 * 1024


def superclass_labels(graph: ConnectomeGraph) -> np.ndarray:
    """Superclass per neuron as strings; "unknown" where the annotation table gives none."""
    sc = graph.neurons["superclass"].astype(object)
    return np.array(["unknown" if v is None or v != v or v == "" else str(v) for v in sc], dtype=object)


def group_rates(rates: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Mean rate per group over trials, with a 95% interval (mean +/- 1.96 SE over trials) when trials > 1.

    ``rates`` is (trials, n) in Hz; per trial, a group's rate is the mean over its neurons.
    """
    rates = np.atleast_2d(np.asarray(rates, dtype=np.float64))
    codes, names = pd.factorize(pd.Series(labels, dtype=object), sort=True)
    size = np.bincount(codes, minlength=len(names)).astype(np.float64)
    per_trial = np.stack([np.bincount(codes, weights=r, minlength=len(names)) / size for r in rates])
    df = pd.DataFrame({"mean": per_trial.mean(axis=0), "n": size.astype(np.int64)}, index=list(names))
    if rates.shape[0] > 1:
        half = 1.96 * per_trial.std(axis=0, ddof=1) / np.sqrt(rates.shape[0])
        df["lo"], df["hi"] = df["mean"] - half, df["mean"] + half
    return df


def readout_trial_rates(counts: np.ndarray, index: np.ndarray, t_run_ms: float) -> np.ndarray:
    """Per-trial rate (Hz) of a readout set: the mean over its neurons of each trial's spike count rate."""
    return np.atleast_2d(counts)[:, index].mean(axis=1) / (t_run_ms / 1000.0)


def driven_labels(labels: np.ndarray, driven: np.ndarray | None) -> np.ndarray:
    """Superclass labels with the driven neurons (boolean mask) relabelled as their own group."""
    lab = np.asarray(labels, dtype=object).copy()
    if driven is not None:
        lab[np.asarray(driven, dtype=bool)] = DRIVEN_GROUP
    return lab


def movie_order(
    neuron_idx: np.ndarray, labels: np.ndarray, driven: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Neurons that spike, grouped by superclass (largest group first), ascending index within a group.

    ``driven`` (boolean mask over all neurons) puts the externally driven neurons in their own group.
    """
    idx = np.unique(np.asarray(neuron_idx, dtype=np.int64))
    lab = driven_labels(labels, driven)[idx]
    names, n = np.unique(lab.astype(str), return_counts=True)
    rank = {g: r for r, g in enumerate(names[np.lexsort((names, -n))])}
    key = np.array([rank[g] for g in lab.astype(str)], dtype=np.int64)
    o = np.lexsort((idx, key))
    return idx[o], lab[o].astype(str)


def movie_step_ms(slowdown: float) -> float:
    """Model ms per frame so that one model second lasts ``slowdown`` movie seconds."""
    return 1000.0 / (slowdown * MOVIE_FPS)


class Visuals:
    """Figures and movies of one run: <root>/figures/<experiment>/<run>/, <root>/animations/..., MLflow.

    ``root`` None means data/figures and data/animations. Figures are rendered into a hidden staging
    directory and moved into place, so the status page never serves a half-written file. A failure is
    reported and recorded, not raised: the spike data are the run's product, the pictures views of them.
    """

    def __init__(self, run: str, tracker: Tracker, root: Path | None = None):
        from flybrain.viz.figures import FIGURE_ROOT, figure_dir

        self.run, self.tracker = run, tracker
        figure_root = root / "figures" if root else FIGURE_ROOT
        self.animation_root = root / "animations" if root else None
        self.figure_dir = figure_dir(VIZ_EXPERIMENT, run, figure_root)
        self.staging = figure_root / ".staging"
        self.figures: dict[str, list[str]] = {}
        self.movies: dict[str, str] = {}
        self.errors: list[str] = []

    def _fail(self, what: str, exc: BaseException) -> None:
        msg = f"{what}: {type(exc).__name__}: {exc}"
        self.errors.append(msg)
        print(f"VIZ FAILED {msg}", flush=True)
        traceback.print_exc()

    def figure(self, builder: Any, *args: Any, name: str, log: bool, **kwargs: Any) -> list[Path]:
        """Light and dark PNG and SVG of ``builder(*args, **kwargs)``; logged to MLflow when ``log``."""
        from flybrain.viz.figures import save_themed

        try:
            staged = save_themed(
                builder,
                *args,
                experiment=VIZ_EXPERIMENT,
                run=self.run,
                name=name,
                root=self.staging,
                **kwargs,
            )
            self.figure_dir.mkdir(parents=True, exist_ok=True)
            final = []
            for path in staged:
                final.append(self.figure_dir / path.name)
                os.replace(path, final[-1])
            self.figures[name] = [str(p) for p in final]
            print(f"figure {name}: {len(final)} files in {self.figure_dir}", flush=True)
            if log:
                for path in final:
                    self.tracker.artifact(path, "figures")
            return final
        except Exception as exc:  # reported and recorded, see class doc
            self._fail(f"figure {name}", exc)
            return []

    def movie(
        self,
        name: str,
        events: tuple[np.ndarray, np.ndarray],
        labels: np.ndarray,
        *,
        movie_ms: float,
        slowdown: float,
        title: str,
        driven: np.ndarray | None = None,
    ) -> Path | None:
        """Activity movie of one trial's first ``movie_ms`` (spiking neurons only) at 1/``slowdown`` speed.

        ``driven`` (boolean mask) shows the externally driven neurons as their own group; the legend gives
        each group's spiking count against its size in the network.
        """
        from flybrain.viz.animate import activity_movie, animation_path

        try:
            times, idx = events
            if idx.size == 0:
                raise ValueError("no spikes in the movie window")
            order, groups = movie_order(idx, labels, driven)
            all_lab, all_n = np.unique(driven_labels(labels, driven).astype(str), return_counts=True)
            step = movie_step_ms(slowdown)
            n_frames = int(np.floor(movie_ms / step + 1e-9))
            out = animation_path(VIZ_EXPERIMENT, self.run, name, root=self.animation_root)
            every = int(MOVIE_FPS * 2)  # publish the movie so far every 2 s of movie

            def progress(i: int, n: int) -> None:
                if i % every == 0 or i == n:
                    print(f"movie {name}: frame {i}/{n}", flush=True)

            activity_movie(
                (times, idx),
                out,
                order=order,
                groups=groups,
                window_ms=min(250.0, movie_ms),
                step_ms=step,
                fps=MOVIE_FPS,
                t_stop_ms=movie_ms,
                rate_bin_ms=10.0,
                title=title,
                progress=progress,
                partial_every=every,
                rate_label="rate per spiking neuron (Hz)",
                group_totals={str(g): int(n) for g, n in zip(all_lab, all_n, strict=True)},
            )
            size = out.stat().st_size
            print(
                f"movie {name}: {out} ({size / 1e6:.1f} MB, {n_frames / MOVIE_FPS:.1f} s, "
                f"{order.size:,} neurons)",
                flush=True,
            )
            if size > MOVIE_MAX_BYTES:
                print(f"WARNING movie {name} is {size / 1e6:.1f} MB, over the 20 MB budget", flush=True)
            self.movies[name] = str(out)
            self.tracker.artifact(out, "animations")
            return out
        except Exception as exc:  # reported and recorded, see class doc
            self._fail(f"movie {name}", exc)
            return None

    def close(self) -> None:
        shutil.rmtree(self.staging / VIZ_EXPERIMENT / self.run, ignore_errors=True)


def condition_figures(
    viz: Visuals,
    cond: E1Condition,
    counts: np.ndarray,
    t_run_ms: float,
    labels: np.ndarray,
    *,
    final: bool,
    driven: np.ndarray | None = None,
) -> None:
    """Rate histogram and rates per superclass of one condition from the trials done so far.

    Both draw the docs/04 E1 item 4 lines for reference only (no verdict: the regime check runs over the
    gain-drive grid under the D1 stimuli). ``driven`` (boolean mask) marks the Poisson-driven neurons,
    which are stacked apart in the histogram and left out of its share above 100 Hz.
    """
    from flybrain.viz.figures import rate_histogram, rates_by_group

    rates = np.atleast_2d(counts) / (t_run_ms / 1000.0)
    n = rates.shape[0]
    trials = f"trial{'s' if n != 1 else ''}"
    viz.figure(
        rate_histogram,
        rates,
        name=f"rate_histogram_{cond.name}",
        log=final,
        criterion=False,
        driven=driven,
        driven_label=DRIVEN_LABEL,
        title=f"{cond.name}, mean of {n} {trials}, sugar drive only",
    )
    lo, hi = SUPERCLASS_BAND_HZ
    viz.figure(
        rates_by_group,
        group_rates(rates, labels),
        name=f"rates_by_superclass_{cond.name}",
        log=final,
        band=SUPERCLASS_BAND_HZ,
        criterion=False,
        title=(
            f"{cond.name}, {n} {trials}, sugar drive only\n"
            f"band {lo:g} to {hi:g} Hz: docs/04 target under D1 stimuli (design)\n"
            "Rate per superclass"
        ),
    )


def outcome_figures(
    viz: Visuals,
    conditions: list[E1Condition],
    per_cond_counts: dict[str, np.ndarray | None],
    sets: dict[str, ResolvedSet],
    references: dict[str, pd.Series],
    reference_trials: dict[str, dict[str, np.ndarray]],
    t_run_ms: float,
    *,
    final: bool,
) -> None:
    """Per readout set: trial rates of every condition against the reference (Shiu's example output).

    ``reference_trials`` maps a reference file -> readout set -> the reference's per-trial rates (Hz),
    drawn as the reference's own 95% interval.
    """
    from flybrain.viz.figures import condition_outcome

    readouts = [r for r in dict.fromkeys(r for c in conditions for r in c.readout) if sets[r].index.size]
    for name in readouts:
        trials, ref, ref_tr = {}, {}, {}
        for c in conditions:
            if name not in c.readout or per_cond_counts.get(c.name) is None:
                continue
            trials[c.name] = readout_trial_rates(per_cond_counts[c.name], sets[name].index, t_run_ms)
            if c.reference in references:
                r = references[c.reference]
                ref[c.name] = float(np.mean([float(r.get(i, 0.0)) for i in sets[name].ids]))
                rt = reference_trials.get(c.reference, {}).get(name)
                if rt is not None:
                    ref_tr[c.name] = rt
        if not trials:
            continue
        ref_txt = f"\nreference ({REFERENCE_LABEL}): {next(iter(ref.values())):.1f} Hz" if ref else ""
        viz.figure(
            condition_outcome,
            trials,
            ref,
            name=f"outcome_{name}",
            log=final,
            readout=name,
            reference_label=REFERENCE_LABEL,
            reference_trials=ref_tr or None,
            title=f"{name} per trial{ref_txt}",
        )


def redraw(run_dir: Path, *, config: Path | None, no_mlflow: bool) -> int:
    """Redraw the condition and outcome figures of a finished run from its saved counts.

    Reads DIR/results.yaml and DIR/<condition>_counts.npz, replaces the run's figure files and their
    MLflow artifacts (tag ``figures_redrawn_utc``), and records the redraw in results.yaml.
    """
    from flybrain.connectome.flywire import load_flywire

    res_path = run_dir / "results.yaml"
    res = yaml.safe_load(res_path.read_text(encoding="utf-8"))
    cfg_path = config if config is not None else REPO_ROOT / res["config"]
    cfg = E1ShiuConfig.from_yaml(cfg_path)
    by_name = {c.name: c for c in cfg.conditions}
    missing = [n for n in res["conditions"] if n not in by_name]
    if missing:
        raise SystemExit(f"conditions {missing} of {res_path} are not in {cfg_path}")
    conditions = [by_name[n] for n in res["conditions"]]
    t_run_ms = float(res["t_run_ms"])
    graph = load_flywire(signs="docs05", shiu_root=shiu_root(cfg))
    ids = graph.neurons["neuron_id"].to_numpy()
    counts: dict[str, np.ndarray | None] = {}
    for c in conditions:
        with np.load(run_dir / f"{c.name}_counts.npz", allow_pickle=False) as z:
            if not np.array_equal(z["neuron_id"], ids):
                raise SystemExit(f"{c.name}_counts.npz: neuron ids differ from the loaded graph")
            counts[c.name] = z["counts"]
    labels = superclass_labels(graph)
    sets = resolve_sets(graph, cfg.neuron_sets)
    references, _, ref_trial_rates = load_references(cfg, conditions, sets)
    tracker = Tracker(None if no_mlflow else res.get("mlflow_run_id"))
    if tracker.run_id:
        print(f"MLflow run {tracker.run_id} (attached for the redraw)", flush=True)
    viz = Visuals(run_dir.name, tracker)
    try:
        for c in conditions:
            driven = poisson_rates(graph.n_neurons, c, sets) > 0
            condition_figures(viz, c, counts[c.name], t_run_ms, labels, final=True, driven=driven)
        outcome_figures(viz, conditions, counts, sets, references, ref_trial_rates, t_run_ms, final=True)
    finally:
        viz.close()
    stamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    res["figures"] = {**(res.get("figures") or {}), **viz.figures}
    res.setdefault("figures_redrawn", []).append(
        {"utc": stamp, "script_config": str(cfg_path), "errors": list(viz.errors)}
    )
    dump_yaml(res, res_path)
    tracker.artifact(res_path)
    tracker.tag("figures_redrawn_utc", stamp)
    print(
        f"redrew {len(viz.figures)} figures into {viz.figure_dir}; errors: {viz.errors or 'none'}", flush=True
    )
    return 1 if viz.errors else 0


# predictions mode (docs/04 E1 "fraction reproduced on v783") --------------------------------------------
FRACTION_MIN = 0.85  # docs/04 E1 gate table (0.91 published on v630)


def prediction_figure(rows: list[dict[str, Any]], *, title: str, theme: str = "light") -> Any:
    """Readout change (test minus baseline) per prediction, marked reproduced or not."""
    from matplotlib.lines import Line2D

    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import HAIR_W, theme_context

    rows = [r for r in rows if r["call"] is not None]
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.5, 1.6 + 0.2 * len(rows))
        ax = fig.subplots()
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows, strict=True):
            ok = r["reproduced"]
            ax.plot(
                r["test_hz"] - r["base_hz"], yi, ls="none", marker="o" if ok else "X", ms=7,
                color=p.series[0] if ok else p.critical, mec=p.surface, mew=1.0, zorder=3,
            )  # fmt: skip
        ax.axvline(0.0, color=p.baseline, lw=HAIR_W)
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_yticks(y, [f"{r['id']}  expect {r['expect']}, call {r['call']}" for r in rows], fontsize=7)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("readout rate, test minus baseline (Hz, symlog), mean over paired trials")
        handles = [
            Line2D([], [], ls="none", marker="o", ms=6, color=p.series[0], label="reproduced"),
            Line2D([], [], ls="none", marker="X", ms=6, color=p.critical, label="not reproduced"),
        ]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_title(title, fontsize=9)
    return fig


def run_predictions(args: argparse.Namespace, cfg: E1ShiuConfig) -> int:
    """Run the conditions of the first ``args.first`` predictions (all by default), score, log, report."""
    from flybrain.connectome.flywire import load_flywire

    doc = ShiuPredictions.from_yaml(args.predictions)
    preds, conds = doc.select(args.first)
    alpha = doc.scoring.alpha
    trials, t_run_ms, workers = cfg.trials, cfg.t_run_ms, cfg.workers
    if args.dry_run:
        preds, trials, t_run_ms, workers = preds[:1], 1, min(DRY_RUN_MS, cfg.t_run_ms), 1
        conds = [c for c in conds if c.name in (preds[0].condition, preds[0].baseline)]
    run_name = cfg.run_id + "-predictions" + ("-dryrun" if args.dry_run else "-full" if args.full else "")
    if args.resume is not None:
        out = args.resume
        if not out.is_dir():
            raise SystemExit(f"--resume: {out} is not a directory")
        n_on_disk = len(list((out / TRIALS_DIR).glob("*__trial*[0-9].npz")))
        print(f"resuming {out}: {n_on_disk} trial file(s) on disk", flush=True)
    else:
        out = args.out or DERIVED / f"{run_name}_{time.strftime('%Y%m%dT%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(preds)} predictions, {len(conds)} conditions, {trials} trials x {t_run_ms} ms, "
        f"{workers} workers; output {out}",
        flush=True,
    )
    t0 = time.perf_counter()
    graph = load_flywire(signs="shiu", shiu_root=shiu_root(cfg))
    sets = resolve_sets(graph, doc.v783_neuron_sets())
    for rs in sets.values():
        if rs.missing:
            print(f"neuron set {rs.name}: {len(rs.missing)} id(s) neither in v783 nor mapped: {rs.missing}")
    w = weight_matrix(graph, graph.neurons["sign"].to_numpy().astype(np.int64))
    rates = {c.name: poisson_rates(graph.n_neurons, c, sets) for c in conds}
    silence = {c.name: np.concatenate([sets[s].index for s in c.silence]) for c in conds if c.silence}
    readouts: dict[str, set[str]] = {c.name: set() for c in conds}
    for q in preds:
        readouts[q.condition].add(q.readout)
        readouts[q.baseline].add(q.base_readout)
    print(f"graph and sets in {time.perf_counter() - t0:.0f} s; {graph.n_neurons:,} neurons", flush=True)

    card = build_run_card(cfg)
    experiment = "E1-dryrun" if args.dry_run else "E1"
    tracker = Tracker()
    if not args.no_mlflow:
        tags = {**card.tags(), "mode": "predictions", "dry_run": str(args.dry_run), "trials": str(trials)}
        tracker = Tracker(mlflow_run(experiment, run_name, tags)[1])
        print(f"MLflow run {tracker.run_id} (experiment {experiment})", flush=True)
    card_path = out / "run_card.yaml"
    if card_path.exists():  # a resumed run keeps the first card
        card_path = out / f"run_card_resume_{time.strftime('%Y%m%dT%H%M%S')}.yaml"
    tracker.artifact(card.write(card_path))
    tracker.artifact(args.predictions.resolve())
    tracker.params(
        {"predictions": len(preds), "conditions": len(conds), "trials": trials, "t_run_ms": t_run_ms,
         "dt_ms": cfg.dt, "workers": workers, "signs": "shiu", "alpha": alpha}
    )  # fmt: skip
    status_end = "FAILED"
    try:
        _SHARED.update(cfg=cfg, weights=dict.fromkeys(rates, w), rates=rates, silence=silence, movie_ms=0.0)
        jobs = [(c.name, k, cfg.seed * 1000 + k, t_run_ms) for c in conds for k in range(trials)]
        per = {(c, r): np.zeros(trials) for c, rs in readouts.items() for r in rs if sets[r].index.size}
        spikes = {c.name: np.zeros(trials) for c in conds}
        t_all = time.perf_counter()
        finished = dispatch_trials(run_trial, jobs, out, workers, timeout_s=args.trial_timeout)
        for i, res in enumerate(finished, 1):
            c, k, counts = res["condition"], res["trial"], res["counts"]
            if counts.shape != (graph.n_neurons,):
                raise ValueError(f"{c} trial {k}: {counts.shape[0]} counts, the graph has {graph.n_neurons}")
            for r in readouts[c]:
                if (c, r) in per:
                    per[(c, r)][k] = readout_trial_rates(counts, sets[r].index, t_run_ms)[0]
            spikes[c][k] = counts.sum()
            how = "on disk" if res["resumed"] else f"qRTF {res['qrtf']:.1f}"
            print(f"done {i}/{len(jobs)}: {c} trial {k}, {how}", flush=True)
            tracker.metric("trials_done", i, step=i)
        wall = time.perf_counter() - t_all
        rows = score_predictions(preds, per, alpha)
        n_rep = sum(r["reproduced"] for r in rows)
        frac = n_rep / len(rows)
        agree = sum(r["agrees_with_shiu_model"] for r in rows) / len(rows)
        split = reproduced_by_expect(rows)
        directional = split["directional"]
        complete = len(rows) == len(doc.predictions) and trials == cfg.n_trials_full and not args.dry_run
        verdict = ("pass" if frac >= FRACTION_MIN else "fail") if complete else "partial: no gate verdict"
        title = (
            f"Shiu predictions on v783, Brian2, Shiu signs, {trials} trials per condition\n"
            f"{n_rep} of {len(rows)} reproduced ({frac:.2f}); gate >= {FRACTION_MIN}: {verdict}\n"
            + ", ".join(f"{k} {v['reproduced']}/{v['n']}" for k, v in split.items())
            + "\n"
            f"agreement with Shiu's v630 model calls {agree:.2f}"
        )
        viz = Visuals(out.name, tracker)
        viz.figure(prediction_figure, rows, name="predictions_reproduced", log=True, title=title)
        viz.close()
        results = {
            "run_name": run_name,
            "mlflow_run_id": tracker.run_id,
            "config": str(args.config),
            "predictions_file": str(args.predictions),
            "git_sha": card.provenance.git_sha,
            "git_dirty": card.provenance.git_dirty,
            "graph_content_hash": graph.summary()["content_hash"],
            "trials": trials,
            "t_run_ms": t_run_ms,
            "dt_ms": cfg.dt,
            "signs": "shiu (Connectivity_783 Excitatory column)",
            "stand_ins": "Shiu's signs (PI decision 2026-10-07); no other stand-in applies here",
            "predictions_run": len(rows),
            "predictions_total": len(doc.predictions),
            "reproduced": n_rep,
            "fraction_reproduced": frac,
            "gate_min": FRACTION_MIN,
            "verdict": verdict,
            "reproduced_by_expect": split,
            "fraction_agree_with_shiu_v630_calls": agree,
            "wall_s": wall,
            "wall_s_per_trial_slot": wall * workers / max(len(jobs), 1),
            "neuron_sets_unresolved": {k: v.missing for k, v in sets.items() if v.missing},
            "spikes_per_trial_mean": {c: float(v.mean()) for c, v in spikes.items()},
            "figures": viz.figures,
            "viz_errors": viz.errors,
            "rows": rows,
        }
        res_path = out / "results.yaml"
        dump_yaml(results, res_path)
        tracker.artifact(res_path)
        tracker.metric("fraction_reproduced", frac)
        tracker.metric("fraction_agree_shiu_v630", agree)
        if directional["n"]:
            tracker.metric("fraction_reproduced_directional", directional["fraction"])
        tracker.metric("predictions_run", len(rows))
        tracker.tag("verdict", verdict)
        print(f"{n_rep} of {len(rows)} reproduced ({frac:.3f}); {verdict}; {split}; {res_path}", flush=True)
        status_end = "FINISHED"
    finally:
        tracker.end(status_end)
    return 0


# main ------------------------------------------------------------------------------------------------
def summarise_condition(
    cond: E1Condition,
    counts: np.ndarray,
    t_run_ms: float,
    graph: ConnectomeGraph,
    sets: dict[str, ResolvedSet],
    active_hz: float,
) -> tuple[dict[str, Any], pd.Series]:
    """Summary of one condition's (trials, n) spike counts, and the mean rate per neuron id."""
    rates = counts / (t_run_ms / 1000.0)
    mean, sd = rates.mean(axis=0), rates.std(axis=0)
    ids = graph.neurons["neuron_id"].to_numpy()
    stim = np.zeros(graph.n_neurons, dtype=bool)
    for name in cond.stimulate:
        stim[sets[name].index] = True
    active = mean >= active_hz
    top = np.argsort(-mean, kind="stable")[:25]
    readout = {
        name: {
            "ids": sets[name].ids,
            "missing_ids": sets[name].missing,
            "rate_hz_mean": [float(mean[i]) for i in sets[name].index],
            "rate_hz_sd": [float(sd[i]) for i in sets[name].index],
            "rate_hz_per_trial": [[float(x) for x in rates[:, i]] for i in sets[name].index],
        }
        for name in cond.readout
    }
    summary = {
        "trials": int(counts.shape[0]),
        "stimulated_neurons": int(stim.sum()),
        "stimulated_rate_hz_mean": float(mean[stim].mean()) if stim.any() else None,
        "active_neurons": int(active.sum()),
        "active_non_stimulated": int((active & ~stim).sum()),
        "total_spikes_per_trial_mean": float(counts.sum(axis=1).mean()),
        "network_rate_hz_mean": float(mean.mean()),
        "readout": readout,
        "top_neurons": [
            {
                "id": int(ids[i]),
                "rate_hz": float(mean[i]),
                "stimulated": bool(stim[i]),
                "nt": str(graph.neurons["nt"].iat[i]),
            }
            for i in top
        ],
    }
    return summary, pd.Series(mean, index=ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=None, help="experiment config (required unless --redraw)")
    ap.add_argument("--dry-run", action="store_true", help="first condition, 1 trial of 50 ms, 1 worker")
    ap.add_argument("--full", action="store_true", help="the registered trial count (n_trials_full)")
    ap.add_argument("--conditions", nargs="*", help="run only these condition names")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default data/derived/...)")
    ap.add_argument("--movie-ms", type=float, default=500.0, help="model ms of trial 0 in the movie, 0 none")
    ap.add_argument("--slowdown", type=float, default=20.0, help="movie seconds per model second")
    ap.add_argument("--figure-every", type=int, default=5, help="redraw after every N trials of a condition")
    ap.add_argument(
        "--redraw",
        type=Path,
        default=None,
        metavar="DIR",
        help="redraw the figures of a finished run from DIR (results.yaml, counts); no simulation",
    )
    ap.add_argument("--predictions", type=Path, default=None, help="run and score a Shiu predictions YAML")
    ap.add_argument("--first", type=int, default=None, help="with --predictions: the first N only")
    ap.add_argument(
        "--resume",
        type=Path,
        default=None,
        metavar="DIR",
        help="with --predictions: continue the run in DIR; rerun only trials with no file in DIR/trials",
    )
    ap.add_argument(
        "--trial-timeout",
        type=float,
        default=TRIAL_TIMEOUT_S,
        help="with --predictions: wall seconds before a trial counts as hung and is rerun once",
    )
    args = ap.parse_args(argv)
    if args.redraw is not None:
        return redraw(args.redraw, config=args.config, no_mlflow=args.no_mlflow)
    if args.config is None:
        ap.error("--config is required")
    if args.movie_ms < 0 or args.slowdown <= 0 or args.figure_every < 1:
        ap.error("--movie-ms >= 0, --slowdown > 0 and --figure-every >= 1")
    if args.movie_ms * args.slowdown / 1000.0 > MOVIE_MAX_S:
        ap.error(f"--movie-ms x --slowdown gives a movie over {MOVIE_MAX_S:.0f} s")

    cfg = E1ShiuConfig.from_yaml(args.config)
    if args.full:
        cfg = E1ShiuConfig.model_validate({**cfg.model_dump(), "full_trials": True})
    if args.predictions is not None:
        return run_predictions(args, cfg)
    if args.resume is not None:
        ap.error("--resume applies to --predictions only")
    conditions = list(cfg.conditions)
    if args.conditions:
        unknown = set(args.conditions) - {c.name for c in conditions}
        if unknown:
            ap.error(f"unknown conditions {sorted(unknown)}")
        conditions = [c for c in conditions if c.name in args.conditions]
    trials, t_run_ms, workers = cfg.trials, cfg.t_run_ms, cfg.workers
    if args.dry_run:
        conditions, trials, t_run_ms, workers = conditions[:1], 1, min(DRY_RUN_MS, cfg.t_run_ms), 1
    movie_ms = min(args.movie_ms, t_run_ms)
    run_name = cfg.run_id + ("-dryrun" if args.dry_run else "-full" if args.full else "")
    out = args.out or DERIVED / f"{run_name}_{time.strftime('%Y%m%dT%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"config {args.config} hash {cfg.config_hash()}", flush=True)
    print(
        f"conditions {[c.name for c in conditions]}, {trials} trials x {t_run_ms} ms at dt {cfg.dt} ms, "
        f"{workers} workers, codegen {cfg.codegen_target}; output {out}",
        flush=True,
    )

    from flybrain.connectome.flywire import load_flywire, table_status

    t0 = time.perf_counter()
    status = table_status()
    for name, ok in status.items():
        print(f"table {'present' if ok else 'MISSING'}: {name}", flush=True)
    graph, graphs = condition_graphs(
        conditions, lambda signs: load_flywire(signs=signs, shiu_root=shiu_root(cfg))
    )
    load_s = time.perf_counter() - t0
    gsums = {rule: g.summary() for rule, g in graphs.items()}
    gsum = gsums["docs05"]
    for rule, g in graphs.items():
        print(
            f"FlyWire {g.version} signs {rule}: {g.n_neurons:,} neurons, {g.n_edges:,} edges, "
            f"{gsums[rule]['synapses']:,} synapses, content_hash {gsums[rule]['content_hash']}",
            flush=True,
        )
        for note in g.notes:
            print(f"  {note}", flush=True)
    print(
        f"graphs loaded in {load_s:.0f} s; missing tables: {list(graph.missing_tables) or 'none'}", flush=True
    )
    labels = superclass_labels(graph)
    n_unknown = int((labels == "unknown").sum())
    print(f"superclass labels: {len(set(labels))} groups, {n_unknown:,} neurons 'unknown'", flush=True)
    sets = resolve_sets(graph, cfg.neuron_sets)
    for rs in sets.values():
        if rs.missing:
            print(f"neuron set {rs.name}: {len(rs.missing)} id(s) not in v783, dropped: {rs.missing}")
    weights, rates, sign_diff = {}, {}, {}
    base_sign = graph.neurons["sign"].to_numpy().astype(np.int64)
    for c in conditions:
        g = graphs[SIGN_RULES[c.sign_source]]
        sign = g.neurons["sign"].to_numpy().astype(np.int64)
        sign_diff[c.name] = int((sign != base_sign).sum())
        weights[c.name] = weight_matrix(g, sign)
        rates[c.name] = poisson_rates(graph.n_neurons, c, sets)
        print(
            f"condition {c.name}: {int((rates[c.name] > 0).sum())} Poisson targets, signs {c.sign_source} "
            f"(load_flywire signs={SIGN_RULES[c.sign_source]}; {sign_diff[c.name]:,} neurons differ from "
            "the docs05 rule)",
            flush=True,
        )
    references, ref_trials, ref_trial_rates = load_references(cfg, conditions, sets)

    card = build_run_card(cfg)
    experiment = "E1-dryrun" if args.dry_run else "E1"
    tracker = Tracker()
    if not args.no_mlflow:
        tags = {
            **card.tags(),
            "dry_run": str(args.dry_run),
            "graph.content_hash": gsum["content_hash"],
            **{f"graph.content_hash.{rule}": s["content_hash"] for rule, s in gsums.items()},
            "graph.dataset": f"{graph.dataset} {graph.version}",
            "trials": str(trials),
            "t_run_ms": str(t_run_ms),
        }
        tracker = Tracker(mlflow_run(experiment, run_name, tags)[1])
        print(
            f"MLflow run {tracker.run_id} name {run_name} "
            f"(experiment {experiment}, {default_tracking_uri()})",
            flush=True,
        )
    viz = Visuals(out.name, tracker)
    print(f"figures: {viz.figure_dir}", flush=True)
    tracker.artifact(card.write(out / "run_card.yaml"))
    tracker.artifact(args.config.resolve())
    tracker.params(
        {
            "config_hash": card.provenance.config_hash,
            "conditions": ",".join(c.name for c in conditions),
            "trials": trials,
            "t_run_ms": t_run_ms,
            "dt_ms": cfg.dt,
            "workers": workers,
            "codegen_target": cfg.codegen_target,
            "graph_neurons": graph.n_neurons,
            "graph_edges": graph.n_edges,
            "graph_synapses": gsum["synapses"],
            "graph_missing_tables": "; ".join(graph.missing_tables) or "none",
            "sign_rules": ",".join(f"{c.name}={SIGN_RULES[c.sign_source]}" for c in conditions),
            "movie_ms": movie_ms,
            "movie_slowdown": args.slowdown,
        }
    )

    results: dict[str, Any] = {
        "run_id": cfg.run_id,
        "run_name": run_name,
        "mlflow_run_id": tracker.run_id,
        "mlflow_experiment": None if args.no_mlflow else experiment,
        "dry_run": args.dry_run,
        "config": str(args.config),
        "config_hash": card.provenance.config_hash,
        "git_sha": card.provenance.git_sha,
        "git_dirty": card.provenance.git_dirty,
        "engine": cfg.engine,
        "dt_ms": cfg.dt,
        "t_run_ms": t_run_ms,
        "trials": trials,
        "graph": {
            "dataset": graph.dataset,
            "version": graph.version,
            "neurons": graph.n_neurons,
            "edges": graph.n_edges,
            "synapses": gsum["synapses"],
            "content_hash": gsum["content_hash"],
            "content_hash_per_sign_rule": {rule: s["content_hash"] for rule, s in gsums.items()},
            "missing_tables": list(graph.missing_tables),
            "tables_present": status,
            "superclass_unknown": n_unknown,
        },
        "neuron_sets": {k: {"n": len(v.ids), "missing_ids": v.missing} for k, v in sets.items()},
        "conditions": {},
    }
    per_cond: dict[str, list[dict[str, Any]]] = {c.name: [] for c in conditions}

    def stacked(name: str) -> np.ndarray | None:
        rs = sorted(per_cond[name], key=lambda r: r["trial"])
        return np.stack([r["counts"] for r in rs]) if rs else None

    status_end = "FAILED"
    try:
        _SHARED.update(cfg=cfg, weights=weights, rates=rates, movie_ms=movie_ms)
        jobs = [(c.name, k, cfg.seed * 1000 + k, t_run_ms) for c in conditions for k in range(trials)]
        by_name = {c.name: c for c in conditions}
        t_all = time.perf_counter()
        pool = mp.get_context("fork").Pool(workers, maxtasksperchild=1) if workers > 1 else None
        finished = pool.imap_unordered(run_trial, jobs) if pool else map(run_trial, jobs)
        try:
            for i, res in enumerate(finished, 1):
                cond = by_name[res["condition"]]
                per_cond[cond.name].append(res)
                print(
                    f"done {i}/{len(jobs)}: {cond.name} trial {res['trial']} build {res['build_s']:.0f} s,"
                    f" run {res['run_s']:.0f} s, qRTF {res['qrtf']:.1f}, {int(res['counts'].sum()):,} spikes",
                    flush=True,
                )
                tracker.metric(f"{cond.name}.trial_qrtf", res["qrtf"], step=res["trial"])
                tracker.metric(f"{cond.name}.trial_build_s", res["build_s"], step=res["trial"])
                tracker.metric("trials_done", i, step=i)
                n_done = len(per_cond[cond.name])
                if n_done % args.figure_every == 0 or n_done == trials:
                    driven = rates[cond.name] > 0
                    condition_figures(
                        viz, cond, stacked(cond.name), t_run_ms, labels, final=n_done == trials, driven=driven
                    )
                    outcome_figures(
                        viz,
                        conditions,
                        {c.name: stacked(c.name) for c in conditions},
                        sets,
                        references,
                        ref_trial_rates,
                        t_run_ms,
                        final=i == len(jobs),
                    )
                if "events" in res:
                    viz.movie(
                        f"activity_{cond.name}",
                        res.pop("events"),
                        labels,
                        movie_ms=movie_ms,
                        slowdown=args.slowdown,
                        title=(
                            f"E1 {cond.name}, trial 0: first {movie_ms:g} ms at 1/{args.slowdown:g} speed, "
                            "neurons that spike, by superclass (driven GRNs apart)"
                        ),
                        driven=rates[cond.name] > 0,
                    )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        wall_all = time.perf_counter() - t_all

        for c in conditions:
            rs = sorted(per_cond[c.name], key=lambda r: r["trial"])
            counts = stacked(c.name)
            np.savez_compressed(
                out / f"{c.name}_counts.npz",
                counts=counts,
                neuron_id=graph.neurons["neuron_id"].to_numpy(),
                seeds=np.array([r["seed"] for r in rs]),
            )
            summ, mean_rates = summarise_condition(c, counts, t_run_ms, graph, sets, cfg.active_hz)
            mean_hz = mean_rates.to_numpy()
            summ["sign_source"] = c.sign_source
            summ["load_flywire_signs"] = SIGN_RULES[c.sign_source]
            summ["neurons_with_sign_differing_from_docs05"] = sign_diff[c.name]
            summ["stimulate_hz"] = dict(c.stimulate)
            summ["qrtf_per_trial"] = [float(r["qrtf"]) for r in rs]
            summ["build_s_per_trial"] = [float(r["build_s"]) for r in rs]
            summ["fraction_above_100hz"] = float((mean_hz > 100.0).mean())
            summ["silent_neurons"] = int((mean_hz == 0).sum())
            gr = group_rates(counts / (t_run_ms / 1000.0), labels)
            summ["rate_hz_by_superclass"] = {str(k): float(v) for k, v in gr["mean"].items()}
            if c.reference:
                cmp = compare_to_reference(
                    mean_rates,
                    references[c.reference],
                    cfg.active_hz,
                    {k: cfg.neuron_sets[k] for k in c.readout},
                )
                cmp["reference"] = c.reference
                cmp["reference_trials"] = ref_trials[c.reference]
                cmp["reference_rate_hz"] = c.reference_rate_hz
                cmp["note"] = (
                    "reference is the Shiu repository's example output (results/example, FlyWire v630), "
                    "not a value printed in the paper; descriptive only"
                )
                summ["reference_comparison"] = cmp
                tracker.metric(f"{c.name}.ref_pearson_r_active", cmp["pearson_r_active"])
            results["conditions"][c.name] = summ
            for name, ro in summ["readout"].items():
                for nid, r in zip(ro["ids"], ro["rate_hz_mean"], strict=True):
                    tracker.metric(f"{c.name}.{name}_hz", r)
                    print(f"{c.name}: {name} ({nid}) {r:.2f} Hz", flush=True)
            tracker.metric(f"{c.name}.active_neurons", summ["active_neurons"])
            tracker.metric(f"{c.name}.network_rate_hz_mean", summ["network_rate_hz_mean"])
            tracker.metric(f"{c.name}.fraction_above_100hz", summ["fraction_above_100hz"])
            print(
                f"{c.name}: {summ['active_neurons']} active neurons "
                f"({summ['active_non_stimulated']} not stimulated), "
                f"{100 * summ['fraction_above_100hz']:.3f}% above 100 Hz",
                flush=True,
            )
        results["wall_s"] = wall_all
        results["graph_load_s"] = load_s
        results["figures"] = viz.figures
        results["animations"] = viz.movies
        results["viz_errors"] = viz.errors
        res_path = out / "results.yaml"
        dump_yaml(results, res_path)
        tracker.artifact(res_path)
        print(f"results: {res_path}", flush=True)
        if viz.errors:
            print(f"{len(viz.errors)} figure or movie failure(s): {viz.errors}", flush=True)
        status_end = "FINISHED"
    finally:
        viz.close()
        tracker.end(status_end)
    return 0


if __name__ == "__main__":
    sys.exit(main())
