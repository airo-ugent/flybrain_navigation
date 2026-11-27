#!/usr/bin/env python3
"""Fetch the WP0 datasets into data/raw/<dataset>/<version>/ and write one manifest per dataset.

Sources and layout: docs/06 section 4.1; decisions: docs/decisions/wp0-data-sources.md.
Standard library only (plus curl and git on PATH). Run with `python3 -I`; downloads are untrusted
data and nothing in them is executed or imported.

Usage:
  python3 -I scripts/fetch_data.py --list [DATASET ...]    sizes from upstream, no download
  python3 -I scripts/fetch_data.py DATASET [DATASET ...]    fetch, verify, write the manifest
  python3 -I scripts/fetch_data.py --refresh DATASET        re-resolve upstream instead of the pin
Datasets: male-cns, flywire, flyvis, eyemap_T4, shiu_model, flywire_annotations, dinov2,
shiu_paper_supplement, or "all".

Idempotent: a complete file (size matches) is not downloaded again but is re-hashed; partial files
resume (curl -C -). Once a manifest exists it is the pin: the same files, URLs and commits are fetched
and any SHA-256 mismatch stops with exit code 1. Upstream checksums (GCS and Zenodo MD5, Google Drive
SHA-256) are checked where published. The manifest is written only when every file is complete.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
MANIFESTS = DATA / "manifests"
UA = {"User-Agent": "flybrain-fetch/0.1 (research data fetch; stdlib urllib)"}

GCS_BUCKET = "flyem-male-cns"
GCS_PREFIX = "v1.0/connectome-data/flat-connectome/"
ZENODO_RECORD = "10676866"
FLYVIS_REPO = "TuragaLab/flyvis"
FLYVIS_TAG = "v1.2.0"
FLYVIS_DRIVE_SOURCE = "flyvis_cli/download_pretrained_models.py"

DATASETS = (
    "male-cns",
    "flywire",
    "flyvis",
    "eyemap_T4",
    "shiu_model",
    "flywire_annotations",
    "dinov2",
    "shiu_paper_supplement",
)


class FetchError(RuntimeError):
    pass


# ---------------------------------------------------------------- helpers


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def get_text(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8")


def head_size(url: str) -> int:
    """Content-Length of url from a HEAD request."""
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def hash_file(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def curl_download(url: str, dest: Path, hide_url: bool = False) -> None:
    """Download url to dest via dest.part with resume; the URL goes through stdin when hidden."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "5", "--retry-delay", "10"]
    cmd += ["--continue-at", "-", "--output", str(part)]
    if hide_url:
        cfg = f'url = "{url}"\n'
        subprocess.run([*cmd, "--config", "-"], input=cfg, text=True, check=True)
    else:
        subprocess.run([*cmd, url], check=True)
    part.rename(dest)


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


def human(n: float) -> str:
    if n < 1000:
        return f"{n} B"
    for unit in ("KB", "MB", "GB"):
        n /= 1000
        if n < 1000:
            return f"{n:.1f} {unit}"
    return f"{n / 1000:.1f} TB"


# ---------------------------------------------------------------- manifest I/O
# Manifests are a restricted YAML: top-level "key: value" lines and one "files:" list of mappings.
# Every scalar is a JSON literal (string, int or null), which is valid YAML, so the reader is exact.

TOP_KEYS = (
    "dataset",
    "version",
    "source",
    "source_url",
    "licence",
    "licence_url",
    "commit",
    "fetched",
    "fetched_by",
    "local_dir",
    "file_count",
    "total_bytes",
    "notes",
)
FILE_KEYS = ("path", "url", "bytes", "sha256", "upstream_checksum")


def write_manifest(path: Path, meta: dict, files: list[dict]) -> None:
    lines = [
        "# Written by scripts/fetch_data.py; re-check with scripts/verify_hashes.py.",
        "# Restricted YAML: every value is a JSON literal.",
    ]
    for k in TOP_KEYS:
        if k in meta:
            lines.append(f"{k}: {json.dumps(meta[k], ensure_ascii=False)}")
    lines.append("files:")
    for f in files:
        first = True
        for k in FILE_KEYS:
            if k in f:
                lines.append(f"{'  - ' if first else '    '}{k}: {json.dumps(f[k], ensure_ascii=False)}")
                first = False
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.rename(path)


def read_manifest(path: Path) -> tuple[dict, list[dict]]:
    meta: dict = {}
    files: list[dict] = []
    in_files = False
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw == "files:":
            in_files = True
            continue
        m = re.fullmatch(r"(  - |    )?([A-Za-z_][A-Za-z0-9_]*): (.*)", raw)
        if not m:
            raise ValueError(f"{path}:{n}: unexpected line {raw!r}")
        indent, key, val = m.groups()
        value = json.loads(val)
        if not in_files:
            meta[key] = value
        elif indent == "  - ":
            files.append({key: value})
        elif indent == "    " and files:
            files[-1][key] = value
        else:
            raise ValueError(f"{path}:{n}: bad indentation")
    return meta, files


def manifest_path(dataset: str) -> Path:
    return MANIFESTS / f"{dataset}.yaml"


def load_pin(dataset: str, refresh: bool) -> tuple[dict, list[dict]] | None:
    p = manifest_path(dataset)
    if p.exists() and not refresh:
        return read_manifest(p)
    return None


# ---------------------------------------------------------------- source resolvers
# Each returns (meta, plan); plan items: path (relative to data/), url, bytes, upstream ("md5:..",
# "sha256:.." or None), hide_url (bool).


def resolve_male_cns() -> tuple[dict, list[dict]]:
    q = urllib.parse.urlencode(
        {
            "prefix": GCS_PREFIX,
            "maxResults": 1000,
            "fields": "items(name,size,md5Hash,generation),nextPageToken",
        }
    )
    d = get_json(f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o?{q}")
    if d.get("nextPageToken"):
        raise FetchError("male-cns listing is paged; extend the resolver")
    plan = []
    for it in d.get("items", []):
        name = it["name"]
        rel = name[len(GCS_PREFIX) :]
        if not rel or "/" in rel:
            continue
        if rel.startswith("syn-points"):
            continue
        md5 = base64.b64decode(it["md5Hash"]).hex() if it.get("md5Hash") else None
        plan.append(
            {
                "path": f"raw/male-cns/v1.0/{rel}",
                "url": f"https://storage.googleapis.com/{GCS_BUCKET}/{urllib.parse.quote(name)}",
                "bytes": int(it["size"]),
                "upstream_checksum": f"md5:{md5}" if md5 else None,
                "generation": it.get("generation"),
            }
        )
    meta = {
        "dataset": "male-cns",
        "version": "v1.0",
        "source": f"gs://{GCS_BUCKET}/{GCS_PREFIX} (public bucket, HTTPS)",
        "source_url": f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o?prefix={GCS_PREFIX}",
        "licence": "CC-BY-4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "notes": "flat-connectome tables only; syn-points excluded (docs/06 4.1: column mapping only).",
    }
    return meta, plan


FLYWIRE_SKIP = {"flywire_synapses_783.feather"}  # 9.5 GB synapse-level table, not used by loaders


def resolve_flywire() -> tuple[dict, list[dict]]:
    d = get_json(f"https://zenodo.org/api/records/{ZENODO_RECORD}")
    md = d["metadata"]
    plan = []
    for f in d["files"]:
        if f["key"] in FLYWIRE_SKIP:
            continue
        plan.append(
            {
                "path": f"raw/flywire/v783/{f['key']}",
                "url": f["links"]["self"],
                "bytes": int(f["size"]),
                "upstream_checksum": f["checksum"],
            }
        )
    meta = {
        "dataset": "flywire",
        "version": "v783",
        "source": f"Zenodo record {ZENODO_RECORD}, doi:{d.get('doi')}, version {md.get('version')}, "
        f"published {md.get('publication_date')}",
        "source_url": f"https://zenodo.org/records/{ZENODO_RECORD}",
        "licence": "CC-BY-4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "notes": "flywire_synapses_783.feather (9.5 GB, synapse level) excluded. The record holds "
        "connections, root ids and neuropil counts only; neuron annotations and "
        "classification are not in it (see docs/decisions/wp0-data-sources.md).",
    }
    return meta, plan


def _flyvis_drive_ids(commit: str) -> tuple[str, str]:
    """Folder id and the public API key that flyvis itself ships, read from its pinned source."""
    src = get_text(f"https://raw.githubusercontent.com/{FLYVIS_REPO}/{commit}/{FLYVIS_DRIVE_SOURCE}")
    folder = re.search(r'folder_id = "([^"]+)"', src)
    key = re.search(r'api_key = "([^"]+)"', src)
    if not (folder and key):
        raise FetchError("flyvis download source changed; inspect it by hand")
    return folder.group(1), key.group(1)


def _git_ref_commit(repo: str, ref: str) -> str:
    """Commit for ref; for an annotated tag, the peeled commit (the ^{} line)."""
    lines = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repo}", ref, f"{ref}^{{}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    if not lines:
        raise FetchError(f"{repo}: ref {ref} not found")
    peeled = [ln.split()[0] for ln in lines if ln.endswith("^{}")]
    return peeled[0] if peeled else lines[0].split()[0]


def resolve_flyvis() -> tuple[dict, list[dict]]:
    commit = _git_ref_commit(FLYVIS_REPO, f"refs/tags/{FLYVIS_TAG}")
    folder, key = _flyvis_drive_ids(commit)
    q = urllib.parse.urlencode(
        {
            "q": f"'{folder}' in parents",
            "fields": "files(id,name,size,sha256Checksum,modifiedTime)",
            "key": key,
        }
    )
    d = get_json(f"https://www.googleapis.com/drive/v3/files?{q}")
    plan = []
    for f in sorted(d.get("files", []), key=lambda x: x["name"]):
        plan.append(
            {
                "path": f"raw/flyvis/{FLYVIS_TAG}/{f['name']}",
                "url": f"https://www.googleapis.com/drive/v3/files/{f['id']}?alt=media",
                "bytes": int(f["size"]),
                "upstream_checksum": f"sha256:{f['sha256Checksum']}" if f.get("sha256Checksum") else None,
                "drive_key": key,
            }
        )
    meta = {
        "dataset": "flyvis",
        "version": FLYVIS_TAG,
        "commit": commit,
        "source": f"github.com/{FLYVIS_REPO} tag {FLYVIS_TAG}; pretrained ensemble on Google Drive "
        f"folder {folder}, the route of {FLYVIS_DRIVE_SOURCE} (Drive API v3, the API key "
        "shipped in that file is read at fetch time and not stored here)",
        "source_url": f"https://drive.google.com/drive/folders/{folder}",
        "licence": "MIT",
        "licence_url": f"https://github.com/{FLYVIS_REPO}/blob/{commit}/license",
        "notes": "Archives kept as fetched (not unpacked); results_pretrained_models.zip holds the "
        "pretrained ensembles. Upstream SHA-256 also hard-coded in the flyvis source.",
    }
    return meta, plan


GIT_REPOS = {
    "eyemap_T4": (
        "reiserlab/eyemap_T4",
        "GPL-3.0",
        "GPL-3.0: fetched at run time, nothing derived from it is committed (docs/06).",
    ),
    "shiu_model": (
        "philshiu/Drosophila_brain_model",
        "MIT",
        "E1 engine check reference code (docs/04 E1). Not imported or executed by fetch.",
    ),
}


def fetch_git(dataset: str, refresh: bool) -> int:
    repo, licence, notes = GIT_REPOS[dataset]
    pin = load_pin(dataset, refresh)
    commit = pin[0]["commit"] if pin else _git_ref_commit(repo, "HEAD")
    rel_dir = f"raw/{dataset}/{commit}"
    target = DATA / rel_dir
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    safe = ["-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never", "-c", "core.fsmonitor=false"]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *safe, *args], stdout=subprocess.PIPE, text=True, check=True, env=env
        ).stdout

    if not (target / ".git").exists():
        log(f"{dataset}: cloning {repo} at {commit}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        if tmp.exists():
            subprocess.run(["rm", "-rf", str(tmp)], check=True)
        git("clone", "--quiet", "--no-checkout", f"https://github.com/{repo}.git", str(tmp))
        git("-C", str(tmp), "checkout", "--quiet", "--detach", commit)
        tmp.rename(target)
    head = git("-C", str(target), "rev-parse", "HEAD").strip()
    if head != commit:
        raise FetchError(f"{dataset}: checkout at {head}, expected {commit}")
    files = []
    for name in sorted(t for t in git("-C", str(target), "ls-files", "-z").split("\0") if t):
        p = target / name
        if p.is_symlink() or not p.is_file():
            files.append({"path": f"{rel_dir}/{name}", "bytes": 0, "sha256": None,
                          "upstream_checksum": "symlink or non-file, not hashed"})  # fmt: skip
            continue
        sha, _ = hash_file(p)
        files.append({"path": f"{rel_dir}/{name}", "bytes": p.stat().st_size, "sha256": sha})
    if pin:
        old = {f["path"]: f.get("sha256") for f in pin[1]}
        bad = [f["path"] for f in files if old.get(f["path"]) != f.get("sha256")]
        if bad or len(old) != len(files):
            raise FetchError(f"{dataset}: {len(bad)} files differ from the manifest, e.g. {bad[:3]}")
        log(f"{dataset}: {len(files)} files match the manifest")
        return 0
    meta = {
        "dataset": dataset,
        "version": commit,
        "source": f"github.com/{repo} (HEAD of default branch at fetch time)",
        "source_url": f"https://github.com/{repo}/tree/{commit}",
        "licence": licence,
        "licence_url": f"https://github.com/{repo}/blob/{commit}/LICENSE",
        "commit": commit,
        "notes": notes,
    }
    finish_manifest(dataset, meta, files)
    return 0


ANNOTATIONS_REPO = "flyconnectome/flywire_annotations"
ANNOTATIONS_FILE = "supplemental_files/Supplemental_file1_neuron_annotations.tsv"


def resolve_flywire_annotations(commit: str | None = None) -> tuple[dict, list[dict]]:
    """Schlegel et al. 2024 neuron annotation table at a commit (the pin, else the current main)."""
    commit = commit or _git_ref_commit(ANNOTATIONS_REPO, "refs/heads/main")
    info = get_json(
        f"https://api.github.com/repos/{ANNOTATIONS_REPO}/contents/{ANNOTATIONS_FILE}?ref={commit}"
    )
    name = Path(ANNOTATIONS_FILE).name
    plan = [
        {
            "path": f"raw/flywire_annotations/{commit}/{name}",
            "url": f"https://raw.githubusercontent.com/{ANNOTATIONS_REPO}/{commit}/{ANNOTATIONS_FILE}",
            "bytes": int(info["size"]),
            "upstream_checksum": None,
        }
    ]
    meta = {
        "dataset": "flywire_annotations",
        "version": commit,
        "source": f"github.com/{ANNOTATIONS_REPO} (main at fetch time), Schlegel et al. 2024 supplement 1",
        "source_url": f"https://github.com/{ANNOTATIONS_REPO}/tree/{commit}",
        "licence": "NONE-DECLARED (no LICENSE file at this commit; GitHub reports no licence)",
        "licence_url": f"https://github.com/{ANNOTATIONS_REPO}/blob/{commit}/README.md",
        "commit": commit,
        "notes": "The README asks for citation of Schlegel 2024 and Dorkenwald 2024. Licence is a PI "
        "decision (docs/decisions/wp0-data-sources.md). Loader copy: data/raw/flywire/v783/.",
    }
    return meta, plan


DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"  # the repository's LICENSE and README read here
DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


def resolve_dinov2() -> tuple[dict, list[dict]]:
    """DINOv2 ViT-S/14 (LVD-142M) backbone weights from the official URL, and the licence file."""
    lic = get_json(f"https://api.github.com/repos/{DINOV2_REPO}/contents/LICENSE?ref={DINOV2_COMMIT}")
    plan = [
        {
            "path": "raw/dinov2/vits14/dinov2_vits14_pretrain.pth",
            "url": DINOV2_URL,
            "bytes": head_size(DINOV2_URL),
            "upstream_checksum": None,
        },
        {
            "path": "raw/dinov2/vits14/LICENSE",
            "url": f"https://raw.githubusercontent.com/{DINOV2_REPO}/{DINOV2_COMMIT}/LICENSE",
            "bytes": int(lic["size"]),
            "upstream_checksum": None,
        },
    ]
    meta = {
        "dataset": "dinov2",
        "version": "vits14-LVD142M",
        "source": f"{DINOV2_URL} (the URL of dinov2/hub/backbones.py in github.com/{DINOV2_REPO})",
        "source_url": f"https://github.com/{DINOV2_REPO}/tree/{DINOV2_COMMIT}",
        "licence": "Apache-2.0",
        "licence_url": f"https://github.com/{DINOV2_REPO}/blob/{DINOV2_COMMIT}/README.md#license",
        "commit": DINOV2_COMMIT,
        "notes": "README at the commit: 'DINOv2 code and model weights are released under the Apache "
        "License 2.0'. The XRay-DINO and Cell-DINO weights in the same repository carry other licences and "
        "are not fetched. No upstream checksum is published; the SHA-256 here is the pin. A state dict "
        "saved by torch: load with torch.load(weights_only=True) only.",
    }
    return meta, plan


SHIU_DOI = "10.1038/s41586-024-07763-9"
SHIU_SUPPLEMENT_URL = (
    "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-024-07763-9/"
    "MediaObjects/41586_2024_7763_MOESM2_ESM.xlsx"
)


def resolve_shiu_paper_supplement() -> tuple[dict, list[dict]]:
    """Shiu et al. 2024 (Nature) Supplementary Tables 1-12 (XLSX) from the publisher."""
    plan = [
        {
            "path": "raw/shiu_paper_supplement/41586_2024_7763_MOESM2_ESM.xlsx",
            "url": SHIU_SUPPLEMENT_URL,
            "bytes": head_size(SHIU_SUPPLEMENT_URL),
            "upstream_checksum": None,  # the publisher gives none; the manifest's sha256 is the pin
        }
    ]
    meta = {
        "dataset": "shiu_paper_supplement",
        "version": "MOESM2",
        "source": f"Shiu et al. 2024, Nature 634:210-219, doi:{SHIU_DOI}, Supplementary Tables (XLSX)",
        "source_url": "https://www.nature.com/articles/s41586-024-07763-9#MOESM2",
        "licence": "CC-BY-4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "notes": "Supplementary Table 9 and 10: the 164 experimentally tested predictions (E1 'fraction "
        "reproduced'); curated into experiments/E1_engine_gate/shiu_predictions.yaml. Data only; read "
        "the XML with the standard library, no macros, nothing executed.",
    }
    return meta, plan


RESOLVERS = {
    "male-cns": resolve_male_cns,
    "flywire": resolve_flywire,
    "flyvis": resolve_flyvis,
    "flywire_annotations": resolve_flywire_annotations,
    "dinov2": resolve_dinov2,
    "shiu_paper_supplement": resolve_shiu_paper_supplement,
}


# ---------------------------------------------------------------- file fetch


def fetch_files(dataset: str, refresh: bool) -> int:
    pin = load_pin(dataset, refresh)
    pinned_commit = {"commit": pin[0]["commit"]} if pin and dataset == "flywire_annotations" else {}
    meta, plan = RESOLVERS[dataset](**pinned_commit)
    if pin:
        pinned = {f["path"]: f for f in pin[1]}
        live = {p["path"] for p in plan}
        missing = set(pinned) - live
        if missing:
            raise FetchError(f"{dataset}: pinned files no longer upstream: {sorted(missing)}")
        plan = [p for p in plan if p["path"] in pinned]
        for p in plan:
            if p["bytes"] != pinned[p["path"]]["bytes"]:
                raise FetchError(f"{dataset}: upstream size of {p['path']} changed since the manifest")
        meta = {
            k: v for k, v in pin[0].items() if k not in ("fetched", "fetched_by", "total_bytes", "file_count")
        }
    total = sum(p["bytes"] for p in plan)
    log(f"{dataset}: {len(plan)} files, {human(total)}")
    files = []
    for p in plan:
        dest = DATA / p["path"]
        if dest.exists() and dest.stat().st_size == p["bytes"]:
            log(f"  present  {p['path']}")
        else:
            if dest.exists():
                log(f"  size mismatch, refetching {p['path']}")
                dest.unlink()
            log(f"  fetching {p['path']} ({human(p['bytes'])})")
            url = p["url"]
            if "drive_key" in p:
                url = f"{url}&key={p['drive_key']}"
            curl_download(url, dest, hide_url="drive_key" in p)
        size = dest.stat().st_size
        if size != p["bytes"]:
            raise FetchError(f"{p['path']}: {size} bytes, expected {p['bytes']}")
        sha, md5 = hash_file(dest)
        up = p.get("upstream_checksum")
        if up:
            algo, val = up.split(":", 1)
            got = md5 if algo == "md5" else sha if algo == "sha256" else None
            if got is None:
                raise FetchError(f"{p['path']}: unknown upstream checksum {up}")
            if got != val:
                dest.rename(dest.with_name(dest.name + ".bad"))
                raise FetchError(f"{p['path']}: upstream {algo} mismatch ({got} != {val}); moved to .bad")
        if pin and pinned[p["path"]]["sha256"] != sha:
            raise FetchError(f"{p['path']}: SHA-256 {sha} differs from the manifest")
        log(f"  ok       {p['path']} sha256={sha[:16]}... upstream={'ok' if up else 'none published'}")
        files.append(
            {"path": p["path"], "url": p["url"], "bytes": size, "sha256": sha, "upstream_checksum": up}
        )
    if pin:
        log(f"{dataset}: all {len(files)} files match the manifest {manifest_path(dataset).name}")
        return 0
    finish_manifest(dataset, meta, files)
    return 0


def finish_manifest(dataset: str, meta: dict, files: list[dict]) -> None:
    meta = dict(meta)
    meta["fetched"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    meta["fetched_by"] = f"scripts/fetch_data.py on {os.uname().nodename}"
    meta["local_dir"] = (
        str(Path(files[0]["path"]).parent) if dataset not in GIT_REPOS else f"raw/{dataset}/{meta['commit']}"
    )
    meta["file_count"] = len(files)
    meta["total_bytes"] = sum(f["bytes"] for f in files)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    write_manifest(manifest_path(dataset), meta, files)
    log(
        f"{dataset}: wrote {manifest_path(dataset).relative_to(REPO)} ({len(files)} files, "
        f"{human(meta['total_bytes'])})"
    )


def list_sizes(datasets: list[str]) -> None:
    for ds in datasets:
        if ds in GIT_REPOS:
            repo = GIT_REPOS[ds][0]
            kb = get_json(f"https://api.github.com/repos/{repo}").get("size", 0)
            print(
                f"{ds}: git {repo} HEAD {_git_ref_commit(repo, 'HEAD')}, repo size about {human(kb * 1000)}"
            )
            continue
        meta, plan = RESOLVERS[ds]()
        print(f"{ds} {meta['version']}: {len(plan)} files, {human(sum(p['bytes'] for p in plan))}")
        for p in plan:
            print(f"  {human(p['bytes']):>10}  {p['path']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help=f"{', '.join(DATASETS)} or all")
    ap.add_argument("--list", action="store_true", help="print upstream sizes and exit")
    ap.add_argument("--refresh", action="store_true", help="ignore an existing manifest pin")
    a = ap.parse_args()
    ds = list(DATASETS) if a.datasets == ["all"] else a.datasets
    unknown = [d for d in ds if d not in DATASETS]
    if unknown:
        ap.error(f"unknown dataset(s): {unknown}")
    if a.list:
        list_sizes(ds)
        return 0
    rc = 0
    for d in ds:
        try:
            (fetch_git if d in GIT_REPOS else fetch_files)(d, a.refresh)
        except (FetchError, subprocess.CalledProcessError, OSError, ValueError) as e:
            log(f"{d}: FAILED: {e}")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
