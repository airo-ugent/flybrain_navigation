"""Map Shiu et al. 2024's 164 tested predictions to male-cns v1.0 through ``flywireType`` (D1 note section 4,
docs/04 E1 "Male-CNS Shiu predictions via flywireType >= 0.8"). No simulation.

    export PATH=$HOME/.local/bin:$PATH
    uv run --frozen python -I scripts/map_shiu_predictions_malecns.py

Each prediction's neuron sets (experiments/E1_engine_gate/shiu_predictions.yaml, v630 ids mapped to v783 as in
the replication) get their FlyWire cell types from the pinned FlyWire annotation table (``cell_type``); each
FlyWire type maps to the male-cns neurons whose ``flywireType`` names it (comma-separated lists split), and to
those neurons' male-cns types. A set is mapped when every neuron is typed on FlyWire and every type matches
at least one male-cns neuron; a prediction is fully mapped when every set it stimulates, silences or reads
(condition and baseline) is mapped. The rule uses type names only, never a response of any network
(docs/06 principle 6). Identical male-cns type names are listed beside it for information, not used.

``--rule name-fallback`` applies PI decision 8 of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md; a
decision, not yet the OSF registration): where no male-cns neuron's ``flywireType`` names a FlyWire type, the
male-cns neurons whose own ``type`` is the identical name match it. It also writes ``malecns_sets.csv``, the
male-cns members of each set under a side rule [design]: a FlyWire type whose neurons are all in the set
takes all its male-cns neurons, otherwise only those on the sides of the set's ids of that type (FlyWire
``side``; male-cns ``somaSide``, else ``rootSide``, which the sensory neurons carry). A type with no
male-cns neuron left on those sides leaves its set unmapped. The default rule (``flywireType``) is the
sprint 15 map (key 83bce279641cf3bb), unchanged.

Outputs: data/derived/shiu_malecns_map/<hash>/ (predictions.csv, sets.csv, types.csv, manifest.yaml,
results.yaml) and data/figures/E1_shiu_malecns/<hash>/coverage (light and dark). An existing output
directory is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather
import yaml

from flybrain.config import ShiuPredictions, canonical_json
from flybrain.connectome.flywire import ANNOTATIONS_FILE, ROOT_IDS, read_annotations
from flybrain.connectome.flywire import DEFAULT_ROOT as FLYWIRE_ROOT
from flybrain.connectome.malecns import ANNOTATIONS as MALECNS_ANNOTATIONS
from flybrain.connectome.malecns import DEFAULT_ROOT as MALECNS_ROOT
from flybrain.connectome.malecns import side_of
from flybrain.connectome.sources import MANIFESTS, manifest_hashes, sha256_file
from flybrain.provenance.run_card import REPO_ROOT, git_state
from flybrain.viz.figures import new_figure, save_themed
from flybrain.viz.style import palette, theme_context

PREDICTIONS = REPO_ROOT / "experiments" / "E1_engine_gate" / "shiu_predictions.yaml"
FW_ANN, FW_IDS = FLYWIRE_ROOT / ANNOTATIONS_FILE, FLYWIRE_ROOT / ROOT_IDS
MC_ANN = MALECNS_ROOT / MALECNS_ANNOTATIONS
DERIVED = REPO_ROOT / "data" / "derived" / "shiu_malecns_map"
FIG_EXPERIMENT = "E1_shiu_malecns"
UNTYPED = "<untyped>"
RULE = {
    "flywire_type": "FlyWire annotation table cell_type (Schlegel et al. 2024 supplement), per v783 root id",
    "malecns_match": "male-cns neurons (bodies with a superclass) whose flywireType, split on commas, names "
    "the FlyWire type",
    "set_mapped": "every id in v783, typed, and every FlyWire type matched by >= 1 male-cns neuron",
    "prediction_mapped": "every stimulated, silenced and readout set of condition and baseline mapped",
}
#: PI decision 8 of 2026-10-12: flywireType, and the identical male-cns type name where none names the type;
#: the side rule is a design choice for the gate run, not part of the decision.
RULE_NAME_FALLBACK = {
    **RULE,
    "malecns_match": RULE["malecns_match"] + "; where none does, the male-cns neurons whose type is the "
    "identical name (PI decision 8, 2026-10-12)",
    "set_mapped": RULE["set_mapped"] + ", and >= 1 male-cns neuron per type after the side rule",
    "side": "a FlyWire type whose v783 neurons are all in the set takes all its matched male-cns neurons; "
    "otherwise those on the sides of the set's ids of that type (FlyWire side; male-cns somaSide, else "
    "rootSide) [design]",
}
RULES = {"flywireType": RULE, "name-fallback": RULE_NAME_FALLBACK}
STATUS_NAME_FALLBACK = (
    "a type-name mapping under PI decision 8 of 2026-10-12 (flywireType plus identical names; a decision, "
    "not yet the OSF registration: a smoke until the registration note is filed), no simulation"
)
STATUS = (
    "a type-name mapping under the stand-ins (Shiu's signs for the replication list; the docs/04 0.8 bar not "
    "yet applicable), no simulation: not a gate decision or a registration"
)
STAND_INS = [
    "Shiu's signs for the replication (PI decision 2026-10-07); the list's [verify] items "
    "(wp1-shiu-predictions.md)",
    "the v630 to v783 id map at cosine >= 0.95 (one id rejected)",
    "the D1 chain stand-ins (Poisson 2 Hz at 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05, ties_fixed, no synapse "
    "threshold, histamine excitatory, s = 1, units off, N3c, GPU step, flyvis on cuda) do not enter this map",
]
# Prediction groups of wp1-shiu-predictions.md (Supplementary Table 10 rows), for the figure.
GROUPS = [
    ("P001", "P002", "Fig. 1c sugar, contra MN9"),
    ("P003", "P016", "Fig. 1d sugar responders"),
    ("P017", "P026", "Fig. 1f sugar, one silenced"),
    ("P027", "P132", "Fig. 2 SEZ screen"),
    ("P133", "P136", "Fig. 3 sugar + bitter/Ir94e"),
    ("P137", "P146", "Fig. 4a water responders"),
    ("P147", "P157", "Fig. 4c,d water, one silenced"),
    ("P158", "P160", "Fig. 5b JONs"),
    ("P161", "P162", "Fig. 5d-f JONs, one silenced"),
    ("P163", "P164", "Fig. 5g,h JO-CE / JO-F"),
]


# -- inputs ------------------------------------------------------------------------------------------------


def blank_to_none(s: pd.Series) -> pd.Series:
    """Object series with missing and empty strings as None."""
    s = s.astype(object)
    return s.where(s.notna() & (s != ""), None)


def names(values) -> list[str]:
    """Sorted distinct names in ';'-joined strings."""
    return sorted({x for v in values for x in v.split(";") if x})


def matched_neurons(ex: pd.DataFrame, fwt: list[str]) -> int:
    """Male-cns neurons whose flywireType is one of the FlyWire types fwt."""
    return int(ex.loc[ex["fw_type"].isin(fwt), "neuron_id"].nunique())


def flywire_sides(path: Path) -> pd.Series:
    """root_id -> FlyWire side (L, R or M; None where absent), one row per id."""
    side = read_annotations(path).drop_duplicates("root_id").set_index("root_id")["side"]
    return side.astype(object).str.lower().map({"left": "L", "right": "R", "center": "M"}).astype(object)


def flywire_types(path: Path) -> pd.Series:
    """root_id -> FlyWire cell_type (None where untyped), one row per id."""
    return blank_to_none(read_annotations(path).drop_duplicates("root_id").set_index("root_id")["cell_type"])


def malecns_neurons(path: Path) -> pd.DataFrame:
    """male-cns neurons (bodies with a superclass): neuron_id, type, side (as the loader), flywire_type."""
    cols = ["bodyId", "type", "superclass", "somaSide", "rootSide", "flywireType"]
    a = feather.read_table(path, columns=cols).to_pandas()
    a = a[a["superclass"].notna()].sort_values("bodyId", kind="stable").reset_index(drop=True)
    soma, root = blank_to_none(a["somaSide"]), blank_to_none(a["rootSide"])
    root = root.where(root.isin(["L", "R"]), None)
    return pd.DataFrame(
        {
            "neuron_id": a["bodyId"].to_numpy(np.int64),
            "type": blank_to_none(a["type"]).to_numpy(),
            "side": blank_to_none(side_of(a["somaSide"], a["rootSide"], a["superclass"])).to_numpy(),
            "flywire_type": blank_to_none(a["flywireType"]).to_numpy(),
            "side_any": soma.where(soma.notna(), root).to_numpy(),  # the side rule's side
        }
    )


# -- the mapping -------------------------------------------------------------------------------------------


def explode_flywire_types(mc: pd.DataFrame) -> pd.DataFrame:
    """One row per (male-cns neuron, FlyWire type named in its flywireType); untyped male-cns as UNTYPED."""
    m = mc[mc["flywire_type"].notna()].copy()
    m["fw_type"] = m["flywire_type"].str.split(",")
    m = m.explode("fw_type")
    m["fw_type"] = m["fw_type"].str.strip()
    m = m[m["fw_type"] != ""]
    m["type"] = m["type"].fillna(UNTYPED)
    return m.drop(columns="flywire_type").reset_index(drop=True)


def add_name_fallback(ex: pd.DataFrame, mc: pd.DataFrame, fw_types: list[str]) -> pd.DataFrame:
    """``ex`` plus, for each FlyWire type in ``fw_types`` that no male-cns ``flywireType`` names, the male-cns
    neurons whose own ``type`` is the identical name (PI decision 8); ``via`` says which rule matched."""
    ex = ex.assign(via="flywireType")
    missing = sorted(set(fw_types) - set(ex["fw_type"]))
    named = mc[mc["type"].isin(missing)].assign(fw_type=lambda d: d["type"], via="name")
    return pd.concat([ex, named[list(ex.columns)]], ignore_index=True)


def type_map(fw_types: list[str], fw_counts: pd.Series, mc: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    """Per FlyWire type: FlyWire neurons, the male-cns types and neurons matched through flywireType (per
    side), the identical-name male-cns neurons (information only), and the two ambiguity flags.

    ``one_to_many``: the FlyWire type matches several (typed) male-cns types. ``many_to_one``: a matched
    male-cns type's neurons name, in all, more than one FlyWire type in their flywireType. ``ex`` is
    ``explode_flywire_types(mc)``.
    """
    fw_per_mc = ex.groupby("type")["fw_type"].agg(lambda s: sorted(set(s)))
    name_n = mc["type"].value_counts()
    rows = []
    for t in sorted(fw_types):
        h = ex[ex["fw_type"] == t]
        mtypes = sorted(set(h["type"]))
        typed = [m for m in mtypes if m != UNTYPED]
        shared = sorted({f for m in typed for f in fw_per_mc[m]} - {t})
        side = h["side"].fillna("-").value_counts()
        rows.append(
            {
                "flywire_type": t,
                "flywire_neurons": int(fw_counts.get(t, 0)),
                "matched": bool(len(h)),
                "malecns_types": ";".join(mtypes),
                "malecns_neurons": int(h["neuron_id"].nunique()),
                "malecns_L": int(side.get("L", 0)),
                "malecns_R": int(side.get("R", 0)),
                "malecns_other_side": int(side.drop(["L", "R"], errors="ignore").sum()),
                "malecns_untyped_neurons": int(h.loc[h["type"] == UNTYPED, "neuron_id"].nunique()),
                "one_to_many": len(typed) > 1,
                "many_to_one": bool(shared),
                "malecns_types_share_with": ";".join(shared),
                "same_name_malecns_neurons": int(name_n.get(t, 0)),
                **({"matched_via": ";".join(sorted(set(h["via"])))} if "via" in ex else {}),
            }
        )
    return pd.DataFrame(rows)


def set_rows(
    sets: dict[str, list[int]], fw_type: pd.Series, v783: np.ndarray, fw_side: pd.Series | None = None
) -> pd.DataFrame:
    """One row per (set, id): in_v783, FlyWire type (and FlyWire side when ``fw_side`` is given)."""
    rows = [
        {"set": k, "root_id": int(i), "in_v783": bool(np.isin(i, v783)), "flywire_type": fw_type.get(i)}
        | ({"flywire_side": fw_side.get(i)} if fw_side is not None else {})
        for k, ids in sets.items()
        for i in ids
    ]
    return pd.DataFrame(rows)


MEMBER_COLUMNS = ["set", "neuron_id", "flywire_type", "malecns_type", "via", "side", "side_restricted"]


def side_members(neurons: pd.DataFrame, ex: pd.DataFrame, fw_counts: pd.Series) -> pd.DataFrame:
    """male-cns members of each set under the side rule (RULE_NAME_FALLBACK["side"]).

    Per FlyWire type of a set: every matched male-cns neuron when the set holds all v783 neurons of the type;
    otherwise those whose ``side_any`` is a FlyWire side of the set's ids of that type. A neuron matched
    through two FlyWire types of one set has two rows. ``ex`` carries ``via`` (``add_name_fallback``).
    """
    rows = []
    typed = neurons[neurons["in_v783"] & neurons["flywire_type"].notna()]
    for k, d in typed.groupby("set", sort=False):
        for t, dt in d.groupby("flywire_type", sort=True):
            h = ex[ex["fw_type"] == t]
            whole = len(dt) >= int(fw_counts.get(t, 0))
            if not whole:
                h = h[h["side_any"].isin(set(dt["flywire_side"].dropna()))]
            rows += [
                {"set": k, "neuron_id": int(r.neuron_id), "flywire_type": t, "malecns_type": r.type,
                 "via": r.via, "side": r.side_any, "side_restricted": not whole}
                for r in h.itertuples()
            ]  # fmt: skip
    return pd.DataFrame(rows, columns=MEMBER_COLUMNS)


def apply_side_rule(sets: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """``sets`` with the side rule's male-cns neuron count, the types it leaves empty, and ``mapped`` false
    where a type is left empty."""
    has = set(zip(members["set"], members["flywire_type"], strict=True))
    empty = [
        ";".join(t for t in r.flywire_types.split(";") if t and (r.set, t) not in has)
        for r in sets.itertuples()
    ]
    n = members.groupby("set")["neuron_id"].nunique()
    out = sets.assign(
        malecns_set_neurons=sets["set"].map(n).fillna(0).astype(int),
        side_restricted=sets["set"].map(members.groupby("set")["side_restricted"].any()).fillna(False),
        side_empty_types=empty,
    )
    out["mapped"] = out["mapped"] & (out["side_empty_types"] == "")
    return out


def set_table(neurons: pd.DataFrame, types: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    """Per neuron set: ids, ids in v783, untyped, FlyWire types, matched male-cns types and neurons, and
    whether the set is a part of its types (a lateral or single-neuron subset). male-cns neurons are counted
    once per set (all neurons of the matched types, both sides: a type-level count)."""
    t = types.set_index("flywire_type")
    rows = []
    for k, d in neurons.groupby("set", sort=False):
        present = d[d["in_v783"]]
        fwt = sorted(set(present["flywire_type"].dropna()))
        un = [x for x in fwt if not t.loc[x, "matched"]]
        mtypes = sorted({m for x in fwt for m in t.loc[x, "malecns_types"].split(";") if m})
        fw_type_n = int(sum(t.loc[x, "flywire_neurons"] for x in fwt))
        n_typed = int(present["flywire_type"].notna().sum())
        complete = len(present) == len(d) and n_typed == len(present)  # every id in v783 and typed
        rows.append(
            {
                "set": k,
                "ids": len(d),
                "ids_in_v783": len(present),
                "untyped_flywire_neurons": len(present) - n_typed,
                "flywire_types": ";".join(fwt),
                "flywire_type_neurons": fw_type_n,
                "subset_of_types": n_typed < fw_type_n,
                "unmatched_types": ";".join(un),
                "malecns_types": ";".join(mtypes),
                "malecns_neurons": matched_neurons(ex, fwt),
                "ambiguous": bool(any(t.loc[x, "one_to_many"] or t.loc[x, "many_to_one"] for x in fwt)),
                "mapped": complete and not un,
                "mapped_with_name_fallback": complete
                and all(t.loc[x, "same_name_malecns_neurons"] > 0 for x in un),
            }
        )
    return pd.DataFrame(rows)


def roles(doc: ShiuPredictions) -> dict[str, dict[str, list[str]]]:
    """Per prediction id the sets it stimulates, silences and reads (condition and baseline)."""
    conds = {c.name: c for c in doc.conditions}
    out = {}
    for q in doc.predictions:
        cs = [conds[q.condition], conds[q.baseline]]
        out[q.id] = {
            "stimulated": sorted({s for c in cs for s in c.stimulate}),
            "silenced": sorted({s for c in cs for s in c.silence}),
            "readout": sorted({q.readout, q.base_readout}),
        }
    return out


def prediction_table(
    doc: ShiuPredictions, sets: pd.DataFrame, neurons: pd.DataFrame, ex: pd.DataFrame
) -> pd.DataFrame:
    """One row per prediction: per role the sets, FlyWire types, male-cns types, neuron counts (each neuron
    once per role; male-cns at type level) and the mapped flag."""
    s = sets.set_index("set")
    set_ids = neurons[neurons["in_v783"]].groupby("set")["root_id"].agg(set)
    role_sets = roles(doc)
    rows = []
    for q in doc.predictions:
        row: dict = {"id": q.id, "condition": q.condition, "baseline": q.baseline, "expect": q.expect}
        by_role = role_sets[q.id]
        for role, set_names in by_role.items():
            sub = s.loc[set_names]
            fwt = names(sub["flywire_types"])
            row |= {
                f"{role}_sets": ";".join(set_names),
                f"{role}_flywire_types": ";".join(fwt),
                f"{role}_flywire_neurons": len({i for n in set_names for i in set_ids.get(n, ())}),
                f"{role}_malecns_types": ";".join(names(sub["malecns_types"])),
                f"{role}_malecns_neurons": matched_neurons(ex, fwt),
                f"{role}_unmatched_types": ";".join(names(sub["unmatched_types"])),
                f"{role}_mapped": bool(sub["mapped"].all()),
            }
        used = s.loc[[n for v in by_role.values() for n in v]]
        row["ambiguous"] = bool(used["ambiguous"].any())
        row["fully_mapped"] = bool(used["mapped"].all())
        row["fully_mapped_with_name_fallback"] = bool(used["mapped_with_name_fallback"].all())
        rows.append(row)
    return pd.DataFrame(rows)


def group_of(pid: str) -> str:
    """The GROUPS name of a prediction id."""
    for lo, hi, name in GROUPS:
        if lo <= pid <= hi:
            return name
    raise ValueError(f"{pid}: in no group")


def summarise(preds: pd.DataFrame, sets: pd.DataFrame, types: pd.DataFrame) -> dict:
    """The results.yaml counts: predictions, roles, groups, sets and the FlyWire types the sets use."""
    n = len(preds)
    used = types[types["flywire_type"].isin(names(sets["flywire_types"]))]
    un = used[~used["matched"]]
    by_group = {}
    for lo, hi, name in GROUPS:
        g = preds[(preds["id"] >= lo) & (preds["id"] <= hi)]
        by_group[name] = {"predictions": len(g), "fully_mapped": int(g["fully_mapped"].sum())}
    untyped = sets[sets["untyped_flywire_neurons"] > 0]
    missing = sets[sets["ids_in_v783"] < sets["ids"]]
    subset = sets[sets["subset_of_types"]]
    return {
        "predictions": n,
        "fully_mapped": int(preds["fully_mapped"].sum()),
        "share_fully_mapped": round(float(preds["fully_mapped"].mean()), 4),
        "stimulated_mapped": int(preds["stimulated_mapped"].sum()),
        "silenced_mapped": int(preds["silenced_mapped"].sum()),
        "readout_mapped": int(preds["readout_mapped"].sum()),
        "fully_mapped_with_name_fallback_information_only": int(
            preds["fully_mapped_with_name_fallback"].sum()
        ),
        "not_fully_mapped": preds.loc[~preds["fully_mapped"], "id"].tolist(),
        "fully_mapped_and_unambiguous": int((preds["fully_mapped"] & ~preds["ambiguous"]).sum()),
        "by_group": by_group,
        "neuron_sets": len(sets),
        "sets_mapped": int(sets["mapped"].sum()),
        "flywire_types": len(used),
        "flywire_types_matched": int(used["matched"].sum()),
        "unmatched_flywire_types": {
            r.flywire_type: {
                "flywire_neurons": r.flywire_neurons,
                "same_name_malecns_neurons": r.same_name_malecns_neurons,
            }
            for r in un.itertuples()
        },
        "untyped_flywire_neurons": {r.set: int(r.untyped_flywire_neurons) for r in untyped.itertuples()},
        "sets_subset_of_their_types": len(subset),
        "ids_not_in_v783": {r.set: int(r.ids - r.ids_in_v783) for r in missing.itertuples()},
        "one_to_many": {r.flywire_type: r.malecns_types for r in used[used["one_to_many"]].itertuples()},
        "many_to_one": {
            r.flywire_type: r.malecns_types_share_with for r in used[used["many_to_one"]].itertuples()
        },
    }


# -- figure ------------------------------------------------------------------------------------------------


def coverage_figure(
    preds: pd.DataFrame,
    *,
    title: str,
    note: str,
    theme: str = "light",
    mapped_label: str = "mapped via flywireType",
):
    """Per prediction group, the share fully mapped through flywireType, not mapped but every unmatched type
    has an identical male-cns name (information only, not the rule), and not mapped at all."""
    p = palette(theme)
    groups = [g[2] for g in GROUPS][::-1]
    grp = preds["id"].map(group_of)
    n = np.array([int((grp == g).sum()) for g in groups], dtype=float)
    ok, by_name = preds["fully_mapped"], preds["fully_mapped_with_name_fallback"]
    cats = [
        (mapped_label, ok),
        ("unmapped; same name on male-cns (unused)", ~ok & by_name),
        ("unmapped", ~ok & ~by_name),
    ]
    labels = [f"{g} (n = {int(k)})" for g, k in zip(groups, n, strict=True)]
    with theme_context(theme):
        fig = new_figure(theme, 9.0, 5.0)
        ax = fig.add_subplot(1, 1, 1)
        left = np.zeros(len(groups))
        for slot, (label, mask) in enumerate(cats):
            counts = np.array([int((mask & (grp == g)).sum()) for g in groups], dtype=float)
            share = 100 * counts / np.maximum(n, 1)
            ax.barh(labels, share, left=left, color=p.series[slot], edgecolor=p.surface, linewidth=2,
                    height=0.62, label=label)  # fmt: skip
            for y, (c, w, x0) in enumerate(zip(counts, share, left, strict=True)):
                if w >= 4:
                    ax.text(x0 + w / 2, y, f"{int(c)}", ha="center", va="center", color=p.ink, fontsize=8)
            left += share
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of the group's predictions (%); counts in the bars\n" + note)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=8)
        fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    return fig


# -- main --------------------------------------------------------------------------------------------------


def sources() -> dict[str, str]:
    """SHA-256 of every input file; data files are checked against data/manifests."""
    pinned = {
        **manifest_hashes(MANIFESTS / "flywire_annotations.yaml"),
        **manifest_hashes(MANIFESTS / "flywire.yaml"),
        **manifest_hashes(MANIFESTS / "male-cns.yaml"),
    }
    out = {}
    for path in (FW_ANN, FW_IDS, MC_ANN):
        h = sha256_file(path)
        if pinned.get(path.name) not in (None, h):
            raise SystemExit(f"{path}: SHA-256 {h} differs from data/manifests ({pinned[path.name]})")
        out[path.name] = h
    out[str(PREDICTIONS.relative_to(REPO_ROOT))] = sha256_file(PREDICTIONS)
    return out


def build(rule: str = "flywireType") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """The predictions, sets and types tables from the pinned inputs, and under ``name-fallback`` the
    male-cns members of each set (None under ``flywireType``)."""
    fallback = rule == "name-fallback"
    doc = ShiuPredictions.from_yaml(PREDICTIONS)
    fw_type = flywire_types(FW_ANN)
    v783 = np.unique(np.load(FW_IDS, allow_pickle=False).astype(np.int64))
    neurons = set_rows(doc.v783_neuron_sets(), fw_type, v783, flywire_sides(FW_ANN) if fallback else None)
    fw_counts = fw_type[fw_type.index.isin(v783)].value_counts()
    mc = malecns_neurons(MC_ANN)
    ex = explode_flywire_types(mc)
    fw_types = sorted(set(neurons["flywire_type"].dropna()))
    if fallback:
        ex = add_name_fallback(ex, mc, fw_types)
    types = type_map(fw_types, fw_counts, mc, ex)
    sets = set_table(neurons, types, ex)
    members = None
    if fallback:
        members = side_members(neurons, ex, fw_counts)
        sets = apply_side_rule(sets, members)
    preds = prediction_table(doc, sets, neurons, ex)
    return preds, sets, types, members


def fallback_summary(preds: pd.DataFrame, sets: pd.DataFrame, types: pd.DataFrame) -> dict:
    """Extra results.yaml counts of the name-fallback rule: the mapped set by expected outcome (its
    directional subset), the types matched by name, and what the side rule did."""
    by = preds.loc[preds["fully_mapped"], "expect"].value_counts()
    return {
        "fully_mapped_by_expect": {c: int(by.get(c, 0)) for c in ("up", "down", "none")},
        "fully_mapped_directional": int(by.get("up", 0) + by.get("down", 0)),
        "types_matched_by_name": types.loc[types["matched_via"] == "name", "flywire_type"].tolist(),
        "sets_side_restricted": int(sets["side_restricted"].sum()),
        "sets_unmapped_by_side_rule": {
            r.set: r.side_empty_types for r in sets[sets["side_empty_types"] != ""].itertuples()
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-root", type=Path, default=DERIVED, help="parent of <hash>/ (default data/derived)")
    ap.add_argument("--figure-root", type=Path, default=None, help="default data/figures")
    ap.add_argument("--rule", choices=sorted(RULES), default="flywireType",
                    help="flywireType (sprint 15) or name-fallback (PI decision 8, 2026-10-12)")  # fmt: skip
    args = ap.parse_args(argv)
    rule, fallback = RULES[args.rule], args.rule == "name-fallback"
    src = sources()
    h = hashlib.sha256(canonical_json({"rule": rule, "sources": src}).encode()).hexdigest()[:16]
    out = args.out_root / h
    if out.exists():
        print(f"{out} exists (same rule and sources): nothing written")
        return 0
    preds, sets, types, members = build(args.rule)
    res = summarise(preds, sets, types)
    tables = {"predictions": preds, "sets": sets, "types": types}
    if fallback:
        res |= fallback_summary(preds, sets, types)
        tables["malecns_sets"] = members
    out.mkdir(parents=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    how = "flywireType or identical name, side rule" if fallback else "flywireType"
    note = (
        f"Readout sets mapped in {res['readout_mapped']} of {res['predictions']}, silenced sets in "
        f"{res['silenced_mapped']}.\nType names only (no network response, docs/06 principle 6).\n"
        + (
            "PI decision 8 (2026-10-12), not yet registered: a smoke until the registration note is filed.\n"
            if fallback
            else "No simulation: a smoke under the stand-ins (Shiu's signs, the list's [verify] items),\n"
        )
        + "not a gate decision."
    )
    title = (
        f"Shiu predictions mapped to male-cns via {how}: {res['fully_mapped']} of {res['predictions']} "
        f"({res['share_fully_mapped']:.0%})"
    )
    figs = save_themed(coverage_figure, preds, title=title, note=note, experiment=FIG_EXPERIMENT, run=h,
                       name="coverage", root=args.figure_root, mapped_label=f"mapped via {how}")  # fmt: skip
    results = {
        "status": STATUS_NAME_FALLBACK if fallback else STATUS,
        "principle_6": "type names only (FlyWire and male-cns), never a response of the network",
        "stand_ins": STAND_INS,
        **res,
        "figures": [str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p) for p in figs],
    }
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False, width=120), encoding="utf-8")
    sha, dirty = git_state()
    manifest = {
        "rule": rule,
        "sources": src,
        "git": {"git_sha": sha, "git_dirty": dirty},
        "outputs": {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=120), encoding="utf-8")
    print(f"{res['fully_mapped']} of {res['predictions']} fully mapped: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
