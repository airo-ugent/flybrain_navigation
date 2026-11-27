# Test fixtures

## `malecns_v1.0_subgraph/`

A small subgraph of the male CNS connectome, release male-cns v1.0, for the unit and parity tests
(docs/06 section 1, principle 3). It holds three flat-connectome tables under their original file
names, cut down to the selected bodies and to the columns the loader reads, so
`flybrain.connectome.malecns.load_malecns(FIXTURE_DIR)` runs on it unchanged:

| File | Rows | Columns |
|---|---|---|
| `body-annotations-male-cns-v1.0-minconf-0.5.feather` | 309 | bodyId, type, instance, superclass, class, somaSide, rootSide, status |
| `body-neurotransmitters-male-cns-v1.0.feather` | 314 | body, cell_type, consensus_nt, celltype_predicted_nt |
| `connectome-weights-male-cns-v1.0-minconf-0.5.feather` | 15,582 | body_pre, body_post, weight |

**Selection (deterministic).** All neurons of the descending types DNa01 and DNa02 (4 neurons), the
300 presynaptic partner neurons with the most synapses onto them (ties by body id), and the 5
strongest presynaptic bodies annotated without a superclass plus the 5 strongest without any
annotation, which the loader must drop. Weights are every row of the `minconf-0.5` table with both
ends in that set. Loaded, the fixture is 304 neurons, 15,538 edges and 244,278 synapses.

**Provenance.** Built by `python -I -m flybrain.connectome.fixture` from the files pinned in
`data/manifests/male-cns.yaml`; `data/manifests/fixture.yaml` records the source hashes, the
selection and each fixture file's SHA-256 (check with `python3 -I scripts/verify_hashes.py
data/manifests/fixture.yaml`). A rebuild is byte-identical.

**Licence and attribution.** The data are licensed under CC-BY 4.0
(https://creativecommons.org/licenses/by/4.0/) and were modified (subset of rows and columns,
re-encoded as zstd-compressed Feather). Source: male CNS connectome v1.0, Janelia Research Campus
FlyEM and collaborators, https://male-cns.janelia.org/download/. Cite: Berg, S., Beckett, I. R.,
Costa, M., Schlegel, P., Januszewski, M., Marin, E. C., Nern, A., Preibisch, S., Qiu, W.,
Takemura, S., et al. (2026). Sexual dimorphism in the complete *Drosophila* male central nervous
system connectome. *Cell* 189(18), 5504-5526.e15. doi:10.1016/j.cell.2026.08.015.
