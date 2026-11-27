"""Structure ladder: rewire generators, validators, in-strength rescaling and the floor report
(docs/06 section 2.1; docs/04 E2). Rewires act only from VPN axons onward.

- ``source``: male-cns v1.0 with the frozen interface, the core, the rewirable edges (both tie rules) and
  the annotation-based N3c class.
- ``flywire``: the same source on FlyWire v783 (N7) with its own frozen interface.
- ``rewire``: identity (the connectome), N5, N1, N4, N4s, N3c, N3t, N3s (falls back to N3t while the
  receptive-field bins are a placeholder), N9 and compressed N9, N2; the in-strength rescaling per sign.
- ``validate``: the docs/06 section 5 invariants per rung and the change checks.
- ``blockcheck``: the most edges a swap rung's blocks let change; N3c's change check is relative to it.
- ``instance``: instances on disk under data/derived/ladder/<rung>/<id>/.
- ``floor``: effective VPN-to-DN weight and the changed share against the 30% floor.
- ``lesion``: N8, random whole-VPN-type lesions matched to a target set.
- ``n6``: the N6 projection matrix (no core).
- ``figure``, ``run``: figures and the pilots (``python -I -m flybrain.ladder.run
  [wp1|regime-19|flywire|flywire-19|rungs|n9-n3t]``).

Records: docs/decisions/wp1-ladder-pilot.md, docs/decisions/wp3-ladder-rungs.md.
"""
