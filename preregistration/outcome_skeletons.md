# Outcome skeletons per confirmatory rung

Skeleton, nothing registered (sprint 11). Wording from docs/04 1.2 and E3 ("H1 decision", "Reported with
every H1 result") and docs/01 section 11, with docs/01's [rung] filled per table; square brackets are slots.
The type-level rung stands in as **N3c** (changed share 0.823, its own change check failed at 0.677;
sprint 5); if the PI names no type-level rung, H1's family is N1 alone and "confirmed" is ruled out.

## The five classes (docs/04 1.2), exclusive, exhaustive, in order of precedence

| # | Class | Rule (docs/04 1.2) |
|---|---|---|
| 1 | above | Holm-adjusted p <= 0.05 and D >= Δ |
| 2 | significant, below the SESOI | Holm-adjusted p <= 0.05 and D < Δ |
| 3 | equivalent | the 90% interval of D (bootstrap over held-out scene blocks and instances) within ±Δ |
| 4 | inferior | that interval entirely below −Δ, or a descriptive lower-tail rank p <= 0.05; N4 (no added shortcuts) is the registered diagnostic |
| 5 | unresolved | everything else, including a rung at the reliability cap that fits no class 1 to 4, and a goal-confounded rung (1.9 item 7b) |

D = s_0 − median(s_k); Holm over N1 and the type-level rung, per open-loop arm. A rung's class is the class
both open-loop arms reach (simulated replay, E3; real replay, E4), else unresolved with both arm classes
reported.

## H1, rung N1 (degree-preserving)

| Class | Abstract clause (docs/01 section 11) |
|---|---|
| above | with the type-level rung also above: the confirmed sentence below; with the type-level rung not above: "The frozen male-CNS core exceeds degree-level structure, not type-level: its descending-neuron pool retains more information about obstacle-attributable commands than degree-preserving nulls, while [type-level rung] nulls [class clause] [streams]." |
| significant, below the SESOI | "The connectome exceeds degree-preserving nulls by less than the pre-registered SESOI [streams]." |
| equivalent | "Exact male-CNS wiring retains no more information about obstacle-attributable commands under camera loss and shifted lighting than degree-preserving nulls, which match it within the pre-registered SESOI [streams] [and on FlyWire]." |
| inferior | "Exact male-CNS wiring retains less information about obstacle-attributable commands under camera loss and shifted lighting than degree-preserving nulls [streams]; the path-length-preserving N4 [removes / does not remove] the gap, so added sensory-to-DN shortcuts [explain / do not explain] it." |
| unresolved | "The connectome lies at the [P]th percentile of N1 and [type-level rung] and at [position] on the axis from a matched random reservoir to the front end alone, beside rung medians at [positions]; effects beyond the SESOI in either direction cannot be excluded." |

## H1, type-level rung (stand-in N3c, coarse class)

| Class | Abstract clause (docs/01 section 11) |
|---|---|
| above | with N1 above: the confirmed sentence below (if the closed-loop criterion holds against both) |
| significant, below the SESOI | "The connectome exceeds [type-level rung] nulls by less than the pre-registered SESOI [streams]." |
| equivalent | "Exact male-CNS wiring retains no more information about obstacle-attributable commands under camera loss and shifted lighting than [type-level rung] nulls, which match it within the pre-registered SESOI [streams] [and on FlyWire][; a type-averaged canonical circuit matches it at [ratio] of the inference cost][, as a lossless compression for deployment]." With the changed share beside it (docs/04 E2). |
| inferior | "Exact male-CNS wiring retains less information about obstacle-attributable commands under camera loss and shifted lighting than [type-level rung] nulls [streams]; the path-length-preserving N4 [removes / does not remove] the gap, so added sensory-to-DN shortcuts [explain / do not explain] it." |
| unresolved | as for N1 (one sentence covers both rungs); "goal-confounded" adds the reason (leak check (b) failed twice). |

## H1 decision and the sentences that sit on top of the per-rung vector

- **Confirmed** (docs/04 E3): both rungs above and the closed-loop criterion (connectome above each rung's
  80th percentile, K = 49) holds against both: "Under camera loss and shifted lighting, the
  descending-neuron pool of a frozen male-CNS core retains more information about obstacle-attributable
  commands after refit than degree-preserving and [type-level rung] nulls [streams]; the difference points
  the same way in closed loop [and on FlyWire], and the ladder closes [G]% of the gap to a matched random
  reservoir by [rung]."
- An above rung whose closed-loop criterion fails is "above on replay only".
- "retains more" only if dI_N6 = I_0 − I(N6) exceeds Δ; otherwise "loses less of the front end's
  information" (confirmed sentence) or "the core transmits front-end information with rung-dependent loss".
- "[and on FlyWire]" only if FlyWire passes its own gates (a) to (d) and reaches the same class against the
  same rungs (docs/04 E4).
- "navigation" stays in the title only if the closed-loop criterion holds and the proxy-validity
  correlation is at least 0.5; on a proxy failure claims are scoped to DN-pool information.
- G_r is reported only when I_0 − median_N5 exceeds Δ; the N5-to-N6 axis in every branch.
- Every skeleton ends with the robotics sentence: "Without refit, under held-out camera loss in
  closed-loop simulation, pSPL drops by [a] for the connectome, [b] for the front end alone, [c] for a
  trained GRU and [d] for [best reference substrate]; Nav2, which keeps its lidar, drops by [e]."
- [streams] reads "in simulated replay and in real replay, with camera loss applied to recorded streams in
  static clutter".
- No H1 skeleton carries a lesion clause unless the regression's routes are lesioned and re-ranked.

## H2 (E6-A), confirmatory only if the D2 entry rule passes

| Rung | Test | Classes |
|---|---|---|
| N1 | superiority, Holm over N1 and N4s, mid-ranks, both arms | the five classes with Δ_2 |
| N4s | superiority, as N1 | the five classes with Δ_2 |
| N3s | equivalence within ±Δ_2, only if >= 30% of the RE2-to-DN effective weight changes | equivalent reads "which partner a neuron has within a multi-neuron type and receptive-field bin does not matter", with the changed share beside it |

H2 is confirmed if both superiority tests pass in both arms (simulated alone if the real arm is descoped
before Stage 1, and the paper says so); "fusion" requires F > 0 ranked above both rungs. If the entry
rule fails, H2 is exploratory before Stage 1.
