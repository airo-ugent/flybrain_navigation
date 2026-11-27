# Report to the PI

Updated 2026-10-26, 16:17 (Monday's evening refresh): since Thursday 11:47 nothing has changed; the card is idle by
rule and the drive question and the note's other open items wait on the dashboard. Thursday's sections follow,
newest first, each checked when written; then Tuesday's and Monday's. I refresh this at every sprint close and
each evening, and the dashboard above it carries the same state as badges, figures and numbers. Everything
here is a smoke or pilot under settings that are your decisions but not yet the registration; nothing is a
result, and I say "I" for the orchestrator and its agents.

## Thursday, 2026-10-22, 11:47: the registration note draft is ready for your reading

The note (docs/decisions/registration-note-draft.md, 725 lines, Fable-reviewed with two majors and eight
minors fixed) is rewritten around the null, as your decision 63 asked. It carries the D1 part as decided at
both drives, a dated amendment paragraph for decision 58 with the sub-threshold definition, the three
reasons it is a plan change and the two drive options written out (A: decision 20's point with the plan's
own drive form, the one point passing the regime criterion as written at 19 per rung; B: decision 62's point,
which fails it by one N1 instance and needs the amendment), the K = 5 pilots at both drives as the pilot
data with the entry rule (only T4.2 enters, on I minus I_ego), the smallest effect of interest by the plan's
rule (at the 0.01 floor at both drives: the pilot medians give 0.0048 at A and 0.0016 at B), the power
(K = 19 is estimation only; at K = 99 the pilot z values put N3c's power under 0.01 at A and under 0.25 at
B, and N1 above at face value), the outcome class the pilots forecast (N3c unresolved; N1 above or
unresolved under the nuisance terms), the two connectivity answers as the diagnosis with their caveats, the
nuisance terms, and the list of the 43 sentences it replaced and the review's ten fixes. One thing the writer found that nobody had
asked: under drive B, N1 has 2 of 19 instances out of the regime band, 10.5%, just over the plan's 10%
line above which a rung differs in regime rather than routing.

Seven questions are written out in the draft's section 7; they sit on the dashboard, and I
do not block on them. The first decides the rest: the drive for the registration, A, B, or both recorded
and chosen by the regime criterion. My recommendation is A, with B kept in the note as the sensitivity
drive and the amendment as a declared change. Nothing runs on the card before your answer.

## Thursday, 2026-10-22, 11:28: the readout on the reached columns closes the question as far as the data go

The check ran in 8 minutes on the CPU (the new section of wp3-dn-reach-connectivity.md, figure
data/figures/wp3-dn-reach/dn_reach_readout.png). Restricting the ridge readout to the descending neurons the
scene reaches raises raw I on the connectome and N3c by 0.05 to 0.06 when a drive is on, but only back to
the drive-off level: at the old point the connectome goes from −0.022 on all 1,316 columns to +0.039 on
its 170 reached columns and N3c from −0.020 to +0.037 on 224, against +0.202 for the front end alone; at
the sub-threshold point from −0.057 to −0.009 and from −0.064 to −0.013. On the plan's λ grid about half of
that gain is less overfitting of the forward speed, the rest is turn rate. I minus I_ego does not rise
with the restriction (it stays within −0.020 to +0.007 of its value on all columns), an equal number of
random unreached columns gives about zero, and N5 and N1 carry nothing on any set (their reached sets
score at the intercept). So, with the record's caveats (twelve rooms, one instance per rung, a linear
readout, g_fe 0.05 only, no jitter reference for the reach measure, the reached set chosen with the
held-out rooms in view), the reached DNs carry little of the avoidance component (a few hundredths of
I minus I_ego on the connectome and N3c, nothing on N5 and N1) and the unreached ones carry none: the data
favour "the reached DNs' activity carries little of the component" over "the readout over all columns
cannot extract it", and the connectome is not set apart from N3c. Put with the morning's two answers, on
my reading: the null is not a reach deficit of the connectome and not a readout-width artefact; on this
readout path the cores pass to the DNs little of what the front end holds, and the connectome and the
type-level null wiring pass the same little.

The registration note around the null is drafted next (your decision 63), with both answers and the dated
amendment for decision 58 inside it, Fable-reviewed, for your reading.

## Thursday, 2026-10-22, 10:35: the connectivity test is in, with two answers

Sprint 32 ran in about 45 minutes on the CPU from the stored states (record wp3-dn-reach-connectivity.md, figure
data/figures/wp3-dn-reach/dn_reach.png). First answer: which descending neurons the scene reaches is set by
the wiring. The strongly reached set is nested across gain (96 to 100% of the smaller set lies inside the
larger, in every role and at both drives), shared 89 to 100% between drive off and the 1 Hz kick at equal
gain and 80 to 94% between the sub-threshold point and the others, and in every role at every point the
reached DNs are the ones with the strongest one- to three-synapse input from the visual projection
neurons (the area under the curve of distance as a predictor of reach is 0.82 to 0.94; the reached DNs'
two-synapse weight from the VPNs is 15 to 26 times the rest's in the connectome and N3c). Second answer: the wiring does not explain
the null. The connectome's reached set is neither larger nor nearer than the rungs' (170 DNs at the old
point against N3c's 224; 158 at the sub-threshold point against N3c's 226 and N1's 197; its DN pool is the
furthest from the VPNs of the four graphs), and reached sets of 32 to 497 DNs give raw I from −0.154 to
+0.069, the largest set still −0.032. So the null is not a reach deficit of the connectome, and on the
record's reading it sits between reach and readout: either the reached DNs do not carry the avoidance
component, or the ridge readout over all 1,316 columns, 82 to 98% of which are not strongly reached at
g_fe 0.05, cannot extract it from twelve rooms. The record names the one CPU check that separates the two,
a readout restricted to the reached columns; I run it now with a random-column control (sprint 32b) and
its answer goes into the registration note. Caveats carried: the reach measure has no jitter reference;
six of the seven points fail the regime criterion; one instance per rung.

## Thursday morning, 2026-10-22: decision 63, a lost day and a half, and sprint 32

You chose the connectivity test first. Sprint 32 runs it on the CPU since 09:50, from the states already
stored (no card time): for the connectome and the rung instances on the twelve grid rooms, the set of
descending neurons the scene reaches at every drive and gain we have states for (the drive-off points at
g_fe 0.05, 0.1 and 0.2, the old point, the g_fe 0.1 and 0.2 points with the drive on, and the sub-threshold
point), whether those sets are nested as the gain rises, how reach follows the graph distance from the
visual projection neurons (shortest weighted path, and the summed two- and three-synapse weight), and how
the connectome's reached set compares with the rungs' in size and nearness. It gives a record and a figure
this afternoon; the registration note around the null follows with what the test says.

The K = 5 record at the sub-threshold point landed on Tuesday after the midday report
(wp3-t1-pilot-k5-subthreshold.md). Two things in it beyond Tuesday's table: under the wide per-output λ grid
you asked to see beside the plan's (decision 60) the fall on the connectome and N3c stays and sits in the
turn rate, and on that grid the median instance's nominal I − I_ego is below zero, so T4.2 would not enter
there; and the drive alone brings 88% of DNs to 1 Hz, so the higher DN rates at this drive are not scene
drive. The record also asks, before any K = 19 run, which drive it would use and for a small change to the
pilot so it writes and drops each instance's states instead of holding them (the night's memory kill);
both sit on the dashboard as pending, to decide after the test.

One thing I did wrong: the midday question of Tuesday went through the blocking prompt at 12:50 and was
answered this morning; the loop waited on it, and nothing of ours ran for a day and a half. The same
happened over the weekend of 17 to 19 October. The rule I now follow: a question goes on the dashboard with
my recommendation; the blocking prompt is used only when you are known to be present, and never with work
left unlaunched that does not depend on the answer.

## Tuesday midday, 2026-10-20: the five-arm table at the sub-threshold point is in, and it repeats the null

The K = 5 pilot at kick 0.5 × 20 Hz finished at 12:11: the connectome against five instances each of N5, N1
and N3c, with the front end alone (N6), on the sixteen T1 rooms, nominal and under the camera losses T4.1 to
T4.3 with the ego re-renders. Beside the same pilot at the old drive:

| Role (median of five where a rung) | Raw I nominal, new / old | I − I_ego nominal, new / old | I − I_ego T4.2, new / old |
|---|---|---|---|
| Connectome | −0.014 / +0.021 | +0.060 / +0.067 | +0.032 / +0.032 |
| N3c | −0.020 / +0.012 | +0.063 / +0.086 | +0.012 / +0.038 |
| N5 | −0.113 / −0.112 | +0.017 / +0.029 | +0.005 / +0.014 |
| N1 | −0.103 / −0.095 | +0.018 / +0.028 | +0.004 / +0.014 |
| N6 (front end alone) | +0.222 / +0.222 | +0.074 / +0.074 | +0.051 / +0.051 |

The picture is the old point's, one to four hundredths lower. Raw I is negative for every core on every
condition (worse than predicting the mean) while the front end alone keeps 0.22. On I minus I_ego the
connectome ranks first of six against the N5 and N1 instances in every condition, as before, and sits
among the N3c instances (0.049 to 0.070); under the three-camera loss every core is within 0.011 of zero.
The descending neurons fire more at this drive (the share above 1 Hz rose from 0.57 to 0.64 on the
connectome and from 0.65 to 0.89 on N5) and the readout takes no more from them. The device parity check
passes and the teacher's pooled noise ceiling is 0.97. On the decided statistic (I − I_ego, decision
23) only the two-camera loss T4.2 enters, as at the old point: the front end alone drops 30% and every
core median drops more than 10% while staying above zero; T4.1 and T4.3 do not enter, and on raw I nothing
enters, since every core is below zero. The record (wp3-t1-pilot-k5-subthreshold.md) with the full tables
and the figure is being written.

The night cost more than the run: the pilot was killed once by the memory cap I had set (96 GB; the
process holds every instance's states until its readout, about 14 GB per freshly computed instance), and
twice by a CUDA out-of-memory on the card when its spike buffer grew beside another user's 75 GB job; the
last was a real defect in the pilot, fixed in five lines (the overflowed engine is freed before the larger
one is built), and every restart resumed from the stored blocks, losing at most the room in progress. Seven
starts (the three kills and three stops of mine, to raise the cap, add a memory watchdog and take the fix),
5.1 hours of stage time in the last, about 40 GB on the drive.

What it means, on my reading: with five instances per rung and sixteen rooms, the sub-threshold drive
gives the same null as Shiu's kick, and the reach diagnostic of yesterday's record says why: the visual
path drives a strong signal into the same 12 to 17% of descending neurons (the connectome and N3c; N5
fewer) at the three drives tried at this gain, and the readout sees mostly silence or background. The
connectivity comparison has no resolving power on the current readout path at either drive.

## Question for you (Tuesday midday; answered Thursday 09:40: the connectivity test first, decision 63)

The path from here, now that the null stands at K = 5 at both drives:
1. Write the registration note around this null as the plan's D2 outcome at the decided point, with the
   smallest effect of interest and the power taken from the K = 5 data.
2. First the CPU connectivity test the grid record proposes (is the set of DNs the scene reaches nested
   across gains; do the unreached DNs sit further from the VPNs in the graph), about a day of CPU and an
   agent, so the note can say whether the null is a property of the wiring or of the readout path.
3. The plan amendment for decision 58 first, then 1 or 2.
My recommendation: 2, then 1; no more card time until the test has spoken. (Answered: 2.)

## Yesterday in one paragraph (2026-10-19, evening)

You asked this morning whether the work had drifted into over-engineering and restated the aim: the
influence of connectivity, the male CNS against N3c, N1, N5 and N6. The day was spent on the one thing that
stood between that comparison and a meaningful number: a drive under which the spiking cores carry
anything at all. Sprint 31 put your sub-threshold background in the code (decision 58). The card then ran
the regime check at eight candidate points, the 19-per-rung check, gates (b) to (d) and the twelve-room
open-loop read at the one point that passed. The answer is in, and it is the same as before: at the
sub-threshold point every core keeps nothing of the teacher's avoidance target that the front end alone
does not keep better. The connectome and N3c sit within a hundredth of each other and within five hundredths of the old point,
N5 and N1 below zero, the front end alone at 0.20. The drive model was not what kept the cores near zero.

## What the runs showed

- **The drive option (sprint 31, record wp1-subthreshold-drive.md).** A kick is now a declared fraction of the
  7 mV from rest to threshold, the same size at any gain; with the field absent the drive is Shiu's kick bit
  for bit, and all 31 stored config hashes are unchanged. Shiu's kick at the decided gain is 17.2 mV, 2.5
  times the threshold distance; the candidates were 1.75 mV (0.25) and 3.5 mV (0.5). Alone, the 0.25 kick
  fires nothing up to 10 Hz and 0.0007 Hz at 20 Hz; the 0.5 kick fires 1 Hz at 20 Hz from summed kicks. A single kick at fraction
  1.0 lands exactly on the threshold and does not fire, so the field means what it says.
- **The regime check at the candidates (seven minutes).** Of fractions 0.25 and 0.5 at 5, 10, 20 and 50 Hz,
  only 0.5 at 20 Hz passes decision 20 on the connectome and on the two N5 and two N3c instances run (the
  connectome 20 of 25 superclasses in band, 1.8% above 100 Hz). No 0.25 point reaches 13 of 25; 0.5 at 50 Hz
  leaves 11 to 14 in band and overshoots the 100 Hz bar on the connectome and N3c. As at the old point, the drive alone is in band there (24 of 25), now from
  summed kicks rather than from each kick firing its neuron.
- **At 19 per rung the point fails by one instance.** N5 and N3c pass 19 of 19, the connectome passes, N1
  passes 17 of 19 where the rung needs 18: two N1 instances sit at 19 of 25 superclasses with the band bar at
  20. At the old point all 19 N1 instances passed.
- **Gates (b) to (d) at the point (45 minutes).** The same picture as at the old point: (b) and (c) fail on
  every instance (LPLC2 above its three controls in 0% of trials on the connectome, the giant fibre raised on
  7% of loom trials), and (d) meets on the connectome at all three speeds (95, 100, 100% correct sign above
  the static and counterphase controls) while N1 and N3c fail it. The carried-as-failing status of (b) and
  (c) and the connectome-only pass of (d) hold.
- **The twelve-room open-loop read (3.3 hours on the shared card).** On the twelve rooms of the sixteen-room
  batch, nominal and under the two-camera loss T4.2, with the ego re-renders:

  | Role | Raw I, nominal | Raw I, old point | I − I_ego, nominal | I − I_ego, old point | I − I_ego, T4.2 |
  |---|---|---|---|---|---|
  | Connectome | −0.057 | −0.022 | 0.054 | 0.041 | 0.015 |
  | N3c (seed 4) | −0.064 | −0.020 | 0.068 | 0.068 | 0.002 |
  | N5 (seed 2) | −0.145 | −0.148 | 0.027 | 0.029 | 0.008 |
  | N1 (seed 2) | −0.154 | not run | 0.016 | not run | 0.011 |
  | N6 (front end alone) | 0.202 | 0.202 | 0.070 | 0.070 | 0.069 |

  The DN rates did change: the share of descending neurons above 1 Hz rose from 0.58 to 0.64 on the
  connectome and from 0.65 to 0.89 on N5. What the readout can take from them did not. The share of DNs the
  scene never reaches at this point, the test the grid record set, is being computed from the stored states
  and goes into the day's record (wp3-subthreshold-point.md) this evening.
- **The grid record landed (wp3-oppoint-grid.md).** Saturday's six gain-and-drive points carry nothing under
  the rule written before the run: the rung-mean raw I never reaches +0.05, and the best I − I_ego values
  (0.15 for N3c and the connectome at g_fe 0.1, points failing the regime criterion) are a raw I near zero
  minus an ego readout of −0.12 to −0.17. Two findings worth keeping: the room order of the folds moves I by
  0.03 to 0.05, more than the kick seed does, so paired readings must share it; and on these twelve rooms the
  two-camera loss hardly lowers the front end alone (2%, against 30% on the sixteen), so a condition entry
  read on a room subset is not the plan's. The record's reading: without kicks the median DN is silent and
  only 11 to 36% of DNs reach 1 Hz on the T1 streams; with kicks 44 to 65% of DNs are exactly their own kick
  train; raising g_fe to 0.2 lowers the connectome's never-reached share only from 0.87 to 0.78 and breaks
  the 100 Hz bar. A sub-threshold background can remove the clock noise and fire DNs that already get some
  visual drive; it cannot reach DNs the visual path does not reach. Today's read is consistent with that.

## What this means for the question

The comparison you want, the male CNS against the null wirings, exists in code end to end and has now been
read on T1 streams at three kinds of drive (Shiu's kick at 1 Hz, no drive, and the sub-threshold kick) and
at three visual gains. In every reading the front end alone keeps more than any core, the connectome and
N3c sit near zero, and N5 and N1 are below zero. That is not the null result the plan
is written to test (a K = 99 equivalence with an effect bound at a decided point); it is, on my reading, a finding about the
pipeline: on the readout path as built, the visual signal reaches too few descending neurons for any core
to show what it carries, so the connectivity comparison has no resolving power in either direction. The
operating-point work has told us this three ways now; a fourth sweep would tell it again.

## Questions for you (this evening)

1. **What runs next.** (A) The full K = 5 pilot at the sub-threshold point overnight (about 12 hours on a quiet card, 25 to 35 hours shared as today, about 40 GB on the drive), to have the complete five-arm table at a drive without clock noise
   before the registration note is written around the null. (B) First the CPU connectivity test the grid
   record proposes: whether the set of DNs the scene reaches is nested across gains and whether the
   unreached DNs sit further from the VPNs in the graph; about a day of CPU and an agent, no card time, and
   it says whether any operating point can reach the DNs before more card time is spent. (C) Stop the
   operating-point work here and bring the null, with the two readings, into the plan amendment and the
   note. My recommendation: B, then the note; A only if B says a reachable point exists.
2. **The sub-threshold point itself.** Kick 0.5 at 20 Hz passes the regime criterion at 2 per rung and fails
   it at 19 per rung by one N1 instance. Record it as the sub-threshold point with that caveat, or treat the
   sub-threshold drive as having no passing point? My recommendation: record it with the caveat; a
   neighbour sweep would not change the read.
3. **The plan amendment.** Decision 58 is a plan change (docs/04 E1 item 4 names only the constant, Poisson
   and afferent-only drives, and the kick fraction is a third quantity beside gain and drive). A definition is
   drafted in the sprint 31 record for you to accept or edit; nothing in docs/01 to 07 has been touched.

(Answered at about 16:45: A, and record the point with the caveat; see the evening section below.)

## Evening, 17:00: your answers, the launch, and the day's record

You chose A: the full K = 5 pilot at the sub-threshold point runs on GPU 0 since 16:54 (decision 61), and the
point is recorded with its N1 caveat (decision 62). Shared as today the run takes 25 to 35 hours, on a quiet
card about 12; you hear from me in the morning with its state and, when it lands, the first complete
five-arm table at a drive without clock noise.

The day's record (wp3-subthreshold-point.md) finished after this report was written. Its diagnostic: the
share of descending neurons the scene never reaches (features bit-identical between the full and the ego
render) falls from 0.76 to 0.06 on the connectome at the new drive (N5 0.64 to 0.02, N3c 0.70 to 0.05),
because without forced spikes every DN with a path from the visual neurons integrates something; on a
per-DN measure of how much of a DN's variance the scene changes, the strongly reached set stays at 12 to
17% of the pool at all three points (drive off, the old point and the new one) and is mostly the same neurons, and raw I fell through the turn rate.
So the sub-threshold background let the scene touch most DNs weakly and drive no more of them strongly;
the record reads this, with the caveat that it has no jitter reference, as the connectivity branch of the
grid record's hypothesis. The record also corrects the grid record's drive-alone shares upward by about
0.1 (its reconstruction had ignored the refractory step).

## Where the rest stands

- **Parked by your refocus (10:45):** the closed-loop five-arm batch, the DAgger rounds, the IL-GRU and the
  declared Nav2 stand-in arms, the localisation readout, the demonstration video and its assets, further
  package work. All are in code where they were; none has driven a T1 room.
- **The teacher and the twin** are as reported on Friday: the rehearsal predicts the twin, the teacher
  reaches 12 of 24 rehearsal rooms with no contact (decision 37), the sixteen-room batch and its lighting
  and texture renders exist with bit-identical poses for the K = 19 conditions.
- **The package of 2026-10-16** stands as shipped; the demonstration video is held (decision 50).
- **Storage:** 114 GiB on the SSD; the drive carries the states (today's read added about 5 GB).

## What I learned today that was not obvious

- Two of the chain's stages carried my own timeouts, set from free-card estimates on a card shared at
  100% (the gates and the read ran three to four times their estimates). The gates were saved by removing the timeout
  wrapper from the running process; the read lost nothing because its state blocks are written per room and
  the run resumes from them. The rule is now written down: no stage cap on a shared-card run, or three times
  the free-card figure.
- The 12 GB free bar borrowed from the K = 5 launcher kept the chain waiting while the card had 10.8 GB
  free; the chain's own peaks in the results files are 0.4 to 8.6 GB (the gates 6.3 GB, the read 8.6 GB); its bar was set to 6 GB this afternoon, below the two larger peaks, and is 10 GB from now on.
- A kick at the full threshold distance does not fire a resting neuron (strict threshold, then a step of
  leak); the builder found it, tested it and said so rather than redefining the field.

## Risks I am watching

- The connectivity comparison has no resolving power on the current readout path; every K = 19 or K = 99 run
  at any point tried so far would return a null that says nothing about the wiring. That is the risk to
  spend the next effort on, not another operating point.
- The card is shared at 100% with another user's job and your own runs; every time in this report is a
  shared-card figure.
- The D1 decision point: with (b) and (c) carried as failing and (d) connectome-only at both drives, the
  plan's go condition is not met as written.
- The repository stays private; the public package shows no platform.
