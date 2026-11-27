"""Twin fidelity gate: per-sensor real-against-simulated statistics and thresholds.

docs/04 1.10; docs/06 2.1.

``stats`` turns an episode directory into per-sensor tables of samples, ``gate`` compares two episode sets
statistic by statistic against the registered thresholds, ``run`` computes, compares, draws and logs.
Record: docs/decisions/wp2-twin-gate.md.
"""
