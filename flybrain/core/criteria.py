"""docs/04 E1 pass thresholds (design); the parity ones live in flybrain.core.parity."""

QRTF_MAX = 0.1
REGIME_RATE_HZ = 100.0
# PI decision 20 (2026-10-13; docs/decisions/wp1-relaxed-point.md): 2%, was the docs/04 design value 1%,
# because gates (b) to (d) fail at g_fe 0.0125 and the connectome fails the 1% bar at 0.035 and 0.05. The
# band (0.5 to 10 Hz) is in the configs. A smoke until the registration note is filed.
REGIME_MAX_FRAC_ABOVE = 0.02
REGIME_MIN_FRAC_IN_BAND = 0.80
