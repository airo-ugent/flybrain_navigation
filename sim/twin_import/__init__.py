"""Twin import: the base URDF (sim/assets/base/base.urdf) for Isaac Sim, and the checks around it.

docs/06 section 3.2: the URDF has no swerve gear trains; each remaining mimic
coefficient is rewritten in USD units and each follower's drive is turned off; the import fails unless
every follower tracks its leader within 1 mm or 1 mrad.
"""
