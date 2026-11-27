"""Plan values the twin is checked against (docs/05 sections 1.1 and 2.1, docs/06 section 3.2).

docs/05 gives the enclosure front faces to the millimetre; the base URDF carries 0.1 mm. A
difference up to 0.5 mm is rounding; anything larger is reported as a decision for the PI.
"""

from __future__ import annotations

# Enclosure front faces in base_link (m) and boresight yaw (rad), docs/05 section 2.1.
FISHEYE_FRONT_FACES = {
    "C01": ((0.325, 0.0, 0.246), 0.0),
    "C02": ((-0.334, 0.0, 0.246), 3.141592653589793),
    "C03": ((0.0, 0.284, 0.246), 1.5707963267948966),
    "C04": ((0.0, -0.284, 0.246), -1.5707963267948966),
}
IMAGE_PLANE_BEHIND_FACE_M = 0.0058  # docs/05 section 1.1
EYE_ORIGIN = (-0.002, 0.0, 0.246)  # docs/05 section 1.1: centroid of the four front faces
ROUNDING_TOL_M = 0.0005
ANGLE_TOL_RAD = 1e-6
