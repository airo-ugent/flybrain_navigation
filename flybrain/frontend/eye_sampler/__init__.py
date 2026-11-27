"""Fisheye ray models, eye lattices, kernels, seam feather and body masks. (docs/06 section 2.1)

Four base fisheyes (docs/05 2.1) are sampled onto the two 721-column flyvis eyes (docs/05 2.2, 2.3):
``build_sampler()`` (or ``cached_sampler()``) returns a :class:`SamplerMatrix` whose ``sample(frames)``
maps four 240 x 150 luminance images to (2, 721) column values, eyes ordered (R, L). ``render`` draws
synthetic scenes through the same fisheye model. Record: docs/decisions/wp3-eye-sampler-notes.md.
"""

from .camera import (
    CAMERA_IDS,
    FisheyeCamera,
    FisheyeModel,
    base_cameras,
    calibration_sha256,
    eye_origin,
)
from .directions import (
    EYES,
    EyeDirections,
    analytic_directions,
    default_directions,
    eye_tangent_frame,
    eyemap_available,
    eyemap_directions,
    sph,
    tangent_deg,
)
from .render import (
    point_source,
    render,
    rotated,
    rotation_between,
    smooth_random_scene,
)
from .sampler import (
    SamplerMatrix,
    SamplerParams,
    area_downsample,
    assignment,
    build_sampler,
    cached_sampler,
    coverage_at,
)

__all__ = [
    "CAMERA_IDS",
    "EYES",
    "EyeDirections",
    "FisheyeCamera",
    "FisheyeModel",
    "SamplerMatrix",
    "SamplerParams",
    "analytic_directions",
    "area_downsample",
    "assignment",
    "base_cameras",
    "build_sampler",
    "cached_sampler",
    "calibration_sha256",
    "coverage_at",
    "default_directions",
    "eye_origin",
    "eye_tangent_frame",
    "eyemap_available",
    "eyemap_directions",
    "point_source",
    "render",
    "rotated",
    "rotation_between",
    "smooth_random_scene",
    "sph",
    "tangent_deg",
]
