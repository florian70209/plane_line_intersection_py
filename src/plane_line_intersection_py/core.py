"""Compute the intersection of a parametric line with an implicit plane in 3D.

The plane is stored in implicit form ``a*x + b*y + c*z + d = 0``.
The line is stored in parametric form ``point + t * direction``.

A single decision is made here and documented in the README: when the line
lies in the plane (direction is perpendicular to the plane normal and the
anchor point satisfies the plane equation) the intersection is reported as
``IntersectionResult(kind="coincident")`` rather than picking an arbitrary
point. Parallel-but-not-coincident lines report ``kind="parallel"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Optional, Tuple


_EPS = 1e-12


@dataclass(frozen=True)
class Line:
    """A parametric line ``point + t * direction``.

    ``direction`` must be non-zero. The class does not normalise it, because
    callers often care about the value of ``t`` in their own units.
    """

    point: Tuple[float, float, float]
    direction: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.point) != 3 or len(self.direction) != 3:
            raise ValueError("point and direction must be 3-tuples")
        if all(abs(component) <= _EPS for component in self.direction):
            raise ValueError("direction must be non-zero")


@dataclass(frozen=True)
class Plane:
    """An implicit plane ``a*x + b*y + c*z + d = 0``.

    The normal ``(a, b, c)`` must be non-zero. ``d`` is not normalised, so
    scaling the whole tuple scales the equation but not the geometry.
    """

    a: float
    b: float
    c: float
    d: float

    def __post_init__(self) -> None:
        normal_length = sqrt(self.a * self.a + self.b * self.b + self.c * self.c)
        if normal_length <= _EPS:
            raise ValueError("plane normal (a, b, c) must be non-zero")

    def evaluate(self, point: Tuple[float, float, float]) -> float:
        """Return the signed value of the plane equation at ``point``."""
        x, y, z = point
        return self.a * x + self.b * y + self.c * z + self.d


@dataclass(frozen=True)
class IntersectionResult:
    """Result of intersecting a line with a plane.

    ``kind`` is one of:

    * ``"point"``     -- a single intersection; ``point`` is set and ``t`` is the
                        parameter on the line.
    * ``"parallel"``  -- the line is parallel to the plane and does not meet it.
    * ``"coincident"``-- the line lies entirely inside the plane.

    For the latter two kinds ``point`` and ``t`` are ``None``.
    """

    kind: str
    point: Optional[Tuple[float, float, float]] = None
    t: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in ("point", "parallel", "coincident"):
            raise ValueError(f"unknown kind: {self.kind!r}")
        if self.kind == "point":
            if self.point is None or self.t is None:
                raise ValueError("kind 'point' requires point and t")
        else:
            if self.point is not None or self.t is not None:
                raise ValueError(f"kind {self.kind!r} must not carry point or t")


def intersect_line_plane(line: Line, plane: Plane) -> IntersectionResult:
    """Intersect ``line`` with ``plane``.

    The line is ``P + t*D`` and the plane is ``a*x + b*y + c*z + d = 0``.
    Substituting gives ``t = -(a*Px + b*Py + c*Pz + d) / (a*Dx + b*Dy + c*Dz)``.

    The denominator is the dot product of the plane normal with the line
    direction. If it is zero (within ``_EPS``) the line is parallel to the
    plane; a further check on the plane value at the anchor point decides
    between ``"parallel"`` and ``"coincident"``.
    """
    px, py, pz = line.point
    dx, dy, dz = line.direction

    denominator = plane.a * dx + plane.b * dy + plane.c * dz
    numerator = plane.a * px + plane.b * py + plane.c * pz + plane.d

    if abs(denominator) <= _EPS:
        if abs(numerator) <= _EPS:
            return IntersectionResult(kind="coincident")
        return IntersectionResult(kind="parallel")

    t = -numerator / denominator
    point = (px + t * dx, py + t * dy, pz + t * dz)
    return IntersectionResult(kind="point", point=point, t=t)
