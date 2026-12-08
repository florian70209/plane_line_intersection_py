# plane_line_intersection_py

Compute the intersection of a parametric line with an implicit plane in 3D,
using only the Python standard library.

```python
from plane_line_intersection_py import Line, Plane, intersect_line_plane

line = Line(point=(0.0, 0.0, -5.0), direction=(0.0, 0.0, 1.0))
plane = Plane(a=0.0, b=0.0, c=1.0, d=0.0)

result = intersect_line_plane(line, plane)
assert result.kind == "point"
assert result.t == 5.0
assert result.point == (0.0, 0.0, 0.0)
```

The exported names are `Line`, `Plane`, `IntersectionResult`, and
`intersect_line_plane`.

## Why this exists

Ray casting, clipping, and planar projections all need the same small piece of
linear algebra: given a line and a plane, find the parameter `t` where they
meet. The formula is one division, but the interesting part is the cases where
the division is not allowed. Rather than return a sentinel float or raise on a
parallel line, this library returns a tagged `IntersectionResult` so callers
can branch on `kind` without catching exceptions.

The trade-off: `IntersectionResult` carries three kinds (`"point"`,
`"parallel"`, `"coincident"`) instead of a single optional point. That is one
more branch to write at the call site, but it makes the degenerate cases
first-class rather than an error path.

## The awkward edge

When the line lies entirely inside the plane, every `t` is a valid answer.
This library reports `kind="coincident"` and leaves `point` and `t` as `None`
instead of choosing an arbitrary point. If your downstream code needs a
representative point, pick one yourself; the library will not guess.

Floating-point parallelism is detected with an absolute tolerance of `1e-12`
on the dot product of the plane normal and the line direction. A line that is
almost, but not exactly, parallel to the plane will produce a very large `t`
rather than being flagged as parallel. That is intentional: the caller knows
better than the library what "almost parallel" means for their data.
