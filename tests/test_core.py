import math
import unittest

from plane_line_intersection_py import (
    IntersectionResult,
    Line,
    Plane,
    intersect_line_plane,
)


class TestLineValidation(unittest.TestCase):
    def test_rejects_zero_direction(self):
        with self.assertRaises(ValueError):
            Line(point=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 0.0))

    def test_rejects_wrong_arity(self):
        with self.assertRaises(ValueError):
            Line(point=(0.0, 0.0), direction=(1.0, 0.0, 0.0))


class TestPlaneValidation(unittest.TestCase):
    def test_rejects_zero_normal(self):
        with self.assertRaises(ValueError):
            Plane(a=0.0, b=0.0, c=0.0, d=1.0)

    def test_evaluate(self):
        plane = Plane(a=1.0, b=2.0, c=3.0, d=4.0)
        self.assertAlmostEqual(plane.evaluate((1.0, 1.0, 1.0)), 10.0)


class TestIntersection(unittest.TestCase):
    def test_simple_perpendicular_hit(self):
        line = Line(point=(0.0, 0.0, -5.0), direction=(0.0, 0.0, 1.0))
        plane = Plane(a=0.0, b=0.0, c=1.0, d=0.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "point")
        self.assertIsNotNone(result.point)
        self.assertIsNotNone(result.t)
        self.assertAlmostEqual(result.t, 5.0)
        self.assertAlmostEqual(result.point[0], 0.0)
        self.assertAlmostEqual(result.point[1], 0.0)
        self.assertAlmostEqual(result.point[2], 0.0)

    def test_oblique_hit(self):
        line = Line(point=(0.0, 0.0, 0.0), direction=(1.0, 1.0, 1.0))
        plane = Plane(a=1.0, b=1.0, c=1.0, d=-3.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "point")
        self.assertAlmostEqual(result.t, 1.0)
        self.assertAlmostEqual(result.point[0], 1.0)
        self.assertAlmostEqual(result.point[1], 1.0)
        self.assertAlmostEqual(result.point[2], 1.0)

    def test_hit_behind_the_anchor(self):
        line = Line(point=(0.0, 0.0, 5.0), direction=(0.0, 0.0, 1.0))
        plane = Plane(a=0.0, b=0.0, c=1.0, d=0.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "point")
        self.assertAlmostEqual(result.t, -5.0)
        self.assertAlmostEqual(result.point[2], 0.0)

    def test_parallel_but_not_coincident(self):
        line = Line(point=(0.0, 0.0, 1.0), direction=(1.0, 0.0, 0.0))
        plane = Plane(a=0.0, b=0.0, c=1.0, d=0.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "parallel")
        self.assertIsNone(result.point)
        self.assertIsNone(result.t)

    def test_coincident_line(self):
        line = Line(point=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
        plane = Plane(a=0.0, b=0.0, c=1.0, d=0.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "coincident")
        self.assertIsNone(result.point)
        self.assertIsNone(result.t)

    def test_line_anchor_on_plane_with_skewed_direction(self):
        line = Line(point=(1.0, 2.0, 3.0), direction=(1.0, -1.0, 0.0))
        plane = Plane(a=1.0, b=1.0, c=1.0, d=-6.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "coincident")

    def test_intersection_point_satisfies_plane_equation(self):
        line = Line(point=(2.0, -1.0, 4.0), direction=(-1.0, 2.0, -3.0))
        plane = Plane(a=2.0, b=-1.0, c=0.5, d=1.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "point")
        residual = plane.evaluate(result.point)
        self.assertLess(abs(residual), 1e-9)

    def test_intersection_point_lies_on_line(self):
        line = Line(point=(1.0, 1.0, 1.0), direction=(2.0, -1.0, 0.5))
        plane = Plane(a=1.0, b=1.0, c=1.0, d=-10.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "point")
        px, py, pz = result.point
        lx, ly, lz = line.point
        dx, dy, dz = line.direction
        t = result.t
        self.assertAlmostEqual(px, lx + t * dx)
        self.assertAlmostEqual(py, ly + t * dy)
        self.assertAlmostEqual(pz, lz + t * dz)

    def test_scaled_plane_equation_gives_same_point(self):
        line = Line(point=(0.0, 0.0, -1.0), direction=(0.0, 0.0, 1.0))
        plane = Plane(a=0.0, b=0.0, c=2.0, d=-4.0)
        result = intersect_line_plane(line, plane)
        self.assertEqual(result.kind, "point")
        self.assertAlmostEqual(result.t, 3.0)
        self.assertAlmostEqual(result.point[2], 2.0)

    def test_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            IntersectionResult(kind="bogus")

    def test_point_kind_requires_payload(self):
        with self.assertRaises(ValueError):
            IntersectionResult(kind="point")

    def test_non_point_kind_rejects_payload(self):
        with self.assertRaises(ValueError):
            IntersectionResult(kind="parallel", point=(0.0, 0.0, 0.0), t=0.0)


if __name__ == "__main__":
    unittest.main()
