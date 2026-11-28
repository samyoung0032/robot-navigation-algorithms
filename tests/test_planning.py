import contextlib
import io
import math
import random
import unittest

from robot_navigation.planning.a_star import a_star, build_map
from robot_navigation.planning.goal_bias_rrt import RRT as GoalBiasRRT
from robot_navigation.planning.informed_rrt_star import InformedRRTStar
from robot_navigation.planning.rrt import Node, RRT
from robot_navigation.planning.rrt_star import RRT_Star


class AStarTests(unittest.TestCase):
    def test_demo_map_checks_width(self):
        with self.assertRaises(ValueError):
            build_map(rows=12, cols=21)
        self.assertEqual(len(build_map(rows=12, cols=22)[0]), 22)

    def test_corner_cut_is_blocked(self):
        path, _, cost = a_star([[0, 1], [1, 0]], (0, 0), (1, 1))
        self.assertEqual(path, [])
        self.assertEqual(cost, math.inf)

    def test_open_grid_cost(self):
        path, _, cost = a_star([[0] * 4 for _ in range(3)], (0, 0), (2, 3))
        self.assertEqual((path[0], path[-1]), ((0, 0), (2, 3)))
        self.assertAlmostEqual(cost, 1 + 2 * math.sqrt(2))


class RRTTests(unittest.TestCase):
    def test_thin_obstacle_is_detected_between_samples(self):
        planner = RRT((0, 0), (1, 0), [(0.123, 0.0, 0.001)], (0, 2))
        end = Node(1, 0)
        end.parent = planner.start
        self.assertFalse(planner.check_collision(end))

    def test_blocked_endpoint_and_same_point(self):
        for planner_class in (RRT, GoalBiasRRT, RRT_Star, InformedRRTStar):
            with self.subTest(planner=planner_class.__name__):
                blocked = planner_class((0, 0), (1, 0), [(1, 0, 0.1)], (0, 2))
                self.assertIsNone(blocked.planning(animation=False))
                same = planner_class((1, 1), (1, 1), [], (0, 2))
                self.assertEqual(same.planning(animation=False), [[1, 1]])

    def test_reuse_clears_goal_parent(self):
        planner = RRT((0, 0), (1, 0), [], (0, 2), max_iter=200)
        with contextlib.redirect_stdout(io.StringIO()):
            random.seed(42)
            first = planner.planning(animation=False)
            random.seed(42)
            second = planner.planning(animation=False)
        self.assertIsNotNone(first)
        self.assertEqual(second, first)
        self.assertEqual(planner.node_list.count(planner.goal), 1)

    def test_star_tree_and_goal_cost(self):
        for planner_class in (RRT_Star, InformedRRTStar):
            with self.subTest(planner=planner_class.__name__):
                planner = planner_class((0, 0), (3, 2), [], (0, 4), max_iter=160)
                with contextlib.redirect_stdout(io.StringIO()):
                    random.seed(42)
                    path = planner.planning(animation=False)
                self.assertIsNotNone(path)
                pending = [planner.start]
                visited = set()
                while pending:
                    node = pending.pop()
                    self.assertNotIn(node, visited)
                    visited.add(node)
                    for child in node.children:
                        self.assertIs(child.parent, node)
                        self.assertAlmostEqual(
                            child.cost, node.cost + planner.calc_distance(node, child)
                        )
                    pending.extend(node.children)
                self.assertEqual(visited, set(planner.node_list))
                expected = min(
                    node.cost + planner.calc_distance(node, planner.goal)
                    for node in planner.goal_candidates
                )
                self.assertAlmostEqual(planner.best_goal_cost, expected)
                self.assertAlmostEqual(
                    sum(math.dist(a, b) for a, b in zip(path, path[1:])),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
