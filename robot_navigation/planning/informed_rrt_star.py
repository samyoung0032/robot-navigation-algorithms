"""Informed RRT*，找到可行路径后在椭圆内采样。"""

import argparse
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse

from ._geometry import circle_segment_clear


class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y

        self.parent = None
        self.children = set()

        self.cost = 0.0


class InformedRRTStar:
    def __init__(
        self,
        start,
        goal,
        obstacle_list,
        rand_area,
        step_size=0.5,
        goal_sample_rate=0.1,
        search_radius=2.0,
        max_iter=1000,
        robot_radius=0.0,
    ):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])

        self.obstacle_list = obstacle_list

        self.min_rand = rand_area[0]
        self.max_rand = rand_area[1]

        self.step_size = step_size

        self.goal_sample_rate = goal_sample_rate

        self.search_radius = search_radius
        self.max_iter = max_iter

        self.robot_radius = robot_radius

        self.node_list = [self.start]

        self.goal_candidates = set()
        self.best_goal_node = None

        self.best_goal_cost = float("inf")

    def planning(self, animation=True):
        self.start.parent = None
        self.goal.parent = None
        self.node_list = [self.start]
        self.start.children.clear()
        self.goal_candidates.clear()
        self.start.cost = 0.0
        self.best_goal_node = None
        self.best_goal_cost = math.inf

        if not self.check_collision(self.start) or not self.check_collision(self.goal):
            return None
        if self.start.x == self.goal.x and self.start.y == self.goal.y:
            self.best_goal_node = self.start
            self.best_goal_cost = 0.0
            return [[self.start.x, self.start.y]]

        for i in range(self.max_iter):

            rnd_node = self.get_random_node()

            nearest_index = self.get_nearest_node_index(
                self.node_list, rnd_node
            )
            nearest_node = self.node_list[nearest_index]

            new_node = self.steer(
                nearest_node, rnd_node, self.step_size
            )

            if not self.check_collision(new_node):
                continue

            near_indices = self.find_near_nodes(new_node)

            new_node = self.choose_parent(new_node, near_indices)

            new_node.parent.children.add(new_node)
            self.node_list.append(new_node)

            self.rewire(new_node, near_indices)

            self.try_connect_goal(new_node)

            if animation and i % 2 == 0:
                self.draw_graph(rnd_node, i)

        if self.best_goal_node is None:
            print("达到最大迭代次数，没有找到路径!")
            return None

        path = self.generate_final_course()

        print("======================================")
        print("Informed RRT* 搜索完成!")
        print("树节点数量:", len(self.node_list))
        print("最终路径代价:", round(self.best_goal_cost, 3))
        print("======================================")

        return path

    # 找到路径后：Informed Sampling（椭圆内采样）

    def get_random_node(self):

        if self.best_goal_node is None:
            if random.random() < self.goal_sample_rate:
                return Node(self.goal.x, self.goal.y)
            return Node(
                random.uniform(self.min_rand, self.max_rand),
                random.uniform(self.min_rand, self.max_rand),
            )
        # 已找到路径 → 椭圆内采样
        else:
            return self.informed_sample()

    # 椭圆采样（Informed Sampling）

    def informed_sample(self):
        c_best = self.best_goal_cost
        c_min = self.calc_distance(self.start, self.goal)

        center_x = (self.start.x + self.goal.x) / 2
        center_y = (self.start.y + self.goal.y) / 2

        a = c_best / 2
        b = math.sqrt(max(c_best ** 2 - c_min ** 2, 0.0)) / 2

        r = math.sqrt(random.random())
        theta = random.uniform(0, 2 * math.pi)
        x_ball = r * math.cos(theta)
        y_ball = r * math.sin(theta)

        x_ellipse = a * x_ball
        y_ellipse = b * y_ball

        phi = math.atan2(
            self.goal.y - self.start.y,
            self.goal.x - self.start.x,
        )
        x_rot = math.cos(phi) * x_ellipse - math.sin(phi) * y_ellipse
        y_rot = math.sin(phi) * x_ellipse + math.cos(phi) * y_ellipse

        x_rand = center_x + x_rot
        y_rand = center_y + y_rot

        return Node(x_rand, y_rand)

    @staticmethod
    def get_nearest_node_index(node_list, rnd_node):
        return min(
            range(len(node_list)),
            key=lambda index: (
                (node_list[index].x - rnd_node.x) ** 2
                + (node_list[index].y - rnd_node.y) ** 2
            ),
        )

    def steer(self, from_node, to_node, extend_length):
        distance, theta = self.calc_distance_and_angle(from_node, to_node)

        extend_length = min(extend_length, distance)

        new_node = Node(
            from_node.x + extend_length * math.cos(theta),
            from_node.y + extend_length * math.sin(theta),
        )

        new_node.parent = from_node

        new_node.cost = from_node.cost + extend_length
        return new_node

    def find_near_nodes(self, new_node):
        near_indices = []
        radius = self.search_radius

        for i, node in enumerate(self.node_list):
            if self.calc_distance(node, new_node) <= radius:
                near_indices.append(i)

        return near_indices

    def choose_parent(self, new_node, near_indices):
        best_parent = new_node.parent
        best_cost = new_node.cost

        for index in near_indices:
            near_node = self.node_list[index]
            distance = self.calc_distance(near_node, new_node)

            candidate_cost = near_node.cost + distance

            if candidate_cost < best_cost:
                temp_node = Node(new_node.x, new_node.y)
                temp_node.parent = near_node
                if self.check_collision(temp_node):
                    best_cost = candidate_cost
                    best_parent = near_node

        new_node.parent = best_parent
        new_node.cost = best_cost
        return new_node

    def rewire(self, new_node, near_indices):
        for index in near_indices:
            near_node = self.node_list[index]

            if near_node is new_node.parent:
                continue

            distance = self.calc_distance(new_node, near_node)
            new_cost = new_node.cost + distance

            if new_cost < near_node.cost - 1e-12:
                temp_node = Node(near_node.x, near_node.y)
                temp_node.parent = new_node

                if self.check_collision(temp_node):
                    near_node.parent.children.remove(near_node)
                    near_node.parent = new_node
                    new_node.children.add(near_node)
                    near_node.cost = new_cost
                    self.propagate_cost_to_leaves(near_node)

    def propagate_cost_to_leaves(self, parent_node):
        pending = [parent_node]
        while pending:
            node = pending.pop()
            for child in node.children:
                child.cost = node.cost + self.calc_distance(node, child)
                pending.append(child)

            if node in self.goal_candidates:
                self.update_best_goal(node)

    def try_connect_goal(self, new_node):
        distance_to_goal = self.calc_distance(new_node, self.goal)

        if distance_to_goal > self.step_size:
            return

        temp_goal = Node(self.goal.x, self.goal.y)
        temp_goal.parent = new_node

        if not self.check_collision(temp_goal):
            return

        self.goal_candidates.add(new_node)
        self.update_best_goal(new_node)

    def update_best_goal(self, node):
        total_cost = node.cost + self.calc_distance(node, self.goal)
        if total_cost < self.best_goal_cost:
            self.best_goal_cost = total_cost
            self.best_goal_node = node
            print(
                f"迭代 {len(self.node_list)}："
                f"发现更优路径，"
                f"cost = {total_cost:.3f}"
            )

    @staticmethod
    def calc_distance_and_angle(from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        distance = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return distance, theta

    def check_collision(self, node):
        start = node.parent if node.parent is not None else node
        return circle_segment_clear(start, node, self.obstacle_list, self.robot_radius)

    @staticmethod
    def calc_distance(node1, node2):
        dx = node1.x - node2.x
        dy = node1.y - node2.y
        return math.hypot(dx, dy)

    def generate_final_course(self):
        if self.best_goal_node is None:
            return None

        path = [[self.goal.x, self.goal.y]]
        node = self.best_goal_node
        while node is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.reverse()
        return path

    def draw_informed_ellipse(self, ax):

        if self.best_goal_node is None:
            return

        c_best = self.best_goal_cost
        c_min = self.calc_distance(self.start, self.goal)

        if c_best <= c_min:
            return

        center_x = (self.start.x + self.goal.x) / 2
        center_y = (self.start.y + self.goal.y) / 2

        a = c_best / 2
        b = math.sqrt(c_best ** 2 - c_min ** 2) / 2

        phi = math.atan2(
            self.goal.y - self.start.y,
            self.goal.x - self.start.x,
        )

        ellipse = Ellipse(
            (center_x, center_y),
            width=2 * a,
            height=2 * b,
            angle=math.degrees(phi),
            fill=False,
            edgecolor="blue",
            linestyle="--",
            linewidth=1.2,
            label="Informed Ellipse",
        )
        ax.add_patch(ellipse)

    def draw_graph(self, rnd=None, iteration=0):
        plt.clf()

        if rnd is not None:
            plt.plot(rnd.x, rnd.y, "^k", markersize=5)

        for n in self.node_list:
            if n.parent is not None:
                plt.plot(
                    [n.x, n.parent.x],
                    [n.y, n.parent.y],
                    "-g",
                    linewidth=0.7,
                )

        ax = plt.gca()
        for ox, oy, r in self.obstacle_list:
            ax.add_patch(Circle((ox, oy), r, color="black"))

            if self.robot_radius > 0:
                ax.add_patch(
                    Circle(
                        (ox, oy),
                        r + self.robot_radius,
                        fill=False,
                        linestyle="--",
                        linewidth=1,
                    )
                )

        plt.plot(self.start.x, self.start.y, "ob",
                 markersize=10, label="Start")
        plt.plot(self.goal.x, self.goal.y, "*r",
                 markersize=15, label="Goal")

        if self.best_goal_node is not None:
            path = self.generate_final_course()
            path_np = np.array(path)
            plt.plot(
                path_np[:, 0],
                path_np[:, 1],
                "-r",
                linewidth=2.5,
                label="Current Best Path",
            )

        self.draw_informed_ellipse(ax)

        plt.axis(
            [self.min_rand, self.max_rand,
             self.min_rand, self.max_rand]
        )
        plt.grid(True)
        plt.xlabel("X")
        plt.ylabel("Y")

        if self.best_goal_node is None:
            plt.title(f"Informed RRT* Path Planning Iteration = {iteration}")
        else:
            plt.title(
                f"Informed RRT* Path Planning "
                f"Iteration = {iteration}, "
                f"Best Cost = {self.best_goal_cost:.2f}"
            )

        plt.pause(0.001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="固定随机种子")
    parser.add_argument("--no-animation", action="store_true", help="仅显示最终结果")
    parser.add_argument("--no-show", action="store_true", help="仅输出终端结果")
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    print("Informed RRT* Path Planning Start")
    random.seed(10)

    start = (1.0, 1.0)

    goal = (14.0, 14.0)

    obstacle_list = [
        (5.0, 5.0, 1.5),
        (8.0, 8.0, 2.0),
        (5.0, 11.0, 1.5),
        (11.0, 5.0, 1.5),
        (11.0, 11.0, 1.5),
        (3.0, 8.0, 1.0),
        (8.0, 3.0, 1.0),
    ]

    planner = InformedRRTStar(
        start=start,
        goal=goal,
        obstacle_list=obstacle_list,
        rand_area=(0, 15),

        step_size=0.5,

        goal_sample_rate=0.10,

        search_radius=2.0,

        max_iter=2000,

        robot_radius=0.10,
    )

    path = planner.planning(animation=not (args.no_animation or args.no_show))

    if path is not None:
        print("\n最终路径节点：")
        for i, point in enumerate(path):
            print(f"{i}: ({point[0]:.3f}, {point[1]:.3f})")

        if not args.no_show:
            planner.draw_graph(iteration=planner.max_iter)

            path_np = np.array(path)

            plt.plot(
                path_np[:, 0],
                path_np[:, 1],
                "-r",
                linewidth=3,
                label="Final Path",
            )
            plt.legend()
            plt.title("Informed RRT* Final Path")
            plt.show()
    else:
        print("未找到可行路径。")


if __name__ == "__main__":
    main()
