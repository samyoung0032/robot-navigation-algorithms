"""带目标偏置采样的 RRT。"""

import argparse
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from ._geometry import circle_segment_clear


class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y

        self.parent = None


class RRT:
    def __init__(
        self,
        start,
        goal,
        obstacle_list,
        rand_area,
        step_size=0.5,
        goal_sample_rate=0.1,
        max_iter=1000,
    ):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])

        self.obstacle_list = obstacle_list

        self.min_rand = rand_area[0]
        self.max_rand = rand_area[1]

        self.step_size = step_size

        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter

        self.node_list = [self.start]

    def planning(self, animation=True):
        self.start.parent = None
        self.goal.parent = None
        self.node_list = [self.start]

        if not self.check_collision(self.start) or not self.check_collision(self.goal):
            return None
        if self.start.x == self.goal.x and self.start.y == self.goal.y:
            return [[self.start.x, self.start.y]]

        for i in range(self.max_iter):
            rnd_node = self.get_random_node()

            nearest_index = self.get_nearest_node_index(self.node_list, rnd_node)
            nearest_node = self.node_list[nearest_index]

            new_node = self.steer(nearest_node, rnd_node, self.step_size)

            if self.check_collision(new_node):
                self.node_list.append(new_node)

                distance_to_goal = self.calc_distance(new_node, self.goal)
                if distance_to_goal <= self.step_size:

                    final_node = self.steer(new_node, self.goal, distance_to_goal)
                    if self.check_collision(final_node):
                        print("======================================")
                        print("找到目标!")
                        print("迭代次数:", i)
                        print("树节点数量:", len(self.node_list))
                        print("======================================")

                        self.goal.parent = new_node
                        self.node_list.append(self.goal)

                        if animation:
                            self.draw_graph(rnd_node)

                        return self.generate_final_course()

            if animation:
                self.draw_graph(rnd_node)

        print("达到最大迭代次数，没有找到路径!")
        return None

    def get_random_node(self):
        if random.random() > self.goal_sample_rate:

            rnd = Node(
                random.uniform(self.min_rand, self.max_rand),
                random.uniform(self.min_rand, self.max_rand),
            )
        else:

            rnd = Node(self.goal.x, self.goal.y)
        return rnd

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
        return new_node

    @staticmethod
    def calc_distance_and_angle(from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        distance = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return distance, theta

    def check_collision(self, node):
        start = node.parent if node.parent is not None else node
        return circle_segment_clear(start, node, self.obstacle_list)

    @staticmethod
    def calc_distance(node1, node2):
        dx = node1.x - node2.x
        dy = node1.y - node2.y
        return math.hypot(dx, dy)

    def generate_final_course(self):
        path = []
        node = self.goal
        while node is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.reverse()
        return path

    def draw_graph(self, rnd=None):
        plt.clf()

        if rnd is not None:
            plt.plot(rnd.x, rnd.y, "^k", markersize=5, label="Random sample")

        for n in self.node_list:
            if n.parent is not None:
                plt.plot(
                    [n.x, n.parent.x],
                    [n.y, n.parent.y],
                    "-g",
                    linewidth=0.8,
                )

        ax = plt.gca()
        for ox, oy, r in self.obstacle_list:
            ax.add_patch(Circle((ox, oy), r, color="black"))

        plt.plot(self.start.x, self.start.y, "ob", markersize=10, label="Start")
        plt.plot(self.goal.x, self.goal.y, "*r", markersize=15, label="Goal")

        plt.axis([self.min_rand, self.max_rand, self.min_rand, self.max_rand])
        plt.grid(True)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("RRT Path Planning")
        plt.pause(0.001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="固定随机种子")
    parser.add_argument("--no-animation", action="store_true", help="仅显示最终结果")
    parser.add_argument("--no-show", action="store_true", help="仅输出终端结果")
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    print("RRT Path Planning Start")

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

    rrt = RRT(
        start=start,
        goal=goal,
        obstacle_list=obstacle_list,
        rand_area=(0, 15),

        step_size=0.5,

        goal_sample_rate=0.10,

        max_iter=2000,
    )

    path = rrt.planning(animation=not (args.no_animation or args.no_show))

    if path is not None:
        print("\n最终路径节点：")
        for point in path:
            print(point)

        if not args.no_show:
            rrt.draw_graph()

            path_np = np.array(path)

            plt.plot(
                path_np[:, 0],
                path_np[:, 1],
                "-r",
                linewidth=3,
                label="Final Path",
            )
            plt.legend()
            plt.title("RRT Final Path")
            plt.show()
    else:
        print("未找到可行路径。")


if __name__ == "__main__":
    main()
