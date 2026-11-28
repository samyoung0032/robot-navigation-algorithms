"""从速度范围采样的随机控制器演示。"""

import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt


class Robot:
    """
    差速驱动机器人，状态为 (x, y, yaw)
    """
    def __init__(self, x = 0.0, y= 0.0, yaw =0.0):
        self.x = x
        self.y = y
        self.yaw = yaw

    def update(self, v, w, dt):
        """按差速运动模型推进一步"""

        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt

        self.yaw += w * dt


class RandomController:
    """
    最简单的“控制器”：每个周期随机生成 (v, w)
    用来演示机器人运动和可视化，不追求任何目标
    """

    def __init__(self):
        self.v = 0.0
        self.w = 0.0

    def compute_control(self):
        """
        随机生成一组控制指令
        返回 (v, w)
        """

        self.v = np.random.uniform(0.2, 1.0)

        self.w = np.random.uniform(-1.0, 1.0)

        return self.v, self.w


def main():
    robot = Robot(x=0.0, y=0.0, yaw=0.0)
    controller = RandomController()

    dt = 0.1

    trajectory_x = []
    trajectory_y = []

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)

    ax.set_aspect("equal")

    ax.grid()
    ax.set_title("Random Controller")

    robot_point, = ax.plot([], [], "ro", markersize=10)

    direction_line, = ax.plot([], [], "r-", linewidth=2)

    trajectory_line, = ax.plot([], [], "b-", linewidth=1.5)

    def update(frame):
        """
        frame : 当前帧号，由 FuncAnimation 自动传入
        """

        v, w = controller.compute_control()

        robot.update(v, w, dt)

        trajectory_x.append(robot.x)
        trajectory_y.append(robot.y)

        robot_point.set_data(
            [robot.x],
            [robot.y]
        )

        arrow_length = 0.8
        direction_x = robot.x + arrow_length * np.cos(robot.yaw)
        direction_y = robot.y + arrow_length * np.sin(robot.yaw)

        direction_line.set_data(
            [robot.x, direction_x],
            [robot.y, direction_y]
        )

        trajectory_line.set_data(
            trajectory_x,
            trajectory_y
        )

        ax.set_title(
            f"Random Controller\n"
            f"v = {v:.2f} m/s   "
            f"w = {w:.2f} rad/s"
        )

        return robot_point, direction_line, trajectory_line

    ani = FuncAnimation(
        fig,
        update,
        frames=500,
        interval=50,
        blit=False
    )

    plt.show()


if __name__ == "__main__":
    main()
