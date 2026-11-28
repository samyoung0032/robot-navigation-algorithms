"""Pure Pursuit 路径跟踪演示。"""

# (xL, yL) 是前视点在机器人坐标系下的坐标
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

DT = 0.05
FRAMES = 1500
INTERVAL = 30
WORLD_SIZE = 12

MAX_V = 1.5  # 线速度 (m/s)
LOOKAHEAD = 1.5  # 前视距离 Ld (m)
GOAL_TOLERANCE = 0.3


def normalize_angle(angle):
    """将角度限制到 [-pi, pi]"""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class Robot:
    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.x, self.y, self.yaw = x, y, yaw

    def update(self, v, w, dt):
        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt
        self.yaw = normalize_angle(self.yaw + w *dt)


class PurePursuitController:
    def __init__(self, path_x, path_y, lookahead = 1.0, v = 1.0):
        self.path_x = np.array(path_x)
        self.path_y = np.array(path_y)
        self.lookahead = lookahead
        self.v = v
        self.last_index = 0

    def compute_control(self, robot):
        """
        输入机器人状态，输出 (v, w, target_x, target_y)
        """

        dx = self.path_x - robot.x
        dy = self.path_y - robot.y
        dist_sq = dx**2 + dy**2

        start = max(0, self.last_index - 10)
        end = min(len(self.path_x), self.last_index + 50)
        nearest_idx = start + np.argmin(dist_sq[start:end])
        self.last_index = nearest_idx

        target_idx = nearest_idx
        while target_idx < len(self.path_x) - 1:
            d = np.hypot(self.path_x[target_idx] - robot.x,
                         self.path_y[target_idx] - robot.y)
            if d > self.lookahead:
                break
            target_idx += 1

        tx = self.path_x[target_idx]
        ty = self.path_y[target_idx]

        dist_to_goal = np.hypot(self.path_x[-1] - robot.x,
                                self.path_y[-1] - robot.y)
        if dist_to_goal < GOAL_TOLERANCE:
            return 0.0, 0.0, tx, ty

        # ---------- 3.4 坐标转换：全局 -> 机器人坐标系 ----------

        dx = tx - robot.x
        dy = ty - robot.y

        xL = dx * np.cos(robot.yaw) + dy * np.sin(robot.yaw)
        yL = -dx * np.sin(robot.yaw) + dy * np.cos(robot.yaw)

        Ld = np.sqrt(xL ** 2 + yL ** 2)

        if Ld < 1e-6:
            return self.v, 0.0, tx, ty

        kappa = 2.0 * yL / (Ld ** 2)

        w = self.v * kappa

        w = np.clip(w, -3.0, 3.0)

        return self.v, w, tx, ty


def main():
    path_x = np.linspace(-8, 8, 200)
    path_y = 3.0 * np.sin(path_x * 0.6)

    robot = Robot(x=-8.0, y=0.0, yaw=0.0)
    controller = PurePursuitController(path_x, path_y, lookahead=LOOKAHEAD, v=MAX_V)

    trajectory_x = deque(maxlen=3000)
    trajectory_y = deque(maxlen=3000)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_xlim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_ylim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_aspect("equal")
    ax.grid()
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_title("Pure Pursuit Controller")

    ax.plot(path_x, path_y, "k--", lw=1.5, alpha=0.5, label="Reference Path")

    robot_point, = ax.plot([], [], "ro", ms=10, label="Robot")

    direction_line, = ax.plot([], [], "r-", lw=2)

    trajectory_line, = ax.plot([], [], "b-", lw=1.5, label="Trajectory")

    lookahead_point, = ax.plot([], [], "o", color="orange", ms=12, label="Look-ahead Point")

    ax.legend(loc="lower right")

    def update(frame):

        v, w, tx, ty = controller.compute_control(robot)

        robot.update(v, w, DT)

        trajectory_x.append(robot.x)
        trajectory_y.append(robot.y)

        robot_point.set_data([robot.x], [robot.y])

        arrow_len = 1.0
        direction_line.set_data(
            [robot.x, robot.x + arrow_len * np.cos(robot.yaw)],
            [robot.y, robot.y + arrow_len * np.sin(robot.yaw)]
        )

        trajectory_line.set_data(trajectory_x, trajectory_y)

        lookahead_point.set_data([tx], [ty])

        ax.set_title(
            f"Pure Pursuit Controller\n"
            f"v = {v:.2f} m/s   w = {w:+.2f} rad/s   "
            f"Pos = ({robot.x:.2f}, {robot.y:.2f})"
        )

        return robot_point, direction_line, trajectory_line, lookahead_point

    ani = FuncAnimation(fig, update, frames=FRAMES, interval=INTERVAL, blit=False)
    plt.show()


if __name__ == "__main__":
    main()
