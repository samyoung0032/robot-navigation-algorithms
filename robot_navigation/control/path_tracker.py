"""带最近点滚动搜索的 Pure Pursuit 跟踪器。"""

# (xL, yL) 是前视点在机器人坐标系下的坐标
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

DT = 0.05
FRAMES = 2000
INTERVAL = 30
WORLD_SIZE = 12

MAX_V = 1.5                 # 线速度 (m/s)
MAX_W = 3.0                 # 角速度上限 (rad/s)
LOOKAHEAD = 1.5             # 前视距离 Ld (m)
GOAL_TOLERANCE = 0.3        # 终点判断阈值 (m)

SEARCH_BACK = 10
SEARCH_FWD = 50
GLOBAL_SEARCH_EVERY = 30


def normalize_angle(angle):
    """将任意角度归一化到 [-pi, pi]"""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class Robot:
    """
    差速驱动机器人，状态为 (x, y, yaw)。
    运动学模型（欧拉前向积分）：
        x_{t+1}   = x_t + v * cos(yaw) * dt
        y_{t+1}   = y_t + v * sin(yaw) * dt
        yaw_{t+1} = yaw_t + w * dt
    """

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw

    def update(self, v, w, dt):
        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt
        self.yaw = normalize_angle(self.yaw + w * dt)


class PathTracker:
    """Pure Pursuit 路径跟踪器。"""

    def __init__(self, lookahead=1.0, v=1.0,
                 goal_tolerance=0.3, max_w=3.0):
        self.path_x = np.array([])
        self.path_y = np.array([])

        self.lookahead = lookahead
        self.v = v
        self.goal_tolerance = goal_tolerance
        self.max_w = max_w

        self.last_index = -1
        self.frame_count = 0

    def set_path(self, xs, ys):
        """
        设置路径点集合。可随时调用，以切换新路径。
        切换后会重置 last_index，让下一次搜索做全局扫描。
        """
        self.path_x = np.asarray(xs, dtype=float)
        self.path_y = np.asarray(ys, dtype=float)
        self.last_index = -1
        self.frame_count = 0

    def find_nearest_index(self, robot):
        """
        搜索距离机器人最近的路径点索引。

        策略：
          - 首帧或切换路径后：全路径搜索
          - 每 GLOBAL_SEARCH_EVERY 帧：全路径搜索兜底
          - 其余帧：以上一帧索引为中心的滚动窗口搜索
        """
        path_dx = self.path_x - robot.x
        path_dy = self.path_y - robot.y
        dist_sq = path_dx**2 + path_dy**2

        self.frame_count += 1

        need_global = (
            self.last_index < 0
            or self.frame_count % GLOBAL_SEARCH_EVERY == 0
        )

        if need_global:
            nearest_idx = int(np.argmin(dist_sq))
        else:
            start = max(0, self.last_index - SEARCH_BACK)
            end = min(len(self.path_x), self.last_index + SEARCH_FWD)
            nearest_idx = start + int(np.argmin(dist_sq[start:end]))

        self.last_index = nearest_idx
        return nearest_idx

    def find_lookahead_index(self, robot, nearest_idx):
        """
        从最近点开始沿路径向前找，直到距离机器人 >= lookahead。
        如果到达路径末尾仍未满足，则返回最后一个点。
        """
        target_idx = nearest_idx
        n = len(self.path_x)

        dists = np.hypot(self.path_x[nearest_idx:] - robot.x,
                         self.path_y[nearest_idx:] - robot.y)

        mask = dists >= self.lookahead
        if np.any(mask):
            target_idx = nearest_idx + int(np.argmax(mask))
        else:
            target_idx = n - 1

        return target_idx

    def compute_control(self, robot):
        """
        输入机器人状态，输出 (v, w, tx, ty, info)。

        info 是字典，包含：
          - nearest_idx : 最近点索引
          - target_idx  : 前视点索引
          - progress    : 路径完成百分比 (0.0 ~ 1.0)
          - arrived     : 是否到达终点
        """

        if len(self.path_x) < 2:
            return 0.0, 0.0, robot.x, robot.y, {
                "nearest_idx": 0, "target_idx": 0,
                "progress": 0.0, "arrived": True
            }

        dist_to_goal = np.hypot(self.path_x[-1] - robot.x,
                                self.path_y[-1] - robot.y)
        if dist_to_goal < self.goal_tolerance:
            return 0.0, 0.0, self.path_x[-1], self.path_y[-1], {
                "nearest_idx": len(self.path_x) - 1,
                "target_idx": len(self.path_x) - 1,
                "progress": 1.0,
                "arrived": True
            }

        nearest_idx = self.find_nearest_index(robot)

        target_idx = self.find_lookahead_index(robot, nearest_idx)
        tx = self.path_x[target_idx]
        ty = self.path_y[target_idx]

        # ---------- 坐标转换：全局 -> 机器人坐标系 ----------
        goal_dx = tx - robot.x
        goal_dy = ty - robot.y
        cos_yaw = np.cos(robot.yaw)
        sin_yaw = np.sin(robot.yaw)

        xL = goal_dx * cos_yaw + goal_dy * sin_yaw
        yL = -goal_dx * sin_yaw + goal_dy * cos_yaw

        Ld = np.sqrt(xL**2 + yL**2)
        if Ld < 1e-6:

            w = 0.0
        else:
            kappa = 2.0 * yL / (Ld**2)
            w = np.clip(self.v * kappa, -self.max_w, self.max_w)

        progress = nearest_idx / max(1, len(self.path_x) - 1)

        info = {
            "nearest_idx": nearest_idx,
            "target_idx": target_idx,
            "progress": progress,
            "arrived": False
        }

        return self.v, w, tx, ty, info


def main():
    path_x = np.linspace(-8, 8, 200)
    path_y = 3.0 * np.sin(path_x * 0.6)

    robot = Robot(x=path_x[0], y=path_y[0], yaw=0.0)

    tracker = PathTracker(
        lookahead=LOOKAHEAD,
        v=MAX_V,
        goal_tolerance=GOAL_TOLERANCE,
        max_w=MAX_W
    )
    tracker.set_path(path_x, path_y)

    trajectory_x = deque(maxlen=3000)
    trajectory_y = deque(maxlen=3000)

    arrived = False
    final_step = None

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_xlim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_ylim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_aspect("equal")
    ax.grid()
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_title("PathTracker (Pure Pursuit)")

    ax.plot(path_x, path_y, "k--", lw=1.5, alpha=0.5,
            label="Reference Path")

    robot_point, = ax.plot([], [], "ro", ms=10, label="Robot")
    direction_line, = ax.plot([], [], "r-", lw=2)
    trajectory_line, = ax.plot([], [], "b-", lw=1.5, label="Trajectory")
    lookahead_point, = ax.plot([], [], "o", color="orange",
                               ms=12, label="Look-ahead Point")
    nearest_point, = ax.plot([], [], "s", color="purple",
                             ms=8, alpha=0.7, label="Nearest Point")

    ax.legend(loc="lower right")

    def update(frame):
        nonlocal arrived, final_step

        v, w, tx, ty, info = tracker.compute_control(robot)

        if info["arrived"] and not arrived:
            arrived = True
            final_step = frame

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

        ni = info["nearest_idx"]
        nearest_point.set_data([tracker.path_x[ni]], [tracker.path_y[ni]])

        if arrived:
            ax.set_title(
                f"PathTracker (Pure Pursuit)  —  Goal Reached!\n"
                f"Steps = {final_step}   "
                f"Final Pos = ({robot.x:.2f}, {robot.y:.2f})"
            )
        else:
            ax.set_title(
                f"PathTracker (Pure Pursuit)\n"
                f"v = {v:.2f} m/s   w = {w:+.2f} rad/s   "
                f"Progress = {info['progress']*100:.0f}%\n"
                f"Pos = ({robot.x:.2f}, {robot.y:.2f})   "
                f"Ld = {LOOKAHEAD:.2f} m"
            )

        return (robot_point, direction_line, trajectory_line,
                lookahead_point, nearest_point)

    ani = FuncAnimation(fig, update, frames=FRAMES,
                        interval=INTERVAL, blit=False)
    plt.show()


if __name__ == "__main__":
    main()
