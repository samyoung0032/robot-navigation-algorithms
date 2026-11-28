"""使用动态窗口法避开静态圆形障碍。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

DT = 0.1                          # 控制周期 (s)
FRAMES = 1200
INTERVAL = 80

MAX_SPEED = 1.0                   # 最大线速度 (m/s)
MIN_SPEED = 0.0
MAX_YAW_RATE = 1.5                # 最大角速度 (rad/s)

V_RESOLUTION = 0.1
W_RESOLUTION = 0.15

PREDICT_TIME = 2.0
PREDICT_DT = 0.1

GOAL_WEIGHT = 2.0
OBSTACLE_WEIGHT = 1.5
SPEED_WEIGHT = 0.5

ROBOT_RADIUS = 0.3

START = (0.0, 0.0, 0.0)
GOAL = (10.0, 7.0)
GOAL_TOLERANCE = 0.3
OBSTACLES = np.array([
    [3.5, 1.5, 0.7],
    [5.5, 3.5, 0.8],
    [7.5, 5.5, 0.7],
])

MAX_ACCEL = 0.1


def normalize_angle(angle):
    """将角度归一化到 [-pi, pi]"""
    return np.arctan2(np.sin(angle), np.cos(angle))


class Robot:
    def __init__(self, x, y, yaw):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = 0.0
        self.w = 0.0

    def update(self, v, w, dt):
        """差速机器人运动学模型（欧拉积分）"""
        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt
        self.yaw = normalize_angle(self.yaw + w * dt)
        self.v = v
        self.w = w


class DWAController:
    """动态窗口法局部规划器"""

    def __init__(self):
        self.goal = GOAL
        self.obstacles = OBSTACLES

    def dynamic_window(self, robot):
        """
        返回 (v_min, v_max, w_min, w_max)。
        范围 = 运动学约束 ∩ 加速度约束
        """

        v_min_dyn = max(MIN_SPEED, robot.v - MAX_ACCEL * PREDICT_DT)
        v_max_dyn = min(MAX_SPEED, robot.v + MAX_ACCEL * PREDICT_DT)
        w_min_dyn = max(-MAX_YAW_RATE, robot.w - MAX_YAW_RATE * PREDICT_DT)
        w_max_dyn = min(MAX_YAW_RATE, robot.w + MAX_YAW_RATE * PREDICT_DT)
        return v_min_dyn, v_max_dyn, w_min_dyn, w_max_dyn

    def predict_trajectory(self, robot, v, w):
        """
        从机器人当前状态出发，以 (v, w) 仿真 PREDICT_TIME 秒。
        返回形状 (N, 3) 的数组，每行为 (x, y, yaw)。
        """
        x, y, yaw = robot.x, robot.y, robot.yaw
        n_steps = int(PREDICT_TIME / PREDICT_DT)

        traj = np.empty((n_steps + 1, 3))
        traj[0] = (x, y, yaw)

        for i in range(1, n_steps + 1):
            x += v * np.cos(yaw) * PREDICT_DT
            y += v * np.sin(yaw) * PREDICT_DT
            yaw = normalize_angle(yaw + w * PREDICT_DT)
            traj[i] = (x, y, yaw)
        return traj

    def goal_score(self, trajectory):
        """
        轨迹终点到目标的距离越近，得分越高。
        用 exp(-d) 映射到 (0, 1]。
        """
        end = trajectory[-1]
        d = np.hypot(self.goal[0] - end[0], self.goal[1] - end[1])
        return np.exp(-d)

    def obstacle_score(self, trajectory):
        """
        轨迹上所有点到最近障碍物表面的最小距离。
        越远越安全。若发生碰撞返回 -inf。
        用 min(d, 2) / 2 映射到 [0, 1]。
        """

        pts = trajectory[:, :2]

        obs_xy = self.obstacles[:, :2]
        obs_r = self.obstacles[:, 2]

        dx = pts[:, None, 0] - obs_xy[None, :, 0]
        dy = pts[:, None, 1] - obs_xy[None, :, 1]
        d_center = np.hypot(dx, dy)

        d_surface = d_center - obs_r[None, :] - ROBOT_RADIUS

        if np.any(d_surface <= 0):
            return -float('inf')

        min_d = float(np.min(d_surface))
        return min(min_d, 2.0) / 2.0

    def compute_control(self, robot):
        """
        返回 (best_v, best_w, best_traj, all_trajs)。
        best_traj : 形状 (N, 3)
        all_trajs : 形状 (K, N, 3) 的列表（用于可视化）
        """
        v_min, v_max, w_min, w_max = self.dynamic_window(robot)

        v_samples = np.arange(v_min, v_max + V_RESOLUTION, V_RESOLUTION)
        w_samples = np.arange(w_min, w_max + W_RESOLUTION, W_RESOLUTION)

        best_score = -float('inf')
        best_v, best_w = 0.0, 0.0
        best_traj = None
        all_trajs = []

        for v in v_samples:
            for w in w_samples:
                traj = self.predict_trajectory(robot, v, w)

                obs_score = self.obstacle_score(traj)
                if obs_score == -float('inf'):
                    continue

                score = (
                    GOAL_WEIGHT     * self.goal_score(traj)
                    + OBSTACLE_WEIGHT * obs_score
                    + SPEED_WEIGHT    * (v / MAX_SPEED)
                )

                all_trajs.append(traj)

                if score > best_score:
                    best_score = score
                    best_v, best_w = v, w
                    best_traj = traj

        if best_traj is None:
            best_traj = np.array([[robot.x, robot.y, robot.yaw]])

        return best_v, best_w, best_traj, all_trajs


def main():
    robot = Robot(*START)
    controller = DWAController()

    trajectory_x = []
    trajectory_y = []

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_xlim(-1, 12)
    ax.set_ylim(-1, 9)
    ax.set_aspect("equal")
    ax.grid()
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_title("Dynamic Window Approach")

    ax.plot(GOAL[0], GOAL[1], "g*", ms=18, label="Goal")

    for ox, oy, r in OBSTACLES:
        ax.add_patch(plt.Circle((ox, oy), r, alpha=0.5, color="gray"))

    robot_plot, = ax.plot([], [], "ro", ms=10, label="Robot")
    direction_plot, = ax.plot([], [], "r-", lw=2)
    history_plot, = ax.plot([], [], "b-", lw=2, label="Actual Path")
    best_path_plot, = ax.plot([], [], "m-", lw=3, label="Best Trajectory")

    candidate_collection = LineCollection(
        [], colors="gray", linewidths=0.5, alpha=0.25
    )
    ax.add_collection(candidate_collection)

    ax.legend(loc="lower right")

    def update(frame):

        goal_distance = np.hypot(GOAL[0] - robot.x, GOAL[1] - robot.y)

        if goal_distance < GOAL_TOLERANCE:

            v, w = 0.0, 0.0
            best_traj = np.array([[robot.x, robot.y, robot.yaw]])
            all_trajs = []
            ax.set_title("DWA  —  Goal Reached!")
        else:

            v, w, best_traj, all_trajs = controller.compute_control(robot)

            robot.update(v, w, DT)

            ax.set_title(
                f"Dynamic Window Approach\n"
                f"v = {v:.2f} m/s   w = {w:+.2f} rad/s   "
                f"Dist = {goal_distance:.2f} m"
            )

        if all_trajs:
            segments = [traj[:, :2] for traj in all_trajs]
            candidate_collection.set_segments(segments)
        else:
            candidate_collection.set_segments([])

        best_path_plot.set_data(best_traj[:, 0], best_traj[:, 1])

        trajectory_x.append(robot.x)
        trajectory_y.append(robot.y)
        history_plot.set_data(trajectory_x, trajectory_y)

        robot_plot.set_data([robot.x], [robot.y])

        length = 0.7
        direction_plot.set_data(
            [robot.x, robot.x + length * np.cos(robot.yaw)],
            [robot.y, robot.y + length * np.sin(robot.yaw)]
        )

        return (robot_plot, direction_plot, history_plot,
                best_path_plot, candidate_collection)

    ani = FuncAnimation(fig, update, frames=FRAMES,
                        interval=INTERVAL, blit=False)
    plt.show()


if __name__ == "__main__":
    main()
