"""人工势场生成期望航向，PID 控制机器人转向。"""

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

DT = 0.05
FRAMES = 2000
INTERVAL = 10
WORLD_SIZE = 20

MAX_V = 1.2                 # 最大线速度 (m/s)
MAX_W = 2.5                 # 最大角速度 (rad/s)

GOAL_X, GOAL_Y = 19.0, 19.0
GOAL_TOLERANCE = 0.25       # 距目标小于此距离视为到达 (m)

K_ATT = 1.0
K_REP = 3.0
D0 = 2.5                    # 斥力影响半径 (m)

K_V = 0.6
V_MIN = 0.1

KP = 2.0
KI = 0.02
KD = 0.3
INTEGRAL_LIMIT = 2.0


def normalize_angle(angle):
    """将角度限制到 [-pi, pi]"""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class Robot:
    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw

    def update(self, v, w, dt):
        """欧拉积分更新位姿"""
        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt
        self.yaw = normalize_angle(self.yaw + w * dt)


class PIDController:
    def __init__(self, kp, ki, kd, integral_limit=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.last_error = 0.0

    def compute(self, error, dt):

        self.integral += error * dt
        self.integral = np.clip(self.integral,
                                -self.integral_limit,
                                self.integral_limit)

        p = self.kp * error
        i = self.ki * self.integral
        d = self.kd * (error - self.last_error) / dt if dt > 0 else 0.0

        self.last_error = error
        return p + i + d

    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0


class APFController:
    """
    人工势场控制器。

    输入：机器人状态、目标点、障碍物列表
    输出：合力方向 → 期望朝向 → PID 角速度 + 距离比例线速度
    """
    def __init__(self, goal_x, goal_y, obstacles,
                 k_att = 1.0, k_rep = 3.0, d0 = 2.5,
                 k_v=0.6, v_min=0.1,
                 max_v = 1.2, max_w = 2.5,
                 goal_tolerance = 0.25):
        self.goal_x = goal_x
        self.goal_y = goal_y

        self.obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 2)

        self.k_att = k_att
        self.k_rep = k_rep
        self.d0 = d0

        self.k_v = k_v
        self.v_min = v_min
        self.max_v = max_v
        self.max_w = max_w
        self.goal_tolerance = goal_tolerance

        self.pid = PIDController(KP, KI, KD, INTEGRAL_LIMIT)
        self.arrived = False

    def attractive_force(self, robot):
        """F_att = k_att * (goal - pos)"""
        fx = self.k_att * (self.goal_x - robot.x)
        fy = self.k_att * (self.goal_y - robot.y)
        return np.array([fx, fy])

    def repulsive_force(self, robot):
        """
        对每个障碍物：
          如果距离 d <= d0：
            F_rep_mag = k_rep * (1/d - 1/d0) / d^2
            方向：从障碍物指向机器人（即 (robot - obs)/d）
        """
        F_rep = np.zeros(2)
        for ox, oy in self.obstacles:
            dx = robot.x - ox
            dy = robot.y - oy
            d = np.hypot(dx, dy)

            if d > self.d0 or d < 1e-6:
                continue

            ux = dx / d
            uy = dy / d

            mag = self.k_rep * (1.0 / d - 1.0 / self.d0) / (d ** 2)
            F_rep[0] += mag * ux
            F_rep[1] += mag * uy

        return F_rep

    def total_force(self, robot):
        F_att = self.attractive_force(robot)
        F_rep = self.repulsive_force(robot)
        return F_att, F_rep, F_att + F_rep

    def compute_control(self, robot, dt):
        """
        返回 (v, w, F_att, F_rep, F_total, distance)
        """

        dx_g = self.goal_x - robot.x
        dy_g = self.goal_y - robot.y
        distance = np.hypot(dx_g, dy_g)

        F_att, F_rep, F_total = self.total_force(robot)
        if distance < self.goal_tolerance:
            self.arrived = True
            self.pid.reset()
            return 0.0, 0.0, F_att, F_rep, F_total, distance

        if np.linalg.norm(F_total) < 1e-6:
            target_yaw = robot.yaw
        else:
            target_yaw = np.arctan2(F_total[1], F_total[0])

        yaw_error = normalize_angle(target_yaw - robot.yaw)
        w = self.pid.compute(yaw_error, dt)
        w = np.clip(w, -self.max_w, self.max_w)

        v = self.k_v * distance
        v = min(v, self.max_v)
        v = max(v, self.v_min)
        v = v * max(0.0, np.cos(yaw_error))

        return v, w, F_att, F_rep, F_total, distance


def main():
    robot = Robot(x=0.0, y=0.0, yaw=0.0)

    obstacles = np.array([
        [3.0, 1.5],
        [4.0, 4.0],
        [5.5, 2.0],
        [6.0, 5.0],
        [2.0, 3.0],
        [10.0, 8.0],
        [11.0, 14.0],
        [13.0, 17.0],
        [18.0, 15.0],
    ])

    controller = APFController(
        goal_x=GOAL_X, goal_y=GOAL_Y,
        obstacles=obstacles,
        k_att=K_ATT, k_rep=K_REP, d0=D0,
        k_v=K_V, v_min=V_MIN,
        max_v=MAX_V, max_w=MAX_W,
        goal_tolerance=GOAL_TOLERANCE
    )

    trajectory_x = deque(maxlen=3000)
    trajectory_y = deque(maxlen=3000)

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_xlim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_ylim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_aspect("equal")
    ax.grid()
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_title("APF Controller")

    ax.plot(GOAL_X, GOAL_Y, "g*", ms=20, label="Goal")

    for ox, oy in obstacles:

        ax.add_patch(plt.Circle((ox, oy), D0, color="gray",
                                alpha=0.15, zorder=1))

        ax.plot(ox, oy, "ko", ms=14, label="Obstacle" if ox == obstacles[0, 0] else "")

    robot_point, = ax.plot([], [], "ro", ms=10, label="Robot")
    direction_line, = ax.plot([], [], "r-", lw=2)
    trajectory_line, = ax.plot([], [], "b-", lw=1.5, label="Trajectory")

    force_att_arrow = ax.arrow(0, 0, 0, 0, color="limegreen",
                               width=0.05, head_width=0.25,
                               length_includes_head=True, zorder=5)
    force_rep_arrow = ax.arrow(0, 0, 0, 0, color="red",
                               width=0.05, head_width=0.25,
                               length_includes_head=True, zorder=5)
    force_tot_arrow = ax.arrow(0, 0, 0, 0, color="blue",
                               width=0.05, head_width=0.25,
                               length_includes_head=True, zorder=5)

    ax.legend(loc="lower right")

    def update(frame):

        v, w, F_att, F_rep, F_total, distance = controller.compute_control(robot, DT)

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

        nonlocal force_att_arrow, force_rep_arrow, force_tot_arrow

        def scale(F, scale=0.3):
            n = np.linalg.norm(F)
            if n < 1e-6:
                return 0.0, 0.0
            return F[0] * scale, F[1] * scale

        force_att_arrow.remove()
        force_rep_arrow.remove()
        force_tot_arrow.remove()

        fx_a, fy_a = scale(F_att)
        fx_r, fy_r = scale(F_rep)
        fx_t, fy_t = scale(F_total)

        force_att_arrow = ax.arrow(robot.x, robot.y, fx_a, fy_a,
                                   color="limegreen", width=0.05,
                                   head_width=0.25,
                                   length_includes_head=True, zorder=5)
        force_rep_arrow = ax.arrow(robot.x, robot.y, fx_r, fy_r,
                                   color="red", width=0.05,
                                   head_width=0.25,
                                   length_includes_head=True, zorder=5)
        force_tot_arrow = ax.arrow(robot.x, robot.y, fx_t, fy_t,
                                   color="blue", width=0.05,
                                   head_width=0.25,
                                   length_includes_head=True, zorder=5)

        if controller.arrived:
            ax.set_title(
                f"APF Controller  —  Goal Reached!\n"
                f"Steps = {frame}   "
                f"Final Pos = ({robot.x:.2f}, {robot.y:.2f})"
            )
        else:
            ax.set_title(
                f"APF Controller\n"
                f"Dist = {distance:.2f} m   "
                f"v = {v:.2f} m/s   w = {w:+.2f} rad/s\n"
                f"|F_att| = {np.linalg.norm(F_att):.2f}   "
                f"|F_rep| = {np.linalg.norm(F_rep):.2f}   "
                f"|F_total| = {np.linalg.norm(F_total):.2f}"
            )

        return (robot_point, direction_line, trajectory_line,
                force_att_arrow, force_rep_arrow, force_tot_arrow)

    ani = FuncAnimation(fig, update, frames=FRAMES,
                        interval=INTERVAL, blit=False)
    plt.show()


if __name__ == "__main__":
    main()
