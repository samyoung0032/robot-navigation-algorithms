"""使用航向 PID 和距离比例控制到达目标。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque

DT = 0.05                    # 仿真步长 (s)
FRAMES = 2000
INTERVAL = 30                # 每帧间隔 (ms)，≈33 FPS
MAX_TRAJ_LEN = 3000

WORLD_SIZE = 10
ARROW_LENGTH = 0.8           # 机器人朝向线长度 (m)

GOAL_X, GOAL_Y = 8.0, 6.0
GOAL_TOLERANCE = 0.15        # 距目标小于此距离即视为到达 (m)

MAX_V = 1.2                  # 线速度上限 (m/s)
MAX_W = 2.5                  # 角速度上限 (rad/s)

K_V = 0.8

KP = 2.0
KI = 0.02
KD = 0.35
INTEGRAL_LIMIT = 2.0         # 积分限幅，防止积分饱和


def normalize_angle(angle):
    """
    将任意角度归一化到 [-pi, pi]。
    利用取模运算比 while 循环高效，适合高频调用。
    例：350° 与 10° 的差值，正确误差是 -20°，而不是 340°。
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Robot:
    """
   差速驱动机器人，状态为 (x, y, yaw)。
   采用最基础的欧拉前向积分模型：
       x_{t+1}   = x_t + v * cos(yaw) * dt
       y_{t+1}   = y_t + v * sin(yaw) * dt
       yaw_{t+1} = yaw_t + w * dt
   """

    def __init__(self, x = 0.0, y = 0.0, yaw = 0.0):
        self.x = x  # 全局 X 坐标 (m)
        self.y = y  # 全局 Y 坐标 (m)
        self.yaw = yaw

    def update(self, v, w, dt):
        """
        按差速运动模型推进一步。

        参数
        ----
        v  : 线速度 (m/s)，正值前进
        w  : 角速度 (rad/s)，正值逆时针
        dt : 时间步长 (s)
        """

        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt

        self.yaw = normalize_angle(self.yaw + w * dt)


class PIDController:
    """
    标准位置式 PID 控制器。
    输出：u = Kp*e + Ki*∫e dt + Kd*de/dt

    特性：
      - 内部维护积分项和上一次误差
      - 积分限幅（Anti-windup），防止积分无限累加
      - 提供 reset() 用于切换新目标时清空内部状态
    """

    def __init__(self, kp, ki, kd, integral_limit=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit

        self.integral = 0.0
        self.last_error = 0.0

    def compute(self, error, dt):
        """输入当前误差和 dt，输出 PID 控制量。"""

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
        """重置内部状态，用于到达目标或切换新目标。"""
        self.integral = 0.0
        self.last_error = 0.0


class PIDNavigationController:
    """
    面向目标点的导航控制器：
      - 用 PID 计算角速度 ω（消除航向误差）
      - 用距离比例计算线速度 v（远快近慢）
      - 航向误差大时减速，先转向再前进
      - 到达目标后输出 (0, 0)
    """
    def __init__(self, goal_x, goal_y, pid):
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.pid = pid
        self.arrived = False

    def compute_control(self, robot, dt):
        """
        输入当前机器人状态，输出 (v, w)。

        返回
        ----
        v, w : 线速度、角速度
        distance : 当前到目标的距离（用于显示）
        yaw_error : 当前航向误差（用于显示）
        """

        dx = self.goal_x - robot.x
        dy = self.goal_y - robot.y
        distance = np.hypot(dx, dy)

        if distance < GOAL_TOLERANCE:
            self.arrived = True
            self.pid.reset()
            return 0.0, 0.0, distance, 0.0

        target_yaw = np.arctan2(dy, dx)

        yaw_error = normalize_angle(target_yaw - robot.yaw)

        w = self.pid.compute(yaw_error, dt)
        w = np.clip(w, -MAX_W, MAX_W)

        v = K_V * distance
        v = min(v, MAX_V)

        v = v * max(0.0, np.cos(yaw_error))

        return v, w, distance, yaw_error


def main():
    robot = Robot(x=0.0, y=0.0, yaw=0.0)

    pid = PIDController(kp=KP, ki=KI, kd=KD, integral_limit=INTEGRAL_LIMIT)
    controller = PIDNavigationController(GOAL_X, GOAL_Y, pid)

    trajectory_x = deque(maxlen=MAX_TRAJ_LEN)
    trajectory_y = deque(maxlen=MAX_TRAJ_LEN)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.set_xlim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_ylim(-WORLD_SIZE, WORLD_SIZE)
    ax.set_aspect("equal")
    ax.grid()
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_title("PID Controller")

    ax.plot(GOAL_X, GOAL_Y, "g*", markersize=18, label="Goal")

    robot_point, = ax.plot([], [], "ro", markersize=10, label="Robot")

    direction_line, = ax.plot([], [], "r-", linewidth=2)

    trajectory_line, = ax.plot([], [], "b-", linewidth=1.5, label="Trajectory")

    target_line, = ax.plot([], [], "g--", linewidth=1.0, alpha=0.7)

    ax.legend(loc="lower right")

    def update(frame):
        """
        frame : 当前帧号，由 FuncAnimation 自动传入。
        """

        v, w, distance, yaw_error = controller.compute_control(robot, DT)

        robot.update(v, w, DT)

        trajectory_x.append(robot.x)
        trajectory_y.append(robot.y)

        robot_point.set_data([robot.x], [robot.y])

        direction_x = robot.x + ARROW_LENGTH * np.cos(robot.yaw)
        direction_y = robot.y + ARROW_LENGTH * np.sin(robot.yaw)
        direction_line.set_data(
            [robot.x, direction_x],
            [robot.y, direction_y]
        )

        trajectory_line.set_data(trajectory_x, trajectory_y)

        target_line.set_data([robot.x, GOAL_X], [robot.y, GOAL_Y])

        if controller.arrived:
            ax.set_title(
                f"PID Controller  —  Goal Reached!\n"
                f"Steps = {frame}   Final Position = "
                f"({robot.x:.2f}, {robot.y:.2f})"
            )
        else:
            ax.set_title(
                f"PID Controller\n"
                f"Dist = {distance:.2f} m   "
                f"YawErr = {np.degrees(yaw_error):+.1f}°   "
                f"v = {v:.2f} m/s   w = {w:+.2f} rad/s"
            )

        return robot_point, direction_line, trajectory_line, target_line

    ani = FuncAnimation(
        fig,
        update,
        frames=FRAMES,
        interval=INTERVAL,
        blit=False
    )

    plt.show()


if __name__ == "__main__":
    main()
