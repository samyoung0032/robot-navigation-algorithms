"""用卡尔曼滤波预测动态障碍，再由 DWA 选择速度。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def setup_chinese_font():
    """按优先级挑选系统里可用的中文字体，并关闭负号的 Unicode 渲染。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun",
        "PingFang SC", "Heiti SC", "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC", "Source Han Sans SC",
        "WenQuanYi Micro Hei",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name] + list(
                plt.rcParams.get("font.sans-serif", [])
            )
            print(f"[matplotlib] 已启用中文字体: {name}")
            break
    else:
        print("[matplotlib] ⚠️ 未找到中文字体，图例可能显示为方框")

    plt.rcParams["axes.unicode_minus"] = False


def normalize_angle(angle):
    """把角度规范到 (-pi, pi]。"""
    while angle > np.pi:
        angle -= 2.0 * np.pi
    while angle < -np.pi:
        angle += 2.0 * np.pi
    return angle


def robot_motion(state, control, dt):
    """
    差速机器人运动学一步积分。
    状态: [x, y, yaw, v, w]
    控制: [v_cmd, w_cmd]
    """
    x, y, yaw, v, w = state
    v_cmd, w_cmd = control

    x += v_cmd * np.cos(yaw) * dt
    y += v_cmd * np.sin(yaw) * dt
    yaw += w_cmd * dt
    yaw = normalize_angle(yaw)

    return np.array([x, y, yaw, v_cmd, w_cmd], dtype=float)


def obstacle_true_motion(obs_state, step, dt):
    """
    障碍物真实运动（匀速直线 + 分段轻微机动）。
    状态: [x, y, vx, vy]
    """
    x, y, vx, vy = obs_state

    if 40 < step < 90:
        vx += 0.002
        vy += 0.001
    elif 110 < step < 160:
        vx -= 0.003
        vy += 0.002

    x += vx * dt
    y += vy * dt

    return np.array([x, y, vx, vy], dtype=float)


class KalmanFilterCV:
    def __init__(self, dt, sigma_z=0.25, q=0.1):
        self.dt = dt

        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1]
        ], dtype=float)

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        self.Q = q * np.array([
            [dt**3/3, 0,        dt**2/2, 0],
            [0,       dt**3/3,  0,       dt**2/2],
            [dt**2/2, 0,        dt,      0],
            [0,       dt**2/2,  0,       dt]
        ], dtype=float)

        self.R = np.eye(2) * sigma_z**2
        self.I = np.eye(4)

        self.x = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        self.P = np.diag([1.0, 1.0, 2.0, 2.0])

    def set_initial(self, x0):
        self.x = x0.astype(float)

    def predict(self):
        """KF 预测步。"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy(), self.P.copy()

    def update(self, z):
        """KF 更新步（Joseph 形式保持协方差半正定）。"""
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y

        # Joseph 形式
        A = self.I - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T

        return self.x.copy(), self.P.copy()

    def future_positions(self, horizon_steps):
        """
        根据当前估计状态做恒速外推。
        返回 shape = [N, 2]
        """
        x_temp = self.x.copy()
        pred = []
        for _ in range(horizon_steps):
            x_temp = self.F @ x_temp
            pred.append(x_temp[:2].copy())
        return np.array(pred)


class DWAConfig:
    def __init__(self):
        self.max_speed = 1.0
        self.min_speed = 0.0
        self.max_yaw_rate = 1.0

        self.max_accel = 0.4
        self.max_delta_yaw_rate = 1.2

        self.v_resolution = 0.05
        self.yaw_rate_resolution = 0.1

        self.dt = 0.1
        self.predict_time = 2.0

        self.to_goal_cost_gain = 1.2
        self.speed_cost_gain = 0.2
        self.obstacle_cost_gain = 1.8

        self.robot_radius = 0.35
        self.obstacle_radius = 0.35
        self.safe_margin = 0.20

        self.goal_tolerance = 0.35


def calc_dynamic_window(state, config):
    """
    计算动态窗口 [v_min, v_max, w_min, w_max]。
    state = [x, y, yaw, v, w]
    """
    Vs = [
        config.min_speed,
        config.max_speed,
        -config.max_yaw_rate,
        config.max_yaw_rate
    ]

    v, w = state[3], state[4]
    Vd = [
        v - config.max_accel * config.dt,
        v + config.max_accel * config.dt,
        w - config.max_delta_yaw_rate * config.dt,
        w + config.max_delta_yaw_rate * config.dt
    ]

    dw = [
        max(Vs[0], Vd[0]),
        min(Vs[1], Vd[1]),
        max(Vs[2], Vd[2]),
        min(Vs[3], Vd[3])
    ]
    return dw


def predict_trajectory(state, v, w, config):
    """预测机器人轨迹，返回 shape = [N, 5]。"""
    traj = [state.copy()]
    temp = state.copy()
    time = 0.0
    while time <= config.predict_time:
        temp = robot_motion(temp, [v, w], config.dt)
        traj.append(temp.copy())
        time += config.dt
    return np.array(traj)


def calc_to_goal_cost(traj, goal):
    """终点到目标的距离代价。"""
    dx = goal[0] - traj[-1, 0]
    dy = goal[1] - traj[-1, 1]
    return np.hypot(dx, dy)


def calc_obstacle_cost_dynamic(traj, obs_pred, config):
    """
    动态障碍代价。
    traj:     [N, 5]
    obs_pred: [M, 2]  障碍物未来预测位置
    按时间同步比较机器人轨迹点和障碍物预测点
    """
    n = min(len(traj) - 1, len(obs_pred))

    min_r = float("inf")
    collision_dist = (config.robot_radius + config.obstacle_radius
                      + config.safe_margin)

    for i in range(n):
        rx, ry = traj[i + 1, 0], traj[i + 1, 1]
        ox, oy = obs_pred[i, 0], obs_pred[i, 1]
        d = np.hypot(rx - ox, ry - oy)

        if d <= collision_dist:
            return float("inf")

        if d < min_r:
            min_r = d

    if min_r == float("inf"):
        return float("inf")

    return 1.0 / min_r


def dwa_control(state, config, goal, obs_pred):
    """
    DWA 主循环：采样 (v, w) → 打分 → 取最优。
    返回 (best_u, best_traj)
    """
    dw = calc_dynamic_window(state, config)

    best_u = np.array([0.0, 0.0])
    best_traj = np.array([state.copy()])
    min_cost = float("inf")

    v_range = np.arange(dw[0], dw[1] + 1e-6, config.v_resolution)
    w_range = np.arange(dw[2], dw[3] + 1e-6, config.yaw_rate_resolution)

    if len(v_range) == 0:
        v_range = np.array([state[3]])
    if len(w_range) == 0:
        w_range = np.array([state[4]])

    for v in v_range:
        for w in w_range:
            traj = predict_trajectory(state, v, w, config)

            to_goal_cost = config.to_goal_cost_gain * calc_to_goal_cost(traj, goal)
            speed_cost = config.speed_cost_gain * (config.max_speed - traj[-1, 3])
            obs_cost = config.obstacle_cost_gain * calc_obstacle_cost_dynamic(
                traj, obs_pred, config
            )

            final_cost = to_goal_cost + speed_cost + obs_cost

            if final_cost < min_cost:
                min_cost = final_cost
                best_u = np.array([v, w], dtype=float)
                best_traj = traj

    return best_u, best_traj


def run_simulation(config, robot_state0, goal, obs_true0, kf,
                   steps, obs_predict_steps, seed=7):
    """
    主仿真循环。返回 dict, 包含每帧的机器人/障碍物/KF/最优轨迹。

    说明:
        * 每帧只调用一次 dwa_control（原代码在 update 里还重复调用了一次）
        * 一旦到达目标, 后续帧冻结显示（复用上一帧数据）
    """
    np.random.seed(seed)

    robot_state = robot_state0.copy()
    obs_true = obs_true0.copy()
    arrived = False

    robot_hist = []
    obs_hist = []
    meas_hist = []
    kf_hist = []
    kf_pred_hist = []
    best_traj_hist = []
    arrived_hist = []

    for frame in range(steps):
        if not arrived:

            obs_true = obstacle_true_motion(obs_true, frame, config.dt)

            z = obs_true[:2] + np.random.normal(0, 0.28, size=2)

            kf.predict()
            kf.update(z)
            kf_est = kf.x.copy()
            obs_pred = kf.future_positions(obs_predict_steps)

            u, best_traj = dwa_control(robot_state, config, goal, obs_pred)

            robot_state = robot_motion(robot_state, u, config.dt)

            if np.hypot(robot_state[0] - goal[0],
                        robot_state[1] - goal[1]) < config.goal_tolerance:
                arrived = True

        else:

            kf_est = kf_hist[-1]
            obs_pred = kf_pred_hist[-1]
            best_traj = best_traj_hist[-1]
            z = meas_hist[-1]

        robot_hist.append(robot_state.copy())
        obs_hist.append(obs_true.copy())
        meas_hist.append(np.asarray(z, dtype=float).copy())
        kf_hist.append(kf_est.copy())
        kf_pred_hist.append(obs_pred.copy())
        best_traj_hist.append(best_traj.copy())
        arrived_hist.append(arrived)

    return {
        "robot":     np.asarray(robot_hist),
        "obs_true":  np.asarray(obs_hist),
        "meas":      np.asarray(meas_hist),
        "kf_est":    np.asarray(kf_hist),
        "kf_pred":   kf_pred_hist,
        "best_traj": best_traj_hist,
        "arrived":   arrived_hist,
    }


def play_animation(data, config, goal):
    """用 run_simulation() 返回的历史数据播放动画。"""
    T = len(data["robot"])

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title("卡尔曼滤波 + DWA 动态避障动画")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlim(-1, 12)
    ax.set_ylim(-2, 9)

    robot_path_line, = ax.plot([], [], lw=2, label="机器人轨迹")
    robot_point,     = ax.plot([], [], "o", ms=8, label="机器人")
    robot_heading = ax.quiver([], [], [], [], angles='xy',
                              scale_units='xy', scale=1, width=0.004)

    best_traj_line, = ax.plot([], [], "--", lw=2, label="DWA 最优轨迹")
    goal_point,     = ax.plot(goal[0], goal[1], "*", ms=14, label="目标点")

    obs_true_line,  = ax.plot([], [], lw=2, label="障碍物真实轨迹")
    obs_true_point, = ax.plot([], [], "o", ms=8, label="障碍物真实位置")

    meas_scatter = ax.scatter([], [], s=18, alpha=0.35, label="测量值")
    meas_point,  = ax.plot([], [], "x", ms=9, mew=2, label="当前测量")

    kf_line,      = ax.plot([], [], lw=2, label="KF 估计轨迹")
    kf_point,     = ax.plot([], [], "s", ms=7, label="KF 当前估计")
    kf_pred_line, = ax.plot([], [], ":", lw=2.5, label="KF 未来预测")

    robot_circle = plt.Circle((0, 0), config.robot_radius, fill=False, lw=2)
    obs_circle = plt.Circle((0, 0), config.obstacle_radius, fill=False, lw=2)
    ax.add_patch(robot_circle)
    ax.add_patch(obs_circle)

    ax.legend(loc="upper left", fontsize=8, ncol=2,
              framealpha=0.85, borderpad=0.6, labelspacing=0.4,
              columnspacing=1.0)

    info_text = ax.text(
        0.98, 0.02, "", transform=ax.transAxes,
        va="bottom", ha="right", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white",
                  alpha=0.85, edgecolor="gray")
    )

    artists = (
        robot_path_line, robot_point, best_traj_line, robot_heading,
        goal_point,
        obs_true_line, obs_true_point,
        meas_scatter, meas_point,
        kf_line, kf_point, kf_pred_line,
        robot_circle, obs_circle, info_text,
    )

    def init():
        robot_path_line.set_data([], [])
        robot_point.set_data([], [])
        best_traj_line.set_data([], [])

        obs_true_line.set_data([], [])
        obs_true_point.set_data([], [])

        kf_line.set_data([], [])
        kf_point.set_data([], [])
        kf_pred_line.set_data([], [])

        meas_scatter.set_offsets(np.empty((0, 2)))
        meas_point.set_data([], [])

        info_text.set_text("")

        robot_heading.set_offsets(np.empty((0, 2)))
        robot_heading.set_UVC(np.array([]), np.array([]))

        return artists

    def update(frame):

        robot_arr = data["robot"][:frame + 1]
        obs_arr   = data["obs_true"][:frame + 1]
        meas_arr  = data["meas"][:frame + 1]
        kf_arr    = data["kf_est"][:frame + 1]

        robot_now   = data["robot"][frame]
        obs_now     = data["obs_true"][frame]
        z_now       = data["meas"][frame]
        kf_now      = data["kf_est"][frame]
        obs_pred    = data["kf_pred"][frame]
        best_traj   = data["best_traj"][frame]
        arrived_now = data["arrived"][frame]

        robot_path_line.set_data(robot_arr[:, 0], robot_arr[:, 1])
        robot_point.set_data([robot_now[0]], [robot_now[1]])
        best_traj_line.set_data(best_traj[:, 0], best_traj[:, 1])

        robot_heading.set_offsets(np.array([[robot_now[0], robot_now[1]]]))
        robot_heading.set_UVC(
            np.array([0.6 * np.cos(robot_now[2])]),
            np.array([0.6 * np.sin(robot_now[2])])
        )
        robot_circle.center = (robot_now[0], robot_now[1])

        obs_true_line.set_data(obs_arr[:, 0], obs_arr[:, 1])
        obs_true_point.set_data([obs_now[0]], [obs_now[1]])
        obs_circle.center = (obs_now[0], obs_now[1])

        meas_scatter.set_offsets(meas_arr[:, :2])
        meas_point.set_data([z_now[0]], [z_now[1]])

        kf_line.set_data(kf_arr[:, 0], kf_arr[:, 1])
        kf_point.set_data([kf_now[0]], [kf_now[1]])
        kf_pred_line.set_data(obs_pred[:, 0], obs_pred[:, 1])

        info_text.set_text(
            f"帧: {frame}\n"
            f"机器人: ({robot_now[0]:.2f}, {robot_now[1]:.2f})  "
            f"yaw={robot_now[2]:.2f}\n"
            f"控制: v={robot_now[3]:.2f} m/s, w={robot_now[4]:.2f} rad/s\n"
            f"障碍物估计: ({kf_now[0]:.2f}, {kf_now[1]:.2f}) m  "
            f"v=({kf_now[2]:.2f}, {kf_now[3]:.2f}) m/s\n"
            f"距目标: {np.hypot(robot_now[0]-goal[0], robot_now[1]-goal[1]):.2f} m"
            f"{'   ✅ 已到达' if arrived_now else ''}"
        )

        return artists

    anim = FuncAnimation(
        fig, update, frames=T,
        init_func=init, interval=80, blit=False, repeat=False
    )

    plt.show()

    return anim


def main():
    setup_chinese_font()

    config = DWAConfig()

    robot_state0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    goal         = np.array([10.0, 6.0], dtype=float)
    obs_true0    = np.array([3.0, -0.5, 0.22, 0.16], dtype=float)

    kf = KalmanFilterCV(dt=config.dt, sigma_z=0.28, q=0.12)
    kf.set_initial(np.array([3.0, -0.5, 0.0, 0.0], dtype=float))

    steps = 220
    obs_predict_steps = int(config.predict_time / config.dt) + 1

    print("[sim] 开始仿真 ...")
    data = run_simulation(
        config, robot_state0, goal, obs_true0, kf,
        steps=steps, obs_predict_steps=obs_predict_steps, seed=7
    )
    print(f"[sim] 仿真完成, 共 {steps} 帧; 是否到达: {any(data['arrived'])}")

    play_animation(data, config, goal)


if __name__ == "__main__":
    main()
