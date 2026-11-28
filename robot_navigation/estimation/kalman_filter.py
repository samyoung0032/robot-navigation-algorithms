"""二维匀速卡尔曼滤波和未来位置预测。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

DT              = 0.1      # 采样周期 (s)
STEPS           = 200
PREDICT_HORIZON = 20
SIGMA_Z         = 0.35     # 测量噪声标准差 (m)
Q_ACC           = 0.08
SEED            = 42
INTERVAL_MS     = 80       # 动画帧间隔 (ms)


def build_kf_matrices(dt, q, sigma_z):
    """
    构建线性卡尔曼滤波所需的四个矩阵。

    状态转移矩阵 F: 匀速直线运动 (CV) 模型
    观测矩阵     H: 只观测位置 (x, y)
    过程噪声     Q: 由白噪声加速度模型推导 (连续时间积分)
    观测噪声     R: 各向同性高斯白噪声

    返回: F, H, Q, R
    """

    F = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1],
    ], dtype=float)

    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ], dtype=float)

    Q = q * np.array([
        [dt**3 / 3, 0,         dt**2 / 2, 0],
        [0,         dt**3 / 3, 0,         dt**2 / 2],
        [dt**2 / 2, 0,         dt,        0],
        [0,         dt**2 / 2, 0,         dt],
    ], dtype=float)

    R = np.eye(2) * sigma_z**2

    return F, H, Q, R


def run_simulation(steps, dt, sigma_z, F, H, Q, R, seed=SEED):
    """
    生成真实轨迹、带噪测量值, 并逐步执行卡尔曼滤波。

    返回:
        true_states  (steps, 4)  真实状态序列
        measurements (steps, 2)  含噪测量序列
        kf_estimates (steps, 4)  卡尔曼滤波估计序列
    """
    rng = np.random.default_rng(seed)

    x_true = np.array([0.0, 0.0, 0.55, 0.18])
    x_hat  = np.array([0.0, 0.0, 0.0, 0.0])
    P      = np.diag([1.0, 1.0, 2.0, 2.0])
    I4     = np.eye(4)

    true_states  = np.empty((steps, 4))
    measurements = np.empty((steps, 2))
    kf_estimates = np.empty((steps, 4))

    for k in range(steps):

        if 50 < k < 90:
            x_true[2] += 0.003
            x_true[3] += 0.001
        elif 120 < k < 160:
            x_true[2] -= 0.002
            x_true[3] += 0.002

        x_true[0] += x_true[2] * dt
        x_true[1] += x_true[3] * dt

        z = H @ x_true + rng.normal(0.0, sigma_z, size=2)

        x_pred = F @ x_hat
        P_pred = F @ P @ F.T + Q

        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R

        K = np.linalg.solve(S.T, (P_pred @ H.T).T).T

        x_hat = x_pred + K @ y

        # Joseph 形式协方差更新: 数值上更稳定, 保证 P 半正定
        A = I4 - K @ H
        P = A @ P_pred @ A.T + K @ R @ K.T

        true_states[k]  = x_true
        measurements[k] = z
        kf_estimates[k] = x_hat

    return true_states, measurements, kf_estimates


def predict_future_trajectory(x0, F, horizon):
    """
    给定当前状态 x0, 用状态转移矩阵纯预测未来 horizon 步的位置。

    返回: (horizon, 2) 的 xy 坐标数组
    """
    traj = np.empty((horizon, 2))
    x = x0.copy()
    for i in range(horizon):
        x = F @ x
        traj[i, 0] = x[0]
        traj[i, 1] = x[1]
    return traj


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    F, H, Q, R = build_kf_matrices(DT, Q_ACC, SIGMA_Z)
    true_states, measurements, kf_estimates = run_simulation(
        STEPS, DT, SIGMA_Z, F, H, Q, R, seed=SEED
    )

    future_preds = np.stack([
        predict_future_trajectory(kf_estimates[k], F, PREDICT_HORIZON)
        for k in range(STEPS)
    ])

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_title("卡尔曼滤波: 动态障碍物跟踪动画", fontsize=13)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, ls="--", alpha=0.5)

    all_x = np.concatenate([true_states[:, 0], measurements[:, 0]])
    all_y = np.concatenate([true_states[:, 1], measurements[:, 1]])
    xmin, xmax = all_x.min(), all_x.max()
    ymin, ymax = all_y.min(), all_y.max()
    x_pad = 0.05 * (xmax - xmin + 1e-6)
    y_pad = 0.05 * (ymax - ymin + 1e-6)
    ax.set_xlim(xmin - x_pad, xmax + x_pad)
    ax.set_ylim(ymin - y_pad, ymax + y_pad)

    ax.set_aspect("equal", adjustable="box")

    true_line,   = ax.plot([], [], lw=2,   color="tab:blue",   label="真实轨迹")
    est_line,    = ax.plot([], [], lw=2,   color="tab:green",  label="KF 估计轨迹")
    pred_line,   = ax.plot([], [], '--', lw=2, color="tab:red", label="未来预测")
    meas_scatter = ax.scatter([], [], s=20, alpha=0.35, color="tab:orange",
                              label="测量值")
    true_point,  = ax.plot([], [], 'o', ms=8, color="tab:blue",  label="真实位置")
    meas_point,  = ax.plot([], [], 'x', ms=9, mew=2, color="tab:orange",
                           label="当前测量")
    est_point,   = ax.plot([], [], 's', ms=7, color="tab:green",
                           label="当前 KF 估计")

    info_text = ax.text(
        0.98, 0.02, "", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )

    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)

    _ARTISTS = (
        true_line, est_line, pred_line,
        meas_scatter, true_point, meas_point, est_point,
        info_text,
    )

    def init():
        """动画初始化: 清空所有图元。"""
        true_line.set_data([], [])
        est_line.set_data([], [])
        pred_line.set_data([], [])
        true_point.set_data([], [])
        meas_point.set_data([], [])
        est_point.set_data([], [])
        meas_scatter.set_offsets(np.empty((0, 2)))
        info_text.set_text("")
        return _ARTISTS

    def update(frame):
        """动画更新: 绘制到第 frame 帧为止的所有信息。"""

        true_xy = true_states[:frame + 1, :2]
        meas_xy = measurements[:frame + 1, :2]
        est_xy  = kf_estimates[:frame + 1, :2]

        true_line.set_data(true_xy[:, 0], true_xy[:, 1])
        est_line.set_data(est_xy[:, 0], est_xy[:, 1])
        meas_scatter.set_offsets(meas_xy)

        true_point.set_data([true_states[frame, 0]],  [true_states[frame, 1]])
        meas_point.set_data([measurements[frame, 0]], [measurements[frame, 1]])
        est_point.set_data([kf_estimates[frame, 0]],  [kf_estimates[frame, 1]])

        pred_xy = future_preds[frame]
        pred_line.set_data(pred_xy[:, 0], pred_xy[:, 1])

        ex, ey, evx, evy = kf_estimates[frame]
        tx, ty, tvx, tvy = true_states[frame]
        pos_err = np.hypot(ex - tx, ey - ty)

        info_text.set_text(
            f"帧: {frame:3d}\n"
            f"KF 估计位置: ({ex:5.2f}, {ey:5.2f}) m\n"
            f"KF 估计速度: ({evx:5.2f}, {evy:5.2f}) m/s\n"
            f"位置误差:    {pos_err:5.3f} m"
        )

        return _ARTISTS

    anim = FuncAnimation(
        fig,
        update,
        frames=STEPS,
        init_func=init,
        interval=INTERVAL_MS,
        blit=False,
        repeat=False,
    )

    _anim_ref = anim

    plt.show()


if __name__ == "__main__":
    main()
