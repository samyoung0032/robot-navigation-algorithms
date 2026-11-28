"""用五次多项式对几何路径进行时间参数化。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch

P0 = np.array([0.0, 0.0])
P1 = np.array([1.5, 5.0])
P2 = np.array([6.5, 5.0])
P3 = np.array([8.0, 0.0])
CTRL = np.stack([P0, P1, P2, P3])


def bezier(P0, P1, P2, P3, s):
    """三次 Bezier 位置"""
    s = np.asarray(s, dtype=float)
    u = 1.0 - s
    return ((u**3)[..., None] * P0
            + (3*u**2*s)[..., None] * P1
            + (3*u*s**2)[..., None] * P2
            + (s**3)[..., None] * P3)


def bezier_ds(P0, P1, P2, P3, s):
    """位置对参数 s 的一阶导 dB/ds（几何切向量）"""
    s = np.asarray(s, dtype=float)
    u = 1.0 - s
    return ((3*u**2)[..., None] * (P1 - P0)
            + (6*u*s)[..., None] * (P2 - P1)
            + (3*s**2)[..., None] * (P3 - P2))


def bezier_ds2(P0, P1, P2, P3, s):
    """位置对参数 s 的二阶导 d²B/ds²"""
    s = np.asarray(s, dtype=float)
    u = 1.0 - s
    return ((6*u)[..., None] * (P2 - 2*P1 + P0)
            + (6*s)[..., None] * (P3 - 2*P2 + P1))


def quintic_coeffs(s0, v0, a0, sT, vT, aT, T):
    A = np.array([
        [1, 0,    0,      0,       0,        0],
        [0, 1,    0,      0,       0,        0],
        [0, 0,    2,      0,       0,        0],
        [1, T,  T**2,   T**3,    T**4,     T**5],
        [0, 1,  2*T,  3*T**2,  4*T**3,   5*T**4],
        [0, 0,    2,    6*T,  12*T**2,  20*T**3],
    ])
    b = np.array([s0, v0, a0, sT, vT, aT], dtype=float)
    return np.linalg.solve(A, b)


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    T = 4.0
    coeff_s = quintic_coeffs(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, T)

    N = 600
    t_values = np.linspace(0, T, N)

    s_t   = (coeff_s[0] + coeff_s[1]*t_values + coeff_s[2]*t_values**2
             + coeff_s[3]*t_values**3 + coeff_s[4]*t_values**4
             + coeff_s[5]*t_values**5)
    ds_t  = (coeff_s[1] + 2*coeff_s[2]*t_values + 3*coeff_s[3]*t_values**2
             + 4*coeff_s[4]*t_values**3 + 5*coeff_s[5]*t_values**4)
    dds_t = (2*coeff_s[2] + 6*coeff_s[3]*t_values
             + 12*coeff_s[4]*t_values**2 + 20*coeff_s[5]*t_values**3)

    pos_t = bezier(P0, P1, P2, P3, s_t)

    dBs_t = bezier_ds(P0, P1, P2, P3, s_t)
    d2Bs_t = bezier_ds2(P0, P1, P2, P3, s_t)

    # 时间导数（链式法则）：

    vel_t = dBs_t * ds_t[:, None]
    acc_t = d2Bs_t * (ds_t**2)[:, None] + dBs_t * dds_t[:, None]

    speed_t = np.linalg.norm(vel_t, axis=1)
    accel_t = np.linalg.norm(acc_t, axis=1)

    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.25)

    axL = fig.add_subplot(gs[0, 0])
    axL.set_xlim(-1.0, 9.0)
    axL.set_ylim(-1.5, 6.0)
    axL.set_aspect("equal")
    axL.set_xlabel("X")
    axL.set_ylabel("Y")
    axL.set_title("平面曲线运动：Bezier 路径 + 五次多项式时间律")
    axL.grid(True, alpha=0.4)

    axL.plot(CTRL[:, 0], CTRL[:, 1], "--o", color="lightgray",
             markerfacecolor="white", markersize=7, label="控制多边形")

    axL.plot(pos_t[:, 0], pos_t[:, 1], color="lightgray", lw=6,
             alpha=0.5, zorder=1)

    line_curve, = axL.plot([], [], lw=2.8, color="tab:blue", zorder=2,
                           label="运动轨迹")
    point_dot,  = axL.plot([], [], "o", color="crimson",
                           ms=14, zorder=6, label="运动点")

    arrow_v = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>",
                              mutation_scale=18, color="tab:green",
                              lw=2.2, zorder=5, label="速度 v")
    arrow_a = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>",
                              mutation_scale=18, color="tab:orange",
                              lw=2.2, zorder=5, label="加速度 a")
    axL.add_patch(arrow_v)
    axL.add_patch(arrow_a)

    text_info = axL.text(0.02, 0.98, "", transform=axL.transAxes,
                         va="top", ha="left", fontsize=11,
                         bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    axL.legend(loc="lower right")

    axR1 = fig.add_subplot(gs[0, 1])
    axR2 = axR1.twinx()

    axR1.plot(t_values, speed_t, color="lightgray", lw=1.2)
    axR2.plot(t_values, accel_t, color="lightgray", lw=1.2)

    pad_s = 0.15 * max(speed_t.max(), 1e-6)
    pad_a = 0.15 * max(accel_t.max(), 1e-6)
    axR1.set_ylim(0, speed_t.max() + pad_s)
    axR2.set_ylim(0, accel_t.max() + pad_a)

    axR1.set_xlim(0, T)
    axR1.set_xlabel("时间 t (s)")
    axR1.set_ylabel(r"速率 $\|v(t)\|$", color="tab:green")
    axR2.set_ylabel(r"加速度 $\|a(t)\|$", color="tab:orange")
    axR1.tick_params(axis="y", labelcolor="tab:green")
    axR2.tick_params(axis="y", labelcolor="tab:orange")
    axR1.set_title("速率与加速度大小随时间变化")
    axR1.grid(True, alpha=0.4)

    line_v, = axR1.plot([], [], lw=2.5, color="tab:green", label=r"$\|v\|$")
    dot_v,  = axR1.plot([], [], "o", color="crimson", ms=9, zorder=5)
    line_a, = axR2.plot([], [], lw=2.5, color="tab:orange", label=r"$\|a\|$")
    dot_a,  = axR2.plot([], [], "o", color="crimson", ms=9, zorder=5)

    vline = axR1.axvline(0, color="crimson", lw=1.4, alpha=0.6, ls="--")

    axR1.legend([line_v, line_a], [r"$\|v\|$", r"$\|a\|$"],
                loc="upper right")

    V_SCALE = 0.35
    A_SCALE = 0.25

    def init():
        line_curve.set_data([], [])
        point_dot.set_data([], [])
        arrow_v.set_positions((0, 0), (0, 0))
        arrow_a.set_positions((0, 0), (0, 0))
        line_v.set_data([], [])
        line_a.set_data([], [])
        dot_v.set_data([], [])
        dot_a.set_data([], [])
        vline.set_xdata([0, 0])
        text_info.set_text("")
        return (line_curve, point_dot, arrow_v, arrow_a,
                line_v, line_a, dot_v, dot_a, vline, text_info)

    def update(frame):
        i = frame
        t = t_values[i]

        p   = pos_t[i]
        v   = vel_t[i]
        a   = acc_t[i]
        spd = speed_t[i]
        acc = accel_t[i]

        line_curve.set_data(pos_t[:i+1, 0], pos_t[:i+1, 1])
        point_dot.set_data([p[0]], [p[1]])

        arrow_v.set_positions(p, p + v * V_SCALE)
        arrow_a.set_positions(p, p + a * A_SCALE)

        line_v.set_data(t_values[:i+1], speed_t[:i+1])
        line_a.set_data(t_values[:i+1], accel_t[:i+1])
        dot_v.set_data([t], [spd])
        dot_a.set_data([t], [acc])
        vline.set_xdata([t, t])

        text_info.set_text(
            f"t    = {t:.3f} s\n"
            f"s(t) = {s_t[i]:.3f}\n"
            f"|v|  = {spd:.3f}\n"
            f"|a|  = {acc:.3f}"
        )

        return (line_curve, point_dot, arrow_v, arrow_a,
                line_v, line_a, dot_v, dot_a, vline, text_info)

    anim = FuncAnimation(
        fig, update,
        frames=N,
        init_func=init,
        interval=20,
        blit=False,
        repeat=True,
    )

    fig.subplots_adjust(
        left=0.07, right=0.93,
        top=0.93, bottom=0.10,
        wspace=0.30, hspace=0.35
    )
    plt.show()


if __name__ == "__main__":
    main()
