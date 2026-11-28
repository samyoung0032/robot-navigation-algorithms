"""三次 Bézier 曲线及切向、法向、曲率可视化。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch

P0 = np.array([0.0, 0.0])
P1 = np.array([2.0, 4.0])
P2 = np.array([6.0, 4.0])
P3 = np.array([8.0, 0.0])

CTRL = np.stack([P0, P1, P2, P3])


def cubic_bezier(P0, P1, P2, P3, t):
    """
    三次 Bezier 曲线位置 B(t)。

    数学公式：
        B(t) = (1-t)^3 P0 + 3(1-t)^2 t P1 + 3(1-t) t^2 P2 + t^3 P3
    """

    t = np.asarray(t, dtype=float)
    u = 1.0 - t

    b0, b1 = u ** 3, 3.0 * u ** 2 * t
    b2, b3 = 3.0 * u * t ** 2, t ** 3

    return (b0[..., None] * P0 + b1[..., None] * P1
            + b2[..., None] * P2 + b3[..., None] * P3)


def cubic_bezier_first_derivative(P0, P1, P2, P3, t):
    """
    三次 Bezier 曲线的一阶导数 B'(t)。

    数学公式：
        B'(t) = 3(1-t)^2 (P1-P0) + 6(1-t)t (P2-P1) + 3t^2 (P3-P2)

    几何意义：B'(t) 就是曲线在参数 t 处的切向量（未单位化）。
    """
    t = np.asarray(t, dtype=float)
    u = 1.0 - t

    return ((3.0 * u ** 2)[..., None] * (P1 - P0)
            + (6.0 * u * t)[..., None] * (P2 - P1)
            + (3.0 * t ** 2)[..., None] * (P3 - P2))


def cubic_bezier_second_derivative(P0, P1, P2, P3, t):
    """
    三次 Bezier 曲线的二阶导数 B''(t)。

    数学公式：
        B''(t) = 6(1-t)(P2 - 2P1 + P0) + 6t (P3 - 2P2 + P1)

    其中 (P2 - 2P1 + P0) 与 (P3 - 2P2 + P1) 是“二阶差分”，
    衡量控制点位置的弯曲程度。二阶导数是算曲率的必要输入。
    """
    t = np.asarray(t, dtype=float)
    u = 1.0 - t

    return ((6.0 * u)[..., None] * (P2 - 2 * P1 + P0)
            + (6.0 * t)[..., None] * (P3 - 2 * P2 + P1))


def calculate_curvature(P0, P1, P2, P3, t, eps=1e-10):
    """
    平面参数曲线的曲率 κ(t)。

    数学公式：
        κ(t) = (x' y'' - y' x'') / (x'^2 + y'^2)^{3/2}

    - 分子 (x'y'' - y'x'') 是二维叉积，反映“转向”；
    - 分母是速度模长的三次方，做归一化；
    - κ 的符号：>0 表示左拐，<0 表示右拐；
    - |κ| 越大，曲线在该处弯曲越剧烈。
    """

    d1 = cubic_bezier_first_derivative(P0, P1, P2, P3, t)
    d2 = cubic_bezier_second_derivative(P0, P1, P2, P3, t)

    dx, dy = d1[..., 0], d1[..., 1]
    ddx, ddy = d2[..., 0], d2[..., 1]

    cross = dx * ddy - dy * ddx

    denom = (dx ** 2 + dy ** 2) ** 1.5

    return np.where(denom < eps, 0.0,
                    cross / np.where(denom < eps, 1.0, denom))


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    N = 400
    t_values = np.linspace(0, 1, N)

    curve      = cubic_bezier(P0, P1, P2, P3, t_values)
    tangents   = cubic_bezier_first_derivative(P0, P1, P2, P3, t_values)
    curvatures = calculate_curvature(P0, P1, P2, P3, t_values)

    norms = np.linalg.norm(tangents, axis=1, keepdims=True)

    norms_safe = np.where(norms < 1e-10, 1.0, norms)

    tangent_unit = tangents / norms_safe

    normal_unit = np.stack([-tangent_unit[:, 1], tangent_unit[:, 0]], axis=1)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6),
        gridspec_kw={"width_ratios": [2, 1]}
    )

    ax1.plot(CTRL[:, 0], CTRL[:, 1], "--o", color="gray",
             markerfacecolor="white", label="Control Polygon")

    for i, p in enumerate(CTRL):
        ax1.text(p[0] + 0.1, p[1] + 0.15, f"P{i}", fontsize=12)

    ax1.set_xlim(-0.5, 8.5)
    ax1.set_ylim(-1.5, 5.0)
    ax1.set_aspect("equal")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_title("Cubic Bezier: growth, tangent, normal, osculating circle")
    ax1.grid(True, alpha=0.4)

    line_curve, = ax1.plot([], [], lw=2.8, color="tab:blue", label="Bezier")

    point_dot,  = ax1.plot([], [], "o", color="crimson", ms=9, zorder=5)

    arrow_T = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>",
                              mutation_scale=16, color="tab:blue", lw=2.0)
    arrow_N = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>",
                              mutation_scale=16, color="tab:green", lw=2.0)
    ax1.add_patch(arrow_T)
    ax1.add_patch(arrow_N)

    circle_osc = plt.Circle((0, 0), 0, fill=False,
                            color="tab:red", lw=1.4, alpha=0.7)
    ax1.add_patch(circle_osc)

    text_info = ax1.text(0.02, 0.98, "", transform=ax1.transAxes,
                         va="top", ha="left", fontsize=11,
                         bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax1.legend(loc="lower right")

    ax2.plot(t_values, curvatures, lw=1.0, color="lightgray")

    ax2.axhline(0, ls="--", color="gray", alpha=0.5)
    ax2.set_xlim(0, 1)

    pad = 0.15 * (curvatures.max() - curvatures.min() + 1e-6)
    ax2.set_ylim(curvatures.min() - pad, curvatures.max() + pad)

    ax2.set_xlabel("t")
    ax2.set_ylabel(r"Curvature $\kappa(t)$")
    ax2.set_title("Curvature")
    ax2.grid(True, alpha=0.4)

    curv_trace, = ax2.plot([], [], lw=2.2, color="tab:red")
    curv_dot,   = ax2.plot([], [], "o", color="crimson", ms=8, zorder=5)

    ARROW_LEN = 0.8
    R_MAX_DISPLAY = 12.0

    def init():
        """
        FuncAnimation 初始化回调：把每一帧都会用到的动态元素恢复到“空白状态”。
        返回值必须与 update() 返回的 artist 元组一致，
        否则 blit 模式下可能会残留上一帧的图像。
        """
        line_curve.set_data([], [])
        point_dot.set_data([], [])
        arrow_T.set_positions((0, 0), (0, 0))
        arrow_N.set_positions((0, 0), (0, 0))
        circle_osc.set_center((0, 0))
        circle_osc.set_radius(0)
        circle_osc.set_visible(False)
        text_info.set_text("")
        curv_trace.set_data([], [])
        curv_dot.set_data([], [])
        return (line_curve, point_dot, arrow_T, arrow_N,
                circle_osc, text_info, curv_trace, curv_dot)

    def update(frame):
        """
        每帧更新函数。
        frame 就是当前帧号，直接作为 t_values 的索引 i，
        这样 t 从 0 均匀走到 1，共 N 帧。
        """
        i = frame

        line_curve.set_data(curve[:i + 1, 0], curve[:i + 1, 1])

        p  = curve[i]
        tv = tangent_unit[i]
        nv = normal_unit[i]
        k  = curvatures[i]

        point_dot.set_data([p[0]], [p[1]])

        arrow_T.set_positions(p, p + tv * ARROW_LEN)
        arrow_N.set_positions(p, p + nv * ARROW_LEN)

        if abs(k) > 1e-3:
            R = 1.0 / abs(k)
            center = p + np.sign(k) * R * nv
            R_disp = min(R, R_MAX_DISPLAY)
            circle_osc.set_center(center)
            circle_osc.set_radius(R_disp)
            circle_osc.set_visible(True)
        else:

            circle_osc.set_visible(False)

        text_info.set_text(
            f"t = {t_values[i]:.3f}\n"
            f"κ = {k:+.4f}\n"
            f"R = {1.0/abs(k):.3f}" if abs(k) > 1e-3 else
            f"t = {t_values[i]:.3f}\nκ ≈ 0"
        )

        curv_trace.set_data(t_values[:i + 1], curvatures[:i + 1])
        curv_dot.set_data([t_values[i]], [curvatures[i]])

        return (line_curve, point_dot, arrow_T, arrow_N,
                circle_osc, text_info, curv_trace, curv_dot)

    anim = FuncAnimation(
        fig, update,
        frames=N,
        init_func=init,
        interval=20,
        blit=True,
        repeat=True,
    )

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
