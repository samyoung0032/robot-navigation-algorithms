"""比较三次插值样条和分段 Bézier 平滑结果。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch
from scipy.interpolate import CubicSpline


def cubic_bezier(Q0, Q1, Q2, Q3, t):
    t = np.asarray(t, dtype=float)
    u = 1.0 - t
    return (u ** 3)[..., None] * Q0 + (3 * u ** 2 * t)[..., None] * Q1 \
         + (3 * u * t ** 2)[..., None] * Q2 + (t ** 3)[..., None] * Q3


def bezier_smooth(W, alpha=1/3, samples_per_seg=40):
    """用分段三次 Bezier 对航点做 C1 平滑（静态对比用）"""
    # 中心差分求每个航点的单位切向
    tang = np.zeros_like(W)
    tang[0] = W[1] - W[0]
    tang[-1] = W[-1] - W[-2]
    tang[1:-1] = W[2:] - W[:-2]
    tang /= np.where(np.linalg.norm(tang, axis=1, keepdims=True) < 1e-10,
                     1.0, np.linalg.norm(tang, axis=1, keepdims=True))

    pts = []
    for i in range(len(W) - 1):
        d = alpha * np.linalg.norm(W[i+1] - W[i])
        Q0, Q3 = W[i], W[i+1]
        Q1 = W[i]   + d * tang[i]
        Q2 = W[i+1] - d * tang[i+1]
        t = np.linspace(0, 1, samples_per_seg)
        pts.append(cubic_bezier(Q0, Q1, Q2, Q3, t))
    return np.vstack(pts)


def main():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    waypoints = np.array([
        [0.0, 0.0],
        [1.5, 2.0],
        [3.0, 0.5],
        [4.5, 3.0],
        [6.0, 1.0],
        [7.5, 3.5],
        [9.0, 1.5],
    ], dtype=float)

    W = waypoints
    m = len(W) - 1

    seg_len = np.linalg.norm(np.diff(W, axis=0), axis=1)
    t_knots = np.concatenate([[0.0], np.cumsum(seg_len)])

    cs_x = CubicSpline(t_knots, W[:, 0], bc_type="natural")
    cs_y = CubicSpline(t_knots, W[:, 1], bc_type="natural")

    N = 500
    t_values = np.linspace(t_knots[0], t_knots[-1], N)

    curve = np.column_stack([cs_x(t_values), cs_y(t_values)])
    d1 = np.column_stack([cs_x(t_values, 1), cs_y(t_values, 1)])
    d2 = np.column_stack([cs_x(t_values, 2), cs_y(t_values, 2)])

    dx, dy = d1[:, 0], d1[:, 1]
    ddx, ddy = d2[:, 0], d2[:, 1]
    cross = dx * ddy - dy * ddx
    denom = (dx ** 2 + dy ** 2) ** 1.5
    curvatures = np.where(denom < 1e-10, 0.0,
                          cross / np.where(denom < 1e-10, 1.0, denom))

    norms = np.linalg.norm(d1, axis=1, keepdims=True)
    norms_safe = np.where(norms < 1e-10, 1.0, norms)
    tangent_unit = d1 / norms_safe

    bezier_curve = bezier_smooth(W)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6),
        gridspec_kw={"width_ratios": [2, 1]}
    )

    ax1.plot(W[:, 0], W[:, 1], "--o", color="gray",
             markerfacecolor="white", label="RRT Path")
    for i, p in enumerate(W):
        ax1.text(p[0] + 0.1, p[1] + 0.15, f"W{i}", fontsize=11)

    ax1.plot(bezier_curve[:, 0], bezier_curve[:, 1],
             color="tab:orange", lw=1.2, alpha=0.7,
             label="Piecewise Bezier (C¹)")

    ax1.set_xlim(-0.5, 9.5)
    ax1.set_ylim(-1.0, 4.2)
    ax1.set_aspect("equal")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_title("RRT Path Smoothing: CubicSpline growth vs Bezier")
    ax1.grid(True, alpha=0.4)

    line_curve, = ax1.plot([], [], lw=2.8, color="tab:blue",
                           label="CubicSpline (C²)")
    point_dot,  = ax1.plot([], [], "o", color="crimson", ms=9, zorder=5)

    arrow_T = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>",
                              mutation_scale=16, color="tab:blue", lw=2.0)
    ax1.add_patch(arrow_T)

    text_info = ax1.text(0.02, 0.98, "", transform=ax1.transAxes,
                         va="top", ha="left", fontsize=11,
                         bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    ax1.legend(loc="lower right")

    ax2.plot(t_values, curvatures, lw=1.0, color="lightgray")
    ax2.axhline(0, ls="--", color="gray", alpha=0.5)
    ax2.set_xlim(t_values[0], t_values[-1])
    pad = max(0.15 * (curvatures.max() - curvatures.min()), 0.05)
    ax2.set_ylim(curvatures.min() - pad, curvatures.max() + pad)
    ax2.set_xlabel("弧长参数 s")
    ax2.set_ylabel(r"Curvature $\kappa(s)$")
    ax2.set_title("Curvature (CubicSpline)")
    ax2.grid(True, alpha=0.4)

    curv_trace, = ax2.plot([], [], lw=2.2, color="tab:red")
    curv_dot,   = ax2.plot([], [], "o", color="crimson", ms=8, zorder=5)

    ARROW_LEN = 0.7

    def init():
        line_curve.set_data([], [])
        point_dot.set_data([], [])
        arrow_T.set_positions((0, 0), (0, 0))
        text_info.set_text("")
        curv_trace.set_data([], [])
        curv_dot.set_data([], [])
        return (line_curve, point_dot, arrow_T,
                text_info, curv_trace, curv_dot)

    def update(frame):
        i = frame

        line_curve.set_data(curve[:i + 1, 0], curve[:i + 1, 1])

        p  = curve[i]
        tv = tangent_unit[i]
        k  = curvatures[i]

        point_dot.set_data([p[0]], [p[1]])

        arrow_T.set_positions(p, p + tv * ARROW_LEN)

        text_info.set_text(
            f"t = {t_values[i]:.3f}\n"
            f"κ = {k:+.4f}\n"
            f"R = {1.0/abs(k):.3f}" if abs(k) > 1e-3 else
            f"t = {t_values[i]:.3f}\n"
            f"κ ≈ 0（近似直线）"
        )

        curv_trace.set_data(t_values[:i + 1], curvatures[:i + 1])
        curv_dot.set_data([t_values[i]], [curvatures[i]])

        return (line_curve, point_dot, arrow_T,
                text_info, curv_trace, curv_dot)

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
