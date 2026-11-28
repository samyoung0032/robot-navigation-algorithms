"""通过 Cox–de Boor 递推求值的 B 样条演示。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def clamped_knots(n_ctrl, p):
    """生成 open uniform（clamped）节点向量"""
    n = n_ctrl - 1
    inner = n - p
    return np.array(
        [0.0] * (p + 1)
        + [i / (inner + 1) for i in range(1, inner + 1)]
        + [1.0] * (p + 1)
    )


def bspline_basis_matrix(p, knots, u_values, n_ctrl):
    """
    返回矩阵 B，形状 (len(u_values), n_ctrl)，
    B[k, i] = N_{i,p}(u_values[k])。
    """
    n_u = len(u_values)
    N_rows = n_ctrl + p

    N = np.zeros((N_rows, n_u))

    for i in range(min(N_rows, len(knots) - 1)):
        if knots[i + 1] > knots[i]:
            mask = (u_values >= knots[i]) & (u_values < knots[i + 1])
            N[i, mask] = 1.0

    # ---- 右端点 u = knots[-1] 归入最后一个非空区间 ----
    if len(u_values) > 0 and u_values[-1] == knots[-1]:
        for i in range(len(knots) - 2, -1, -1):
            if knots[i + 1] > knots[i]:
                N[i, -1] = 1.0
                break

    for q in range(1, p + 1):
        N_new = np.zeros_like(N)
        for i in range(N_rows - q):
            d1 = knots[i + q] - knots[i]
            if d1 > 1e-12:
                N_new[i] += (u_values - knots[i]) / d1 * N[i]
            d2 = knots[i + q + 1] - knots[i + 1]
            if d2 > 1e-12:
                N_new[i] += (knots[i + q + 1] - u_values) / d2 * N[i + 1]
        N = N_new

    return N[:n_ctrl].T


def main():
    plt.rcParams["font.family"] = "SimHei"
    plt.rcParams["axes.unicode_minus"] = False

    ctrl = np.array([
        [0.0, 0.0],
        [1.0, 2.5],
        [2.5, -1.0],
        [4.0, 3.0],
        [5.5, 0.0],
        [7.0, 2.5],
        [8.5, 1.0],
    ], dtype=float)
    n_ctrl = len(ctrl)
    p = 3

    knots = clamped_knots(n_ctrl, p)
    print("knots =", knots)

    N_samples = 500
    u_values = np.linspace(knots[p], knots[-p - 1], N_samples)
    B_mat = bspline_basis_matrix(p, knots, u_values, n_ctrl)
    curve = B_mat @ ctrl

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6),
        gridspec_kw={"width_ratios": [1.15, 1]}
    )

    ax1.plot(ctrl[:, 0], ctrl[:, 1], "--o", color="gray",
             markerfacecolor="white", markersize=8,
             label="Control Polygon")
    for i, c in enumerate(ctrl):
        ax1.text(c[0] + 0.12, c[1] + 0.18, f"P{i}", fontsize=11)

    ctrl_highlights = [
        ax1.plot([], [], "o", ms=16, mfc="none",
                 mec="tab:orange", mew=2.5, zorder=6)[0]
        for _ in range(n_ctrl)
    ]

    ax1.set_xlim(-0.6, 9.2)
    ax1.set_ylim(-1.8, 3.8)
    ax1.set_aspect("equal")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_title(f"Cubic B-Spline  (p={p}, clamped, {n_ctrl} ctrl pts)")
    ax1.grid(True, alpha=0.4)

    line_curve, = ax1.plot([], [], lw=3.0, color="tab:blue", label="B-Spline")
    point_dot,  = ax1.plot([], [], "o", color="crimson", ms=10, zorder=5)
    ax1.legend(loc="lower right")

    text_info = ax1.text(0.02, 0.98, "", transform=ax1.transAxes,
                         va="top", ha="left", fontsize=11,
                         bbox=dict(boxstyle="round", fc="white", alpha=0.85))

    cmap = plt.cm.tab10
    colors = [cmap(i % 10) for i in range(n_ctrl)]
    basis_lines = []
    for i in range(n_ctrl):
        ln, = ax2.plot(u_values, B_mat[:, i], color=colors[i],
                       lw=1.5, alpha=0.15, label=rf"$N_{{{i},{p}}}$")
        basis_lines.append(ln)

    for kv in np.unique(knots):
        ax2.axvline(kv, color="gray", ls=":", lw=0.8, alpha=0.5)

    ax2.set_xlim(u_values[0], u_values[-1])
    ax2.set_ylim(-0.08, 1.08)
    ax2.set_xlabel("u")
    ax2.set_ylabel(r"$N_{i,p}(u)$")
    ax2.set_title("B-Spline Basis Functions (Cox–de Boor)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=2, fontsize=8, loc="upper center")

    vline = ax2.axvline(u_values[0], color="crimson", lw=2.0, alpha=0.85)

    def init():
        line_curve.set_data([], [])
        point_dot.set_data([], [])
        for h in ctrl_highlights:
            h.set_data([], [])
            h.set_visible(False)
        for ln in basis_lines:
            ln.set_alpha(0.15)
            ln.set_linewidth(1.5)
        vline.set_xdata([u_values[0], u_values[0]])
        text_info.set_text("")
        return [line_curve, point_dot, vline, text_info] \
            + ctrl_highlights + basis_lines

    def update(frame):
        i = frame
        u = u_values[i]
        b = B_mat[i]
        active = b > 1e-8

        line_curve.set_data(curve[:i + 1, 0], curve[:i + 1, 1])
        point_dot.set_data([curve[i, 0]], [curve[i, 1]])

        for j in range(n_ctrl):
            if active[j]:
                ctrl_highlights[j].set_data([ctrl[j, 0]], [ctrl[j, 1]])
                ctrl_highlights[j].set_visible(True)
                basis_lines[j].set_alpha(1.0)
                basis_lines[j].set_linewidth(3.0)
            else:
                ctrl_highlights[j].set_visible(False)
                basis_lines[j].set_alpha(0.12)
                basis_lines[j].set_linewidth(1.2)

        vline.set_xdata([u, u])
        text_info.set_text(
            f"u = {u:.3f}\n"
            f"活跃基函数: {int(active.sum())} / {n_ctrl}\n"
            f"Σ N_i(u) = {b.sum():.4f}"
        )

        return [line_curve, point_dot, vline, text_info] \
            + ctrl_highlights + basis_lines

    anim = FuncAnimation(
        fig, update,
        frames=N_samples,
        init_func=init,
        interval=25,
        blit=True,
        repeat=True,
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
