"""Dubins 前向路径的六类候选和最短路径演示。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 归一化约定：起点在原点、朝向 0、最小转弯半径 rho = 1


def mod2pi(x):
    return x % (2 * np.pi)


def _LSL(a, b, d):
    p_sq = 2 + d*d - 2*np.cos(a-b) + 2*d*(np.sin(a) - np.sin(b))
    if p_sq < 0:
        return None
    tmp = np.arctan2(np.cos(b) - np.cos(a), d + np.sin(a) - np.sin(b))
    return mod2pi(-a + tmp), np.sqrt(p_sq), mod2pi(b - tmp)


def _RSR(a, b, d):
    p_sq = 2 + d*d - 2*np.cos(a-b) + 2*d*(np.sin(b) - np.sin(a))
    if p_sq < 0:
        return None
    tmp = np.arctan2(np.cos(a) - np.cos(b), d - np.sin(a) + np.sin(b))
    return mod2pi(a - tmp), np.sqrt(p_sq), mod2pi(-b + tmp)


def _LSR(a, b, d):
    p_sq = -2 + d*d + 2*np.cos(a-b) + 2*d*(np.sin(a) + np.sin(b))
    if p_sq < 0:
        return None
    p = np.sqrt(p_sq)
    tmp = np.arctan2(-np.cos(a) - np.cos(b),
                     d + np.sin(a) + np.sin(b)) - np.arctan2(-2.0, p)
    return mod2pi(-a + tmp), p, mod2pi(-b + tmp)


def _RSL(a, b, d):
    p_sq = d*d - 2 + 2*np.cos(a-b) - 2*d*(np.sin(a) + np.sin(b))
    if p_sq < 0:
        return None
    p = np.sqrt(p_sq)
    tmp = np.arctan2(np.cos(a) + np.cos(b),
                     d - np.sin(a) - np.sin(b)) - np.arctan2(2.0, p)
    return mod2pi(a - tmp), p, mod2pi(b - tmp)


def _LRL(a, b, d):
    tmp = (6 - d*d + 2*np.cos(a-b) + 2*d*(np.sin(a) - np.sin(b))) / 8
    if abs(tmp) > 1:
        return None
    p = mod2pi(2*np.pi - np.arccos(tmp))
    t = mod2pi(a - np.arctan2(np.cos(a) - np.cos(b),
                              d - np.sin(a) + np.sin(b)) + p/2)
    q = mod2pi(a - b - t + p)
    return t, p, q


def _RLR(a, b, d):
    tmp = (6 - d*d + 2*np.cos(a-b) + 2*d*(np.sin(b) - np.sin(a))) / 8
    if abs(tmp) > 1:
        return None
    p = mod2pi(2*np.pi - np.arccos(tmp))
    t = mod2pi(-a - np.arctan2(np.cos(a) - np.cos(b),
                               d + np.sin(a) - np.sin(b)) + p/2)
    q = mod2pi(b - a - t + p)
    return t, p, q

SEG_TYPES = {
    'LSL': ('L', 'S', 'L'),
    'RSR': ('R', 'S', 'R'),
    'LSR': ('L', 'S', 'R'),
    'RSL': ('R', 'S', 'L'),
    'LRL': ('L', 'R', 'L'),
    'RLR': ('R', 'L', 'R'),
}

SEG_FUNCS = {
    'LSL': _LSL, 'RSR': _RSR, 'LSR': _LSR,
    'RSL': _RSL, 'LRL': _LRL, 'RLR': _RLR,
}


def dubins_all(x0, y0, th0, x1, y1, th1, rho):
    """
    返回 {name: {'tpq': (t,p,q), 'L': 真实长度}}
    只保留几何上存在的路径。
    """
    dx, dy = x1 - x0, y1 - y0
    D = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    d = D / rho
    alpha = mod2pi(th0 - theta)
    beta = mod2pi(th1 - theta)

    out = {}
    for name, fn in SEG_FUNCS.items():
        res = fn(alpha, beta, d)
        if res is None:
            continue
        t, p, q = res
        L = (t + p + q) * rho
        out[name] = {'tpq': (t, p, q), 'L': L}
    return out


def generate_path(x0, y0, th0, rho, path_type, tpq):
    segs = SEG_TYPES[path_type]
    x, y, th = x0, y0, th0
    pts = [(x, y)]

    for seg, val in zip(segs, tpq):
        if val < 1e-9:
            continue

        if seg == 'S':
            dist = val * rho
            n = max(int(dist / rho * 20), 4)
            for k in range(1, n + 1):
                s = dist * k / n
                pts.append((x + s * np.cos(th), y + s * np.sin(th)))
            x, y = pts[-1]
        else:
            sign = 1.0 if seg == 'L' else -1.0
            cx = x - sign * rho * np.sin(th)
            cy = y + sign * rho * np.cos(th)
            a0 = np.arctan2(y - cy, x - cx)

            n = max(int(val * 25), 6)
            for k in range(1, n + 1):
                phi = sign * val * k / n
                a = a0 + phi
                pts.append((cx + rho * np.cos(a), cy + rho * np.sin(a)))
            x, y = pts[-1]
            th += sign * val

    return np.array(pts)


def main():
    plt.rcParams["font.family"] = "SimHei"
    plt.rcParams["axes.unicode_minus"] = False

    x0, y0, th0 = 0.0, 0.0, np.deg2rad(45)
    x1, y1, th1 = 10.0, 6.0, np.deg2rad(-90)
    rho = 1.5

    paths = dubins_all(x0, y0, th0, x1, y1, th1, rho)
    sampled = {n: generate_path(x0, y0, th0, rho, n, paths[n]['tpq'])
               for n in paths}

    best = min(paths, key=lambda k: paths[k]['L'])
    best_pts = sampled[best]

    print(f"最短路径 = {best}，长度 = {paths[best]['L']:.3f}")
    for n in sorted(paths, key=lambda k: paths[k]['L']):
        print(f"  {n}: L = {paths[n]['L']:.3f}")

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_aspect("equal")

    all_pts = np.vstack(list(sampled.values()))
    mx = np.ptp(all_pts[:, 0]) * 0.08 + 1.0
    my = np.ptp(all_pts[:, 1]) * 0.08 + 1.0
    ax.set_xlim(all_pts[:, 0].min() - mx, all_pts[:, 0].max() + mx)
    ax.set_ylim(all_pts[:, 1].min() - my, all_pts[:, 1].max() + my)

    COLORS = {
        'LSL': '#e6194B', 'RSR': '#f58231', 'LSR': '#3cb44b',
        'RSL': '#4363d8', 'LRL': '#911eb4', 'RLR': '#f032e6',
    }

    for name, pts in sampled.items():
        if name == best:
            continue
        ax.plot(pts[:, 0], pts[:, 1], lw=1.4, ls="--",
                color=COLORS[name], alpha=0.5,
                label=f"{name}  L={paths[name]['L']:.2f}")

    line_best, = ax.plot([], [], lw=3.2, color=COLORS[best],
                         label=f"{best}  L={paths[best]['L']:.2f}  (最优)",
                         zorder=5)
    dot_best, = ax.plot([], [], "o", color="crimson", ms=13, zorder=6)

    ARR = 1.8
    for xx, yy, th, tag in [(x0, y0, th0, "起点"), (x1, y1, th1, "终点")]:
        ax.annotate("", xy=(xx + ARR*np.cos(th), yy + ARR*np.sin(th)),
                    xytext=(xx, yy),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2.6),
                    zorder=7)
        ax.plot(xx, yy, "s", color="black", ms=9, zorder=8)
        ax.text(xx + 0.35, yy + 0.35, tag, fontsize=12)

    info = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                   va="top", ha="left", fontsize=12,
                   bbox=dict(boxstyle="round", fc="white", alpha=0.9),
                   family="Microsoft YaHei")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Dubins Path：6 条候选 + 最优路径生长")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", fontsize=10)

    N = len(best_pts)
    L_total = paths[best]['L']

    def init():
        line_best.set_data([], [])
        dot_best.set_data([], [])
        info.set_text("")
        return line_best, dot_best, info

    def update(frame):
        i = frame
        pts = best_pts[:i + 1]
        line_best.set_data(pts[:, 0], pts[:, 1])
        dot_best.set_data([pts[-1, 0]], [pts[-1, 1]])

        arc = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) if i > 0 else 0.0
        info.set_text(
            f"最优: {best}\n"
            f"总长: {L_total:.3f}\n"
            f"已走: {arc:.3f}\n"
            f"进度: {100.0 * i / (N - 1):5.1f}%"
        )
        return line_best, dot_best, info

    anim = FuncAnimation(
        fig, update,
        frames=N,
        init_func=init,
        interval=20,
        blit=False,
        repeat=True,
    )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.08)
    plt.show()


if __name__ == "__main__":
    main()
