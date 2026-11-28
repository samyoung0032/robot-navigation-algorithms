"""用分段 Bézier 曲线平滑离散航点。"""

import numpy as np
import matplotlib.pyplot as plt


def cubic_bezier(Q0, Q1, Q2, Q3, t):
    t = np.asarray(t, dtype=float)
    u = 1.0 - t
    b0 = u**3
    b1 = 3*u**2*t
    b2 = 3*u*t**2
    b3 = t**3
    return (b0[..., None]*Q0 + b1[..., None]*Q1
            + b2[..., None]*Q2 + b3[..., None]*Q3)


def smooth_path_with_bezier(waypoints, alpha=1/3, samples_per_seg=30):
    """
    waypoints : (m+1, 2) 航点
    alpha     : 控制点长度系数，越小越贴近折线
    return    : (N, 2) 平滑曲线点
    """
    W = np.asarray(waypoints, dtype=float)
    m = len(W) - 1

    # 2.1 计算每个航点处的单位切向（中心差分）
    tangents = np.zeros_like(W)
    tangents[0]  = W[1] - W[0]
    tangents[-1] = W[-1] - W[-2]
    tangents[1:-1] = W[2:] - W[:-2]      # 中心差分

    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    tangents /= norms

    all_pts = []
    for i in range(m):
        # 控制点距离：取相邻线段长度的较小值
        seg_len_prev = np.linalg.norm(W[i+1] - W[i])
        seg_len_next = np.linalg.norm(W[i+1] - W[i]) if i+1 < m else seg_len_prev
        d = alpha * min(np.linalg.norm(W[i] - W[i-1]) if i > 0 else seg_len_prev,
                        seg_len_prev)

        Q0 = W[i]
        Q3 = W[i+1]
        Q1 = W[i]   + d * tangents[i]
        Q2 = W[i+1] - d * tangents[i+1]

        t = np.linspace(0, 1, samples_per_seg)
        seg = cubic_bezier(Q0, Q1, Q2, Q3, t)
        all_pts.append(seg)

    return np.vstack(all_pts)


def main():

    waypoints = np.array([
        [0.0, 0.0],
        [1.5, 2.0],
        [3.0, 0.5],
        [4.5, 3.0],
        [6.0, 1.0],
        [7.5, 3.5],
    ])

    smooth = smooth_path_with_bezier(waypoints, alpha=1/3)

    plt.figure(figsize=(8, 6))
    plt.plot(waypoints[:, 0], waypoints[:, 1], "--o",
             color="gray", label="RRT Path (waypoints)")
    plt.plot(smooth[:, 0], smooth[:, 1], lw=2.5,
             color="tab:blue", label="Bezier Smoothed")
    plt.axis("equal")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.title("RRT Path Smoothing with Piecewise Cubic Bezier")
    plt.show()


if __name__ == "__main__":
    main()
