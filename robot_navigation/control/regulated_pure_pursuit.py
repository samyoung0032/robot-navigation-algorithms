"""根据曲率、障碍与目标距离调节速度的纯追踪演示。"""

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

DT = 0.1
FRAMES = 3000
INTERVAL = 40

MAX_SPEED = 1.0
MIN_SPEED = 0.0
MAX_YAW_RATE = 1.8

MAX_ACCEL = 0.8
MAX_YAW_ACCEL = 3.0

LOOKAHEAD_TIME = 1.5
MIN_LOOKAHEAD = 0.35
MAX_LOOKAHEAD = 0.9
MIN_RADIUS = 0.8
MIN_SPEED_SCALING = 0.15
ERROR_THRESHOLD = 0.4
GOAL_APPROACH_DIST = 1.2
ROTATE_TO_HEADING_ANGLE = np.deg2rad(50)
ANGLE_GAIN = 2.5

AVOID_GAIN = 0.0
AVOID_MAX_OFFSET = 0.0
SAFE_MARGIN = 0.35
AVOID_LOOKAHEAD_AHEAD = 30
AVOID_LOOKAHEAD_BACK = 5

ROBOT_RADIUS = 0.3
GOAL_TOLERANCE = 0.3

START = (0.0, 0.0, 0.0)
GOAL = (10.0, 7.0)

OBSTACLES = np.array([
    [3.5, 1.5, 0.7],
    [5.5, 3.5, 0.8],
    [7.5, 5.5, 0.7],
])

WAYPOINTS = np.array([
    [0.0, 0.0],
    [2.0, -0.3],
    [4.0, -0.3],
    [6.0, 1.0],
    [8.0, 3.0],
    [9.5, 5.0],
    [10.0, 7.0],
])


def normalize_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class Robot:
    def __init__(self, x, y, yaw):
        self.x, self.y, self.yaw = x, y, yaw
        self.v, self.w = 0.0, 0.0

    def update(self, v_cmd, w_cmd, dt):
        v = np.clip(v_cmd, self.v - MAX_ACCEL * dt, self.v + MAX_ACCEL * dt)
        w = np.clip(w_cmd, self.w - MAX_YAW_ACCEL * dt, self.w + MAX_YAW_ACCEL * dt)
        v = np.clip(v, MIN_SPEED, MAX_SPEED)
        w = np.clip(w, -MAX_YAW_RATE, MAX_YAW_RATE)
        self.x += v * np.cos(self.yaw) * dt
        self.y += v * np.sin(self.yaw) * dt
        self.yaw = normalize_angle(self.yaw + w * dt)
        self.v, self.w = v, w
        return v, w


def generate_path(waypoints, ds=0.05, smooth_kernel=25):
    dense = [waypoints[0]]
    for i in range(len(waypoints) - 1):
        p0, p1 = waypoints[i], waypoints[i + 1]
        seg_len = np.hypot(*(p1 - p0))
        n = max(2, int(seg_len / ds))
        for t in np.linspace(0, 1, n)[1:]:
            dense.append(p0 + t * (p1 - p0))
    dense = np.array(dense)
    smoothed = dense.copy()
    for i in range(len(dense)):
        lo = max(0, i - smooth_kernel)
        hi = min(len(dense), i + smooth_kernel + 1)
        smoothed[i] = dense[lo:hi].mean(axis=0)
    smoothed[0] = dense[0]
    smoothed[-1] = dense[-1]
    return smoothed


class RPPController:
    def __init__(self, path):
        self.path = path
        self.goal = GOAL
        self.obstacles = OBSTACLES

    def closest_index(self, robot):
        d = np.hypot(self.path[:, 0] - robot.x, self.path[:, 1] - robot.y)
        idx = int(np.argmin(d))
        return idx, float(d[idx])

    def find_lookahead(self, robot, L_d, start_idx):
        d = np.hypot(self.path[:, 0] - robot.x, self.path[:, 1] - robot.y)
        for i in range(start_idx, len(self.path)):
            if d[i] >= L_d:
                return self.path[i], i
        return self.path[-1], len(self.path) - 1

    def avoidance_offset(self, robot, la_idx):
        offset = np.zeros(2)
        if AVOID_GAIN <= 0 or AVOID_MAX_OFFSET <= 0:
            return offset
        lo = max(0, la_idx - AVOID_LOOKAHEAD_BACK)
        hi = min(len(self.path), la_idx + AVOID_LOOKAHEAD_AHEAD)
        pts = self.path[lo:hi]
        if len(pts) < 2:
            return offset
        for ox, oy, r in self.obstacles:
            d = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
            i_min = int(np.argmin(d))
            d_min = float(d[i_min])
            safe_dist = r + ROBOT_RADIUS + SAFE_MARGIN
            if d_min < safe_dist:
                p = pts[i_min]
                vec = np.array([p[0] - ox, p[1] - oy])
                n = np.linalg.norm(vec)
                if n < 1e-6:
                    vec = np.array([robot.x - ox, robot.y - oy])
                    n = np.linalg.norm(vec)
                    if n < 1e-6:
                        vec, n = np.array([0.0, 1.0]), 1.0
                vec /= n
                strength = (safe_dist - d_min) / safe_dist
                offset += vec * strength * AVOID_GAIN
        n = np.linalg.norm(offset)
        if n > AVOID_MAX_OFFSET:
            offset = offset / n * AVOID_MAX_OFFSET
        return offset

    def tracking_curvature(self, robot, la_pt):
        """Pure Pursuit 曲率：κ = 2·y_l / L_d²"""
        dx = la_pt[0] - robot.x
        dy = la_pt[1] - robot.y
        cy = np.cos(-robot.yaw)
        sy = np.sin(-robot.yaw)
        x_l = cy * dx - sy * dy
        y_l = sy * dx + cy * dy
        L_sq = x_l * x_l + y_l * y_l
        if L_sq < 1e-9:
            return 0.0
        return 2.0 * y_l / L_sq

    def path_curvature(self, idx, window=8):
        lo = max(0, idx - window)
        hi = min(len(self.path), idx + window + 1)
        pts = self.path[lo:hi]
        if len(pts) < 3:
            return 0.0
        p1, p2, p3 = pts[0], pts[len(pts) // 2], pts[-1]
        a = np.hypot(*(p2 - p1))
        b = np.hypot(*(p3 - p2))
        c = np.hypot(*(p3 - p1))
        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            return 0.0
        cross = (p2[0]-p1[0])*(p3[1]-p2[1]) - (p2[1]-p1[1])*(p3[0]-p2[0])
        return np.sign(cross) * 2.0 * abs(cross) / (a * b * c)

    def nearest_obs_dist(self, robot):
        d_min = float('inf')
        for ox, oy, r in self.obstacles:
            d = np.hypot(robot.x - ox, robot.y - oy) - r - ROBOT_RADIUS
            d_min = min(d_min, d)
        return d_min

    def regulate_speed(self, path_kappa, lateral_error, dist_goal, obs_dist):
        v = MAX_SPEED

        if abs(path_kappa) > 1e-6:
            R = 1.0 / abs(path_kappa)
            if R < MIN_RADIUS:
                v = min(v, MAX_SPEED * np.sqrt(R / MIN_RADIUS))

        if lateral_error > ERROR_THRESHOLD:
            ratio = min(1.0, (lateral_error - ERROR_THRESHOLD) / ERROR_THRESHOLD)
            v = min(v, MAX_SPEED * (1.0 - ratio))

        if dist_goal < GOAL_APPROACH_DIST:
            v = min(v, MAX_SPEED * dist_goal / GOAL_APPROACH_DIST)

        if obs_dist < 0.8:
            v = min(v, MAX_SPEED * max(0.2, obs_dist / 0.8))

        if v > 1e-3:
            v = max(v, MIN_SPEED_SCALING * MAX_SPEED)
        return v

    def check_collision(self, robot, v, w, t_pred=1.5, dt=0.1):
        if abs(v) < 1e-6:
            return False
        x, y, yaw = robot.x, robot.y, robot.yaw
        n = int(t_pred / dt)
        for _ in range(n):
            x += v * np.cos(yaw) * dt
            y += v * np.sin(yaw) * dt
            yaw = normalize_angle(yaw + w * dt)
            for ox, oy, r in self.obstacles:
                if np.hypot(x - ox, y - oy) < r + ROBOT_RADIUS + 0.02:
                    return True
        return False

    def compute_control(self, robot):

        idx, lat_err = self.closest_index(robot)

        L_d = np.clip(robot.v * LOOKAHEAD_TIME, MIN_LOOKAHEAD, MAX_LOOKAHEAD)

        la_pt, la_idx = self.find_lookahead(robot, L_d, idx)

        offset = self.avoidance_offset(robot, la_idx)
        la_avoid = la_pt + offset

        kappa_track = self.tracking_curvature(robot, la_avoid)

        kappa_path = self.path_curvature(la_idx)

        d_goal = np.hypot(self.goal[0] - robot.x, self.goal[1] - robot.y)
        obs_dist = self.nearest_obs_dist(robot)

        target_yaw = np.arctan2(la_pt[1] - robot.y, la_pt[0] - robot.x)
        angle_err = normalize_angle(target_yaw - robot.yaw)

        if abs(angle_err) > ROTATE_TO_HEADING_ANGLE:
            v = 0.0
            w = np.clip(ANGLE_GAIN * angle_err, -MAX_YAW_RATE, MAX_YAW_RATE)
        else:

            v = self.regulate_speed(kappa_path, lat_err, d_goal, obs_dist)

            v_pred = np.clip(v, robot.v - MAX_ACCEL * DT, robot.v + MAX_ACCEL * DT)
            v_pred = np.clip(v_pred, MIN_SPEED, MAX_SPEED)
            w = np.clip(v_pred * kappa_track, -MAX_YAW_RATE, MAX_YAW_RATE)

        if self.check_collision(robot, v, w):
            v_safe = v * 0.3
            if self.check_collision(robot, v_safe, w):

                v = 0.0
                w = 0.0
            else:
                v = v_safe

        return v, w, la_pt, la_avoid, la_idx


def main():
    path = generate_path(WAYPOINTS)
    robot = Robot(*START)
    controller = RPPController(path)
    traj_x, traj_y = [], []

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(-1, 12)
    ax.set_ylim(-2, 9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")

    ax.plot(path[:, 0], path[:, 1], 'b-', lw=2, alpha=0.6, label="Global Path")

    ax.plot(GOAL[0], GOAL[1], 'g*', ms=20, label="Goal")

    for ox, oy, r in OBSTACLES:
        ax.add_patch(plt.Circle((ox, oy), r, alpha=0.5, color='gray'))
        ax.add_patch(plt.Circle((ox, oy), r + ROBOT_RADIUS + SAFE_MARGIN,
                                fill=False, ls=':', color='red', alpha=0.5, lw=1.2))

    robot_plot, = ax.plot([], [], 'ro', ms=10, label="Robot")
    dir_plot, = ax.plot([], [], 'r-', lw=2)
    hist_plot, = ax.plot([], [], 'g-', lw=2, alpha=0.8, label="Actual Path")

    lookahead_circle = plt.Circle((0, 0), 0.5, fill=False, ls='--',
                                  color='orange', lw=1.5, alpha=0.7)
    ax.add_patch(lookahead_circle)

    la_pt_plot, = ax.plot([], [], 'y*', ms=16, markeredgecolor='k',
                          label="Lookahead")

    ax.legend(loc="lower right", fontsize=9)

    def update(frame):
        d_goal = np.hypot(GOAL[0] - robot.x, GOAL[1] - robot.y)
        if d_goal < GOAL_TOLERANCE:
            robot.v = 0.0
            robot.w = 0.0
            ax.set_title("RPP  —  Goal Reached!")
            return (robot_plot, dir_plot, hist_plot,
                    la_pt_plot, lookahead_circle)

        v_cmd, w_cmd, la_pt, la_avoid, la_idx = controller.compute_control(robot)
        v, w = robot.update(v_cmd, w_cmd, DT)

        robot_plot.set_data([robot.x], [robot.y])
        L = 0.7
        dir_plot.set_data(
            [robot.x, robot.x + L * np.cos(robot.yaw)],
            [robot.y, robot.y + L * np.sin(robot.yaw)]
        )
        traj_x.append(robot.x)
        traj_y.append(robot.y)
        hist_plot.set_data(traj_x, traj_y)

        L_d = np.clip(robot.v * LOOKAHEAD_TIME, MIN_LOOKAHEAD, MAX_LOOKAHEAD)
        lookahead_circle.center = (robot.x, robot.y)
        lookahead_circle.set_radius(L_d)
        la_pt_plot.set_data([la_pt[0]], [la_pt[1]])

        lat_err = controller.closest_index(robot)[1]
        mode = "ROTATE" if abs(normalize_angle(
            np.arctan2(la_pt[1] - robot.y, la_pt[0] - robot.x) - robot.yaw)
        ) > ROTATE_TO_HEADING_ANGLE else "TRACK"

        ax.set_title(
            f"RPP [{mode}]  |  v={v:.2f} m/s  ω={w:+.2f} rad/s  "
            f"L_d={L_d:.2f} m  err={lat_err:.2f} m  Dist={d_goal:.2f} m"
        )
        return (robot_plot, dir_plot, hist_plot,
                la_pt_plot, lookahead_circle)

    ani = FuncAnimation(fig, update, frames=FRAMES,
                        interval=INTERVAL, blit=False)
    plt.show()


if __name__ == "__main__":
    main()
