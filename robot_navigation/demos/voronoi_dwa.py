"""Voronoi 全局路径、Pure Pursuit 跟踪与 DWA 避障。"""

import math
import heapq
import numpy as np
from scipy.spatial import Voronoi
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle
import matplotlib.pyplot as plt

MAP_W = 20.0
MAP_H = 15.0

START = np.array([1.5, 1.5])
GOAL  = np.array([18.2, 13.2])

RECTS = [
    (4.0, 2.0, 6.0, 10.0),
    (9.0, 5.0, 11.0, 13.0),
    (14.0, 1.0, 16.0, 9.0),
]

ROBOT_RADIUS  = 0.28
SAFETY_MARGIN = 0.22
INFLATE       = ROBOT_RADIUS + SAFETY_MARGIN


def wrap_angle(angle):
    """把角度归一化到 [-pi, pi]，避免角度累积溢出"""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def inside_rect(point, rect, margin=0.0):
    """
    判断点是否在矩形内部（可按 margin 向外扩张）
    margin 用于把障碍物膨胀一圈，方便碰撞检测
    """
    x, y = point
    x1, y1, x2, y2 = rect
    return (x1 - margin <= x <= x2 + margin
            and y1 - margin <= y <= y2 + margin)


def static_collision(point):
    """
    静态碰撞检测：
      1. 超出地图有效边界视为碰撞
      2. 落入任一膨胀障碍物视为碰撞
    """
    x, y = point

    if (x <= INFLATE or x >= MAP_W - INFLATE
            or y <= INFLATE or y >= MAP_H - INFLATE):
        return True

    for rect in RECTS:
        if inside_rect(point, rect, INFLATE):
            return True
    return False


def segment_free(p1, p2, step=0.08):
    """
    线段碰撞检测：
    沿线段采样若干点，只要有一个点在障碍物里，就认为线段不可通行
    """
    p1 = np.asarray(p1)
    p2 = np.asarray(p2)

    distance = np.linalg.norm(p2 - p1)
    n = max(2, int(distance / step) + 1)

    for t in np.linspace(0.0, 1.0, n):
        p = p1 + t * (p2 - p1)
        if static_collision(p):
            return False
    return True


def sample_rectangle(rect, spacing=0.3):
    """
    把矩形障碍物的边界离散成采样点，作为 Voronoi 图的种子点
    先按 INFLATE 膨胀，这样生成的 Voronoi 边天然远离真实障碍物
    """
    x1, y1, x2, y2 = rect

    x1 -= INFLATE
    x2 += INFLATE
    y1 -= INFLATE
    y2 += INFLATE

    nx = max(2, int((x2 - x1) / spacing) + 1)
    ny = max(2, int((y2 - y1) / spacing) + 1)

    xs = np.linspace(x1, x2, nx)
    ys = np.linspace(y1, y2, ny)

    points = []

    for x in xs:
        points.append((x, y1))
        points.append((x, y2))

    for y in ys:
        points.append((x1, y))
        points.append((x2, y))
    return points


def build_voronoi_graph():
    """
    构建 Voronoi 图并转成图结构：
      - 种子点 = 障碍物采样点 + 地图边界采样点
      - 节点   = Voronoi 顶点
      - 边     = Voronoi 脊线（过滤掉：无穷远、出界、碰撞、过短）
    返回：
      vor          : scipy 的 Voronoi 对象
      vertices     : Voronoi 顶点数组 (N, 2)
      graph        : 邻接表 {节点下标: [(邻居下标, 边长), ...]}
      display_edges: 用于可视化的边列表 [(p1, p2), ...]
    """
    sites = []

    for rect in RECTS:
        sites += sample_rectangle(rect)

    spacing = 0.35
    xs = np.linspace(INFLATE, MAP_W - INFLATE, int(MAP_W / spacing))
    ys = np.linspace(INFLATE, MAP_H - INFLATE, int(MAP_H / spacing))

    for x in xs:
        sites.append((x, INFLATE))
        sites.append((x, MAP_H - INFLATE))
    for y in ys:
        sites.append((INFLATE, y))
        sites.append((MAP_W - INFLATE, y))

    sites = np.array(sites)
    vor = Voronoi(sites)
    vertices = vor.vertices

    graph = {i: [] for i in range(len(vertices))}
    display_edges = []

    for ridge in vor.ridge_vertices:

        if -1 in ridge or len(ridge) != 2:
            continue

        i, j = ridge
        p1, p2 = vertices[i], vertices[j]

        if not (0 <= p1[0] <= MAP_W and 0 <= p1[1] <= MAP_H
                and 0 <= p2[0] <= MAP_W and 0 <= p2[1] <= MAP_H):
            continue

        if not segment_free(p1, p2):
            continue

        length = np.linalg.norm(p2 - p1)
        if length < 1e-4:
            continue

        graph[i].append((j, length))
        graph[j].append((i, length))
        display_edges.append((p1, p2))

    return vor, vertices, graph, display_edges


def connect_point_to_graph(point, point_index, vertices, graph,
                           valid_nodes, connect_number=8):
    """
    把起点/终点连到 Voronoi 图上：
      - 找到距离它最近的若干个有效 Voronoi 顶点
      - 若连线无碰撞，就建立一条边
    connect_number 控制最多连接几个最近顶点
    """
    graph[point_index] = []

    candidates = sorted(
        valid_nodes,
        key=lambda i: np.linalg.norm(vertices[i] - point)
    )

    count = 0
    for node in candidates:
        p = vertices[node]
        if segment_free(point, p):
            distance = np.linalg.norm(point - p)
            graph[point_index].append((node, distance))
            graph[node].append((point_index, distance))
            count += 1
            if count >= connect_number:
                break

    if count == 0:
        raise RuntimeError("起点/终点无法连接 Voronoi 图")


def dijkstra(vertices, graph, start_index, goal_index):
    """
    在 Voronoi 图上做 Dijkstra 搜索
    输入：顶点表、邻接表、起点下标、终点下标
    输出：按顺序排列的路径坐标数组
    """
    distance = {start_index: 0.0}
    parent   = {}
    queue    = [(0.0, start_index)]

    while queue:
        current_cost, u = heapq.heappop(queue)

        if current_cost > distance.get(u, float("inf")):
            continue

        if u == goal_index:
            break

        for v, edge_cost in graph[u]:
            new_cost = current_cost + edge_cost
            if new_cost < distance.get(v, float("inf")):
                distance[v] = new_cost
                parent[v]   = u
                heapq.heappush(queue, (new_cost, v))

    if goal_index not in distance:
        raise RuntimeError("Voronoi 图不存在可行路径")

    index_path = [goal_index]
    while index_path[-1] != start_index:
        index_path.append(parent[index_path[-1]])
    index_path.reverse()

    return np.array([vertices[i] for i in index_path])


def voronoi_plan():
    """
    整合流程：
      build_voronoi_graph → 连接起终点 → Dijkstra
    """
    vor, vertices, graph, display_edges = build_voronoi_graph()

    valid_nodes = [i for i in range(len(vertices)) if len(graph[i]) > 0]

    vertices_extended = np.vstack((vertices, START, GOAL))
    start_index = len(vertices)
    goal_index  = start_index + 1

    connect_point_to_graph(START, start_index, vertices_extended,
                           graph, valid_nodes)
    connect_point_to_graph(GOAL, goal_index, vertices_extended,
                           graph, valid_nodes)

    path = dijkstra(vertices_extended, graph, start_index, goal_index)
    return path, display_edges


def densify_path(path, spacing=0.15):
    """
    把折线路径按固定间距插值成密集点
    目的：Pure Pursuit 找前视点、DWA 算路径偏差时更平滑
    """
    result = [path[0]]
    for p1, p2 in zip(path[:-1], path[1:]):
        distance = np.linalg.norm(p2 - p1)
        n = max(1, int(math.ceil(distance / spacing)))
        for i in range(1, n + 1):
            t = i / n
            result.append(p1 + t * (p2 - p1))
    return np.array(result)


class DynamicObstacle:
    """
    匀速直线运动的圆形动态障碍物，碰到地图边界反弹
    """
    def __init__(self, x, y, vx, vy, radius):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.radius = radius

    def predict(self, t):
        """预测 t 秒后的位置（匀速模型）"""
        return np.array([self.x + self.vx * t,
                         self.y + self.vy * t])

    def update(self, dt):
        """按 dt 推进位置，并在边界处反向"""
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.x < self.radius or self.x > MAP_W - self.radius:
            self.vx *= -1
        if self.y < self.radius or self.y > MAP_H - self.radius:
            self.vy *= -1


def point_rect_distance(point, rect):
    """
    计算点到矩形的最短距离：
      - 点在矩形外：返回正距离
      - 点在矩形内：返回负值（到最近边的距离取负）
    """
    x, y = point
    x1, y1, x2, y2 = rect

    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)

    if dx == 0 and dy == 0:

        return -min(x - x1, x2 - x, y - y1, y2 - y)

    return math.hypot(dx, dy)


def clearance(point, t, dynamic_obstacles):
    """
    计算某个点在某时刻的“安全余量”：
      - 越小越危险，<=0 表示碰撞
      - 综合地图边界、静态障碍物、动态障碍物（按 t 秒后的位置）
    t 用于预测动态障碍物的位置
    """
    x, y = point

    min_clearance = min(x, y, MAP_W - x, MAP_H - y) - (ROBOT_RADIUS + SAFETY_MARGIN)

    for rect in RECTS:
        d = point_rect_distance(point, rect) - (ROBOT_RADIUS + SAFETY_MARGIN)
        min_clearance = min(min_clearance, d)

    for obs in dynamic_obstacles:
        obs_position = obs.predict(t)
        d = np.linalg.norm(point - obs_position) \
            - (ROBOT_RADIUS + obs.radius + SAFETY_MARGIN)
        min_clearance = min(min_clearance, d)

    return min_clearance


def motion(state, v, w, dt):
    """
    差速机器人运动学模型：
      x'     = x + v cos(theta) dt
      y'     = y + v sin(theta) dt
      theta' = theta + w dt
    """
    x, y, theta = state
    x += v * math.cos(theta) * dt
    y += v * math.sin(theta) * dt
    theta = wrap_angle(theta + w * dt)
    return np.array([x, y, theta])

LOOKAHEAD     = 1.0
V_MAX         = 1.0
W_MAX         = 1.8
LINEAR_ACC    = 0.7
ANGULAR_ACC   = 2.5
DT            = 0.1


def find_lookahead(path, position, last_index):
    """
    在路径上找到当前位置前方的“前视点”：
      - 先在 [last_index-20, last_index+200] 区间找最近点
      - 再沿路径向前累加，直到累积距离 >= LOOKAHEAD
      - 允许小幅回退，防止索引卡死
    """
    search_start = max(0, last_index - 20)
    search_end   = min(len(path), last_index + 200)

    local_path = path[search_start:search_end]
    if len(local_path) == 0:
        return path[-1], len(path) - 1

    distances = np.linalg.norm(local_path - position, axis=1)
    nearest = search_start + int(np.argmin(distances))

    nearest = max(nearest, last_index - 5)
    nearest = min(nearest, len(path) - 1)

    accumulated = 0.0
    for i in range(nearest, len(path) - 1):
        accumulated += np.linalg.norm(path[i + 1] - path[i])
        if accumulated >= LOOKAHEAD:
            return path[i + 1], i

    return path[-1], len(path) - 1


def pure_pursuit(state, path, path_index):
    """
    Pure Pursuit 控制律：
      - 找到前视点
      - 计算曲率 k = 2 sin(alpha) / Ld
      - 线速度随曲率自适应（转弯减速）
      - 角速度 w = k * v
    """
    position = state[:2]
    target, path_index = find_lookahead(path, position, path_index)

    target_angle = math.atan2(target[1] - position[1],
                              target[0] - position[0])
    alpha = wrap_angle(target_angle - state[2])

    ld = max(np.linalg.norm(target - position), 0.2)
    curvature = 2.0 * math.sin(alpha) / ld

    v = V_MAX / (1.0 + 0.8 * abs(curvature))
    w = np.clip(curvature * v, -W_MAX, W_MAX)

    return v, w, target, path_index


def limit_velocity(target_v, target_w, current_v, current_w):
    """
    对速度指令做加速度限幅，防止突变
    """
    v = np.clip(target_v,
                current_v - LINEAR_ACC  * DT,
                current_v + LINEAR_ACC  * DT)
    w = np.clip(target_w,
                current_w - ANGULAR_ACC * DT,
                current_w + ANGULAR_ACC * DT)

    v = np.clip(v, 0.0, V_MAX)
    w = np.clip(w, -W_MAX, W_MAX)
    return v, w


def predict_trajectory(state, v, w, horizon=1.5, dt=0.1):
    """
    按给定 (v, w) 向前推演 horizon 秒，返回 [(state, t), ...]
    用于风险评估和 DWA 代价计算
    """
    state_predict = state.copy()
    trajectory = []
    t = 0.0
    while t < horizon:
        state_predict = motion(state_predict, v, w, dt)
        t += dt
        trajectory.append((state_predict.copy(), t))
    return trajectory


def check_pp_risk(state, v, w, dynamic_obstacles, switch_distance=0.35):
    """
    按 Pure Pursuit 的指令预测未来轨迹，若最小安全余量 < switch_distance
    则认为存在风险，需要切换到 DWA 避障
    """
    trajectory = predict_trajectory(state, v, w, horizon=1.6)

    minimum_distance = float("inf")
    for predicted_state, t in trajectory:
        d = clearance(predicted_state[:2], t, dynamic_obstacles)
        minimum_distance = min(minimum_distance, d)

    return minimum_distance < switch_distance


def dwa_control(state, current_v, current_w, target,
                global_path, path_index, dynamic_obstacles):
    """DWA 流程"""

    v_min = max(0.0,   current_v - LINEAR_ACC  * DT)
    v_max = min(V_MAX, current_v + LINEAR_ACC  * DT)
    w_min = max(-W_MAX, current_w - ANGULAR_ACC * DT)
    w_max = min(W_MAX, current_w + ANGULAR_ACC * DT)

    velocity_samples = np.linspace(v_min, v_max, 9)
    angular_samples  = np.linspace(w_min, w_max, 21)

    best_cost = float("inf")
    best_v, best_w = 0.0, 0.0

    path_segment = global_path[path_index:min(len(global_path),
                                              path_index + 120)]
    if len(path_segment) == 0:
        path_segment = global_path[-1:]

    for v in velocity_samples:
        for w in angular_samples:
            trajectory = predict_trajectory(state, v, w, horizon=2.0)

            collision = False
            min_clearance = float("inf")

            for predicted_state, t in trajectory:
                d = clearance(predicted_state[:2], t, dynamic_obstacles)
                min_clearance = min(min_clearance, d)
                if d <= 0.05:
                    collision = True
                    break

            if collision:
                continue

            end_state = trajectory[-1][0]

            target_cost = np.linalg.norm(end_state[:2] - target)

            desired_heading = math.atan2(target[1] - end_state[1],
                                         target[0] - end_state[0])
            heading_cost = abs(wrap_angle(desired_heading - end_state[2]))

            path_cost = np.min(np.linalg.norm(path_segment - end_state[:2],
                                              axis=1))

            obstacle_cost = 1.0 / max(min_clearance, 0.1)

            velocity_cost = V_MAX - v

            total_cost = (
                1.8 * target_cost
                + 0.8 * heading_cost
                + 1.5 * path_cost
                + 0.7 * obstacle_cost
                + 0.25 * velocity_cost
            )

            if total_cost < best_cost:
                best_cost = total_cost
                best_v, best_w = v, w

    return best_v, best_w


def main():
    raw_path, voronoi_edges = voronoi_plan()
    global_path = densify_path(raw_path)

    dynamic_obstacles = [
        DynamicObstacle(7.5,  7.5, 0.0,  -0.35, 0.45),
        DynamicObstacle(12.5, 10.0, -0.25, 0.0,  0.40),
    ]

    state = np.array([START[0], START[1], 0.0])
    current_v = 0.0
    current_w = 0.0

    path_index = 0
    robot_history = [state.copy()]

    controller_mode = "Pure Pursuit"

    danger_counter    = 0
    DANGER_HOLD_FRAMES = 4

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(0, MAP_H)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_title("Voronoi Planner + Pure Pursuit + DWA Hybrid Controller")

    for rect in RECTS:
        x1, y1, x2, y2 = rect
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, alpha=0.55))

    for p1, p2 in voronoi_edges:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                "--", linewidth=0.5, alpha=0.25)

    ax.plot(global_path[:, 0], global_path[:, 1],
            linewidth=2.2, label="Voronoi Global Path")

    ax.scatter(START[0], START[1], marker="o", s=100, label="Start")
    ax.scatter(GOAL[0],  GOAL[1],  marker="*", s=180, label="Goal")

    robot_circle = Circle((state[0], state[1]), ROBOT_RADIUS,
                          fill=False, linewidth=2)
    ax.add_patch(robot_circle)

    robot_direction, = ax.plot([], [], linewidth=2)
    history_line,    = ax.plot([], [], linewidth=2, label="Robot trajectory")
    target_point,    = ax.plot([], [], "x", markersize=10)

    dynamic_patches = []
    for obs in dynamic_obstacles:
        patch = Circle((obs.x, obs.y), obs.radius, alpha=0.7)
        ax.add_patch(patch)
        dynamic_patches.append(patch)

    mode_text = ax.text(0.3, MAP_H - 0.7, "", fontsize=12)

    ax.legend()

    def update(frame):
        nonlocal state, current_v, current_w, path_index
        nonlocal controller_mode, danger_counter

        desired_v, desired_w, target, path_index = pure_pursuit(
            state, global_path, path_index
        )
        pp_v, pp_w = limit_velocity(desired_v, desired_w, current_v, current_w)

        risky = check_pp_risk(state, pp_v, pp_w, dynamic_obstacles)

        if risky:

            danger_counter = DANGER_HOLD_FRAMES
        else:
            danger_counter = max(0, danger_counter - 1)

        if danger_counter > 0:
            v_cmd, w_cmd = dwa_control(
                state, current_v, current_w, target,
                global_path, path_index, dynamic_obstacles
            )
            controller_mode = "DWA Avoidance"
        else:
            v_cmd, w_cmd = pp_v, pp_w
            controller_mode = "Pure Pursuit"

        print(
            f"[{frame:4d}] mode={controller_mode:13s} "
            f"risky={risky} danger={danger_counter} "
            f"v_cmd={v_cmd:.3f} w_cmd={w_cmd:.3f} "
            f"state=({state[0]:.2f},{state[1]:.2f},{state[2]:.2f}) "
            f"path_idx={path_index}/{len(global_path)} "
            f"pp_v={pp_v:.3f}"
        )

        state = motion(state, v_cmd, w_cmd, DT)
        current_v, current_w = v_cmd, w_cmd
        robot_history.append(state.copy())

        for obs in dynamic_obstacles:
            obs.update(DT)

        robot_circle.center = (state[0], state[1])

        arrow_length = 0.7
        robot_direction.set_data(
            [state[0], state[0] + arrow_length * math.cos(state[2])],
            [state[1], state[1] + arrow_length * math.sin(state[2])]
        )

        history = np.array(robot_history)
        history_line.set_data(history[:, 0], history[:, 1])

        target_point.set_data([target[0]], [target[1]])

        for patch, obs in zip(dynamic_patches, dynamic_obstacles):
            patch.center = (obs.x, obs.y)

        mode_text.set_text(
            f"Controller: {controller_mode}\n"
            f"v = {current_v:.2f} m/s\n"
            f"w = {current_w:.2f} rad/s\n"
            f"danger hold = {danger_counter}"
        )

        if np.linalg.norm(state[:2] - GOAL) < 0.35:
            animation.event_source.stop()
            mode_text.set_text("Goal Reached!")

        return (robot_circle, robot_direction, history_line,
                target_point, mode_text, *dynamic_patches)

    animation = FuncAnimation(
        fig, update,
        frames=2000,
        interval=DT * 1000,
        blit=False,
        repeat=False
    )

    plt.show()


if __name__ == "__main__":
    main()
