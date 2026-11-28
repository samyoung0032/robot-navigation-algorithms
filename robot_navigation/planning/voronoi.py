"""Voronoi 路网构建与 Dijkstra 路径搜索动画。"""

import heapq
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import Voronoi
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

MAP_W = 20.0
MAP_H = 15.0

START = np.array([1.2, 1.2])
GOAL  = np.array([18.5, 13.5])

RECTS = [
    (4.0,  4.0, 6.0,  10.0),
    (9.0,  2.0, 11.0, 7.0),
    (14.0, 6.0, 16.0, 12.0),
]

ROBOT_RADIUS = 0.35
SAFETY_MARGIN = 0.25
INFLATE = ROBOT_RADIUS + SAFETY_MARGIN

OBSTACLE_SAMPLE_SPACING = 0.35
MAP_SAMPLE_SPACING      = 0.45
COLLISION_STEP          = 0.08
MIN_EDGE_LENGTH         = 0.05


def inflate_rect(rect):
    """把矩形按 INFLATE 向四周膨胀，返回膨胀后的 (xmin, ymin, xmax, ymax)"""
    xmin, ymin, xmax, ymax = rect
    return (xmin - INFLATE, ymin - INFLATE,
            xmax + INFLATE, ymax + INFLATE)

def point_inside_inflated_rect(point, rect):
    """判断点是否严格落在膨胀矩形内部（边界不算，避免 Voronoi 顶点被误伤）"""
    x, y = point
    xmin, ymin, xmax, ymax = inflate_rect(rect)
    eps = 1e-6
    return (xmin + eps < x < xmax - eps ) and (ymin + eps < ymax < y - eps)

INFLATED_RECTS = [inflate_rect(r) for r in RECTS]


def sample_rectangle_boundary(rect, spacing=OBSTACLE_SAMPLE_SPACING):
    """
    对膨胀后的矩形边界做等间距离散采样
    - 上下两条边用 xs 采样
    - 左右两条边用 ys 采样（跳过角点，避免重复）
    """
    xmin, ymin, xmax, ymax = inflate_rect(rect)

    nx = max(2, int((xmax - xmin) / spacing) + 1)
    ny = max(2, int((ymax - ymin) / spacing) + 1)

    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)

    points = []
    # 上下边界（含角点）
    for x in xs:
        points.append((x, ymin))
        points.append((x, ymax))
    # 左右边界（跳过角点，避免重复）
    for y in ys[1:-1]:
        points.append((xmin, y))
        points.append((xmax, y))
    return points

def sample_map_boundary(spacing=MAP_SAMPLE_SPACING):
    """
    在地图四条外边框上撒采样点
    作用：约束 Voronoi 图，避免出现大量伸向无穷远的脊线
    """
    nx = max(2, int(MAP_W / spacing) + 1)
    ny = max(2, int(MAP_H / spacing) + 1)

    xs = np.linspace(0, MAP_W, nx)
    ys = np.linspace(0, MAP_H, ny)

    points = []
    for x in xs:
        points.append((x, 0))
        points.append((x, MAP_H))
    for y in ys[1:-1]:
        points.append((0, y))
        points.append((MAP_W, y))
    return points


def segment_collision_free(p1, p2, step=COLLISION_STEP)->bool:
    """
    沿线段 p1→p2 等间距采样，检查：
      - 是否出地图
      - 是否落入膨胀障碍物内部
    返回 True 表示线段可通行
    """

    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    length = np.linalg.norm(p2 - p1)
    n = max(2, int(length / step) + 1)

    for t in np.linspace(0, 1, n):
        p = p1 + t * (p2 - p1)

        if p[0] < 0 or p[0] > MAP_W or p[1] < 0 or p[1] > MAP_H:
            return False

        for rect in RECTS:
            if point_inside_inflated_rect(p, rect):
                return False
    return True


def dijkstra(graph, start, goal, vertices):
    """标准 Dijkstra，返回 (路径坐标数组, 总代价)"""
    distance = {start: 0.0}
    parent   = {}
    pq = [(0.0, start)]

    while pq:
        current_distance, u = heapq.heappop(pq)

        if current_distance > distance.get(u, float("inf")):
            continue
        if u == goal:
            break

        for v, edge_cost in graph[u]:
            new_distance = current_distance + edge_cost
            if new_distance < distance.get(v, float("inf")):
                distance[v] = new_distance
                parent[v]   = u
                heapq.heappush(pq, (new_distance, v))

    if goal not in distance:
        raise RuntimeError("Dijkstra 未找到可行路径")

    index_path = [goal]
    while index_path[-1] != start:
        index_path.append(parent[index_path[-1]])
    index_path.reverse()

    path = np.array([vertices[i] for i in index_path])
    return path, distance[goal]


def main():
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei",
        "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    obstacle_samples = []
    for rect in RECTS:
        obstacle_samples.extend(sample_rectangle_boundary(rect))
    obstacle_samples = np.array(obstacle_samples)

    map_samples = np.array(sample_map_boundary())

    all_samples = np.vstack((obstacle_samples, map_samples))

    vor = Voronoi(all_samples)

    valid_edges = []
    invalid_edges = []

    filter_statistics = {
        "infinite":  0,
        "out":       0,
        "collision": 0,
        "short":     0,
        "valid":     0,
    }

    graph = {i: [] for i in range(len(vor.vertices))}

    for ridge in vor.ridge_vertices:

        if len(ridge) != 2 or -1 in ridge:
            filter_statistics["infinite"] += 1
            continue

        i, j = ridge
        p1 = vor.vertices[i]
        p2 = vor.vertices[j]

        inside_map = (0 <= p1[0] <= MAP_W and 0 <= p1[1] <= MAP_H
                      and 0 <= p2[0] <= MAP_W and 0 <= p2[1] <= MAP_H)
        if not inside_map:
            invalid_edges.append((p1, p2, "出界"))
            filter_statistics["out"] += 1

        edge_length = float(np.linalg.norm(p2 - p1))
        if edge_length < MIN_EDGE_LENGTH:
            invalid_edges.append((p1, p2, "过短"))
            filter_statistics["short"] += 1
            continue

        if not segment_collision_free(p1, p2):
            invalid_edges.append((p1, p2, "碰撞"))
            filter_statistics["collision"] += 1
            continue

        graph[i].append((j,edge_length))
        graph[j].append((i,edge_length))
        valid_edges.append((i, j, p1, p2, edge_length))
        filter_statistics["valid"] += 1

    def largest_connected_component(graph):
        """返回顶点数最多的连通分量（节点下标列表）"""
        visited = set()
        components = []

        for node in graph:
            if node in visited or len(graph[node]) == 0:
                continue

            stack = [node]
            visited.add(node)
            component = []

            while stack:
                u = stack.pop()
                component.append(u)
                for v, _ in graph[u]:
                    if v not in visited:
                        visited.add(v)
                        stack.append(v)

            components.append(component)

        if not components:
            raise RuntimeError("Voronoi 图中没有有效连通区域")

        return max(components, key=len)

    largest_component     = largest_connected_component(graph)
    largest_component_set = set(largest_component)

    vertices_extended = np.vstack((vor.vertices, START, GOAL))
    START_INDEX = len(vor.vertices)
    GOAL_INDEX  = START_INDEX + 1
    graph[START_INDEX] = []
    graph[GOAL_INDEX]  = []

    start_connect_edges = []
    goal_connect_edges  = []

    def connect_point_to_graph(point, point_index, storage, connection_number=2):
        """
        在最大连通分量中找到距离 point 最近的、可无碰撞连线的顶点，
        连接成边（最多连 connection_number 条）
        """
        candidates = sorted(
            largest_component,
            key=lambda i: np.linalg.norm(vor.vertices[i] - point)
        )

        count = 0
        for node in candidates:
            vertex = vor.vertices[node]
            if segment_collision_free(point, vertex):
                distance = float(np.linalg.norm(point - vertex))
                graph[point_index].append((node, distance))
                graph[node].append((point_index, distance))
                storage.append((point.copy(), vertex.copy()))
                count += 1
                if count >= connection_number:
                    break

        if count == 0:
            raise RuntimeError("Start/Goal 无法连接到 Voronoi 图")

    connect_point_to_graph(START, START_INDEX, start_connect_edges)
    connect_point_to_graph(GOAL,  GOAL_INDEX,  goal_connect_edges)

    global_path, global_cost = dijkstra(graph, START_INDEX, GOAL_INDEX, vertices_extended)

    fig, ax = plt.subplots(figsize=(12, 8))
    plt.subplots_adjust(bottom=0.11)

    ax.set_xlim(-0.7, MAP_W + 0.7)
    ax.set_ylim(-0.7, MAP_H + 0.7)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.15)
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")

    def add_obstacles(show_inflate=True):
        """画原始障碍物 + 可选膨胀边框"""
        for k, rect in enumerate(RECTS):
            xmin, ymin, xmax, ymax = rect

            ax.add_patch(Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                facecolor="0.50", edgecolor="black", alpha=0.85,
                label="原始障碍物" if k == 0 else None
            ))

            if show_inflate:
                ixmin, iymin, ixmax, iymax = INFLATED_RECTS[k]
                ax.add_patch(Rectangle(
                    (ixmin, iymin), ixmax - ixmin, iymax - iymin,
                    facecolor="none", edgecolor="red",
                    linestyle="--", linewidth=2,
                    label="膨胀边界" if k == 0 else None
                ))

    def add_start_goal():
        """画起点 / 终点标记"""
        ax.scatter(*START, s=120, c="green", edgecolors="black",
                   zorder=20, label="Start")
        ax.text(START[0] + 0.25, START[1] - 0.5, "Start",
                fontsize=11, fontweight="bold")

        ax.scatter(*GOAL, s=120, c="red", edgecolors="black",
                   zorder=20, label="Goal")
        ax.text(GOAL[0] + 0.25, GOAL[1] + 0.15, "Goal",
                fontsize=11, fontweight="bold")

    def plot_edges(edge_list, **kwargs):
        """
        批量画线段
        edge_list 中每个元素为 (i, j, p1, p2, distance) 或 (p1, p2, 原因)
        """
        first = True
        for item in edge_list:
            p1, p2 = item[2], item[3]
            label = kwargs.pop("label", None) if first else None
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    label=label, **kwargs)
            first = False

    def add_text_box(text, x=0.02, y=0.98):
        """左上角信息框"""
        ax.text(x, y, text, transform=ax.transAxes,
                verticalalignment="top", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    _artist_cache = {}

    def draw_step_1():
        """① 障碍物膨胀"""
        add_obstacles(show_inflate=True)
        add_start_goal()

        rect = RECTS[0]
        _, _, _, ymax = rect
        x = 5.0
        ax.annotate("", xy=(x, ymax + INFLATE), xytext=(x, ymax),
                    arrowprops=dict(arrowstyle="<->", linewidth=2))
        ax.text(x + 0.3, ymax + INFLATE / 2, "INFLATE",
                fontsize=11, fontweight="bold")

    def draw_step_2():
        """② 障碍物边界离散采样"""
        add_obstacles(show_inflate=True)
        add_start_goal()
        ax.scatter(obstacle_samples[:, 0], obstacle_samples[:, 1],
                   s=24, c="blue", edgecolors="white", linewidths=0.3,
                   zorder=10, label="障碍物边界采样点")

    def draw_step_3():
        """③ 补充地图边界采样"""
        add_obstacles(show_inflate=True)
        add_start_goal()
        ax.scatter(obstacle_samples[:, 0], obstacle_samples[:, 1],
                   s=20, c="blue", zorder=10, label="障碍物采样")
        ax.scatter(map_samples[:, 0], map_samples[:, 1],
                   s=26, c="deepskyblue", edgecolors="black", linewidths=0.2,
                   zorder=10, label="地图边界采样")

    def draw_step_4():
        """④ 原始 Voronoi 图（含所有有限脊线）"""
        add_obstacles(show_inflate=True)
        add_start_goal()

        first_edge = True
        for ridge in vor.ridge_vertices:
            if len(ridge) != 2 or -1 in ridge:
                continue
            i, j = ridge
            p1, p2 = vor.vertices[i], vor.vertices[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    color="dodgerblue", linewidth=1.0, alpha=0.75,
                    label="Voronoi 脊线" if first_edge else None)
            first_edge = False

        verts = vor.vertices
        mask = ((verts[:, 0] >= 0) & (verts[:, 0] <= MAP_W)
                & (verts[:, 1] >= 0) & (verts[:, 1] <= MAP_H))
        ax.scatter(verts[mask, 0], verts[mask, 1],
                   s=12, c="blue", zorder=8, label="Voronoi 顶点")

    def draw_step_5():
        """⑤ 脊线过滤：无效边灰色虚线 + 有效边蓝色实线"""
        add_obstacles(show_inflate=True)
        add_start_goal()

        first_invalid = True
        for p1, p2, _reason in invalid_edges:

            if (max(p1[0], p2[0]) < -2 or min(p1[0], p2[0]) > MAP_W + 2
                    or max(p1[1], p2[1]) < -2 or min(p1[1], p2[1]) > MAP_H + 2):
                continue
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    linestyle="--", color="gray", linewidth=0.9, alpha=0.45,
                    label="被删除的边" if first_invalid else None)
            mid = (p1 + p2) / 2
            ax.scatter(mid[0], mid[1], marker="x", s=35, c="red", alpha=0.7)
            first_invalid = False

        first_valid = True
        for _, _, p1, p2, _dist in valid_edges:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    color="dodgerblue", linewidth=1.4, alpha=0.9,
                    label="保留的有效边" if first_valid else None)
            first_valid = False

        add_text_box(
            "过滤统计\n"
            "----------------\n"
            f"无穷边：{filter_statistics['infinite']}\n"
            f"出界边：{filter_statistics['out']}\n"
            f"碰撞边：{filter_statistics['collision']}\n"
            f"过短边：{filter_statistics['short']}\n"
            f"有效边：{filter_statistics['valid']}"
        )

    def draw_step_6():
        """⑥ graph + Dijkstra 最短路径"""
        add_obstacles(show_inflate=True)
        add_start_goal()

        first_edge = True
        for i, j, p1, p2, _dist in valid_edges:
            if i not in largest_component_set or j not in largest_component_set:
                continue
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    color="dodgerblue", linewidth=1.2, alpha=0.75,
                    label="graph 边" if first_edge else None)
            first_edge = False

        graph_vertices = np.array([vor.vertices[i] for i in largest_component])
        ax.scatter(graph_vertices[:, 0], graph_vertices[:, 1],
                   s=21, c="royalblue", edgecolors="white", linewidths=0.3,
                   zorder=7, label="graph 节点")

        for p1, p2 in (start_connect_edges + goal_connect_edges):
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                    linestyle="--", color="black", linewidth=1.5, alpha=0.75)

        ax.plot(global_path[:, 0], global_path[:, 1],
                color="red", linewidth=4, zorder=15,
                label="Dijkstra 全局路径")
        ax.scatter(global_path[:, 0], global_path[:, 1],
                   s=30, c="red", edgecolors="white", linewidths=0.5, zorder=16)

        add_text_box(
            f"Graph 节点数：{len(largest_component)}\n"
            f"有效 Voronoi 边：{filter_statistics['valid']}\n"
            f"Dijkstra 路径长度：{global_cost:.2f} m\n"
            f"路径节点数：{len(global_path)}"
        )

    STEP_TITLES = [
        "① 障碍物膨胀",
        "② 边界离散采样",
        "③ 补充地图边界采样",
        "④ 调用 scipy.Voronoi",
        "⑤ Voronoi 脊线过滤",
        "⑥ 转成邻接表 graph + Dijkstra",
    ]

    STEP_DESCRIPTIONS = [
        "把矩形障碍物向四周放大 INFLATE",
        "对膨胀后的障碍物边界进行离散采样",
        "在地图外边界增加采样点，减少无穷 Voronoi 边",
        "由全部采样点计算 Voronoi 顶点与脊线",
        "删除无穷边、出界边、碰撞边以及过短边",
        "把有效 Voronoi 边转换为 graph，并进行 Dijkstra 搜索",
    ]

    STEP_DRAWERS = [
        draw_step_1, draw_step_2, draw_step_3,
        draw_step_4, draw_step_5, draw_step_6,
    ]

    current_step = 0
    playing      = True

    def draw_step(step):
        """清空并重绘指定阶段"""
        ax.clear()
        ax.set_xlim(-0.7, MAP_W + 0.7)
        ax.set_ylim(-0.7, MAP_H + 0.7)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.15)
        ax.set_xlabel("X / m")
        ax.set_ylabel("Y / m")

        STEP_DRAWERS[step]()

        ax.set_title(
            STEP_TITLES[step] + "\n" + STEP_DESCRIPTIONS[step],
            fontsize=16, fontweight="bold", pad=15
        )

        ax.text(0.01, 0.01, f"步骤 {step + 1} / 6",
                transform=ax.transAxes, fontsize=11, fontweight="bold",
                bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.8))

        handles, labels = ax.get_legend_handles_labels()
        unique = {}
        for h, l in zip(handles, labels):
            if l not in unique:
                unique[l] = h
        if unique:
            ax.legend(unique.values(), unique.keys(),
                      loc="lower right", fontsize=9)

        fig.canvas.draw_idle()

    def animation_update(frame):
        """每 2 秒自动切换一个阶段"""
        nonlocal current_step
        if playing:
            current_step = frame % 6
            draw_step(current_step)

    def key_press(event):
        nonlocal current_step, playing

        if event.key in ("right", "d"):
            playing = False
            current_step = min(current_step + 1, 5)
            draw_step(current_step)

        elif event.key in ("left", "a"):
            playing = False
            current_step = max(current_step - 1, 0)
            draw_step(current_step)

        elif event.key == " ":
            playing = not playing

        elif event.key in ("r", "R"):
            playing = False
            current_step = 0
            draw_step(current_step)

    fig.canvas.mpl_connect("key_press_event", key_press)

    draw_step(0)

    animation = FuncAnimation(
        fig,
        animation_update,
        frames=range(10000),
        interval=2000,
        repeat=True,
        cache_frame_data=False
    )

    fig.text(0.5, 0.025,
             "← / A：上一阶段    "
             "→ / D：下一阶段    "
             "Space：暂停/继续    "
             "R：重新开始",
             ha="center", fontsize=10)

    plt.show()


if __name__ == "__main__":
    main()
