"""Lazy Theta*，在扩展节点时验证父边的视线。"""

import argparse
import heapq
import math
from itertools import count
from pathlib import Path
from typing import Iterable
from .a_star import build_map

Point = tuple[int, int]
Grid = list[list[int]]


def euclidean_distance(a: Point, b: Point) -> float:
    """欧氏距离"""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def valid_neighbors(
    grid: Grid,
    current: Point
) -> Iterable[tuple[Point, float]]:
    """返回8邻域，并禁止斜向穿墙角"""
    rows, cols = len(grid), len(grid[0])
    row, col = current

    directions = (
        (-1, 0), (1, 0),
        (0, -1), (0, 1),
        (-1, -1), (-1, 1),
        (1, -1), (1, 1),
    )

    for dr, dc in directions:
        nr, nc = row + dr, col + dc

        if not (0 <= nr < rows and 0 <= nc < cols):
            continue

        if grid[nr][nc] == 1:
            continue

        # 对角移动禁止穿墙角
        if dr != 0 and dc != 0:
            if grid[row + dr][col] == 1 or grid[row][col + dc] == 1:
                continue
            move_cost = math.sqrt(2)
        else:
            move_cost = 1.0

        yield (nr, nc), move_cost


def line_of_sight(grid: Grid, start: Point, end: Point) -> bool:
    """检查两个节点之间是否存在无障碍直线"""
    rows, cols = len(grid), len(grid[0])
    x0, y0 = start[1] + 0.5, start[0] + 0.5
    x1, y1 = end[1] + 0.5, end[0] + 0.5
    dx, dy = x1 - x0, y1 - y0

    current_col = int(math.floor(x0))
    current_row = int(math.floor(y0))
    end_col = int(math.floor(x1))
    end_row = int(math.floor(y1))

    step_x = 1 if dx > 0 else -1 if dx < 0 else 0
    step_y = 1 if dy > 0 else -1 if dy < 0 else 0

    inf = float("inf")

    t_delta_x = abs(1.0 / dx) if dx != 0 else inf
    t_delta_y = abs(1.0 / dy) if dy != 0 else inf

    if dx > 0:
        t_max_x = ((current_col + 1) - x0) / dx
    elif dx < 0:
        t_max_x = (x0 - current_col) / (-dx)
    else:
        t_max_x = inf

    if dy > 0:
        t_max_y = ((current_row + 1) - y0) / dy
    elif dy < 0:
        t_max_y = (y0 - current_row) / (-dy)
    else:
        t_max_y = inf

    eps = 1e-12

    while(current_col, current_row) != (end_col, end_row):
        if t_max_x < t_max_y - eps:
            current_col += step_x
            t_max_x += t_delta_x
            if not(0 <= current_row < rows and 0 <= current_col < cols):
                return False
            if grid[current_row][current_col] == 1:
                return False
        elif t_max_y < t_max_x - eps:
            current_row += step_y
            t_max_y += t_delta_y

            if not(0 <= current_row < rows and 0 <= current_col < cols):
                return False
            if grid[current_row][current_col] == 1:
                return False
        else:
            # 处理正好穿过栅格角点
            next_row = current_row + step_y
            next_col = current_col + step_x

            #经过栅格角点时停止向障碍物通过
            cells = (
            (next_col,current_row),
            (current_col,next_row),
            (next_col,next_row),
            )
            for col,row in cells:
                if not(0 <= row < rows and 0 <= col < cols):
                    return False
                if grid[row][col] == 1:
                    return False
            current_col = next_col
            current_row = next_row
            t_max_x += t_delta_x
            t_max_y += t_delta_y
    return True


def reconstruct_path(
    parent: dict[Point, Point],
    goal: Point
) -> list[Point]:
    """沿父节点回溯路径"""
    path = [goal]

    while parent[path[-1]] != path[-1]:
        path.append(parent[path[-1]])

    path.reverse()
    return path


def lazy_theta_star(
    grid: Grid,
    start: Point,
    goal: Point
) -> tuple[list[Point], list[Point], float, int]:

    """Lazy Theta*路径规划
    path            最终路径
    expanded_order  扩展过的节点
    cost            路径总代价
    los_count       LOS检测次数
    """
    rows,cols = len(grid), len(grid[0])
    for name, point in (("起点", start),("终点",goal)):
        row, col = point
        if not(0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"{name}{point}超出地图范围")
        if grid[row][col] == 1:
            raise ValueError(f"{name}{point}位于障碍物中")

    open_heap = []
    tie_break = count()
    g_score = {start:0.0}
    parent = {start:start}
    closed = set()
    expanded_order = []

    los_count = 0
    h = euclidean_distance(start, goal)
    heapq.heappush(open_heap,(h,h,next(tie_break),start))

    while open_heap:
        _,_,_,current = heapq.heappop(open_heap)
        if current in closed:
            continue
        # 节点真正扩展时再检查父节点与当前节点是否可见

        if current !=start:
            los_count += 1
            if not line_of_sight(grid,parent[current],current):
                best_parent = None
                best_cost = math.inf

                # Lazy假设失败时从已扩展邻居中重新选择父节点
                for neighbor, _ in valid_neighbors(grid,current):
                    if neighbor not in closed:
                        continue
                    cost =  (
                        g_score[neighbor] + euclidean_distance(neighbor,current)
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_parent = neighbor
                if best_parent is  None:
                    continue
                parent[current] = best_parent
                g_score[current] = best_cost
        expanded_order.append(current)
        if current == goal:
            return reconstruct_path(parent, goal),expanded_order,g_score[goal],los_count
        closed.add(current)
        for neighbor, _ in valid_neighbors(grid,current):
            if neighbor in closed:
                continue
            old_g = g_score.get(neighbor,math.inf)

            p = parent[current]

            tentative_g_score = (g_score[p] + euclidean_distance(p,neighbor))

            if tentative_g_score >= old_g:
                continue
            g_score[neighbor] = tentative_g_score
            parent[neighbor] = p
            h = euclidean_distance(neighbor,goal)

            heapq.heappush(open_heap,(tentative_g_score+h,h,next(tie_break),neighbor))
    return [], expanded_order, math.inf, los_count
def visualize(
    grid: Grid,
    start: Point,
    goal: Point,
    path: list[Point],
    expanded_order: list[Point],
    *,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """绘制地图、扩展区域和最终路径"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    display = [row.copy() for row in grid]

    for row, col in expanded_order:
        if display[row][col] == 0:
            display[row][col] = 2

    colors = [
        "#ffffff",
        "#252525",
        "#b8dcff"
    ]

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.imshow(
        display,
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=2,
        origin="upper"
    )

    if path:
        path_rows = [p[0] for p in path]
        path_cols = [p[1] for p in path]

        ax.plot(
            path_cols,
            path_rows,
            "-o",
            linewidth=2.5,
            markersize=6,
            color="#ff9800",
            zorder=5
        )

    ax.scatter(
        start[1],
        start[0],
        s=120,
        color="#2ca02c",
        edgecolor="black",
        zorder=6
    )

    ax.scatter(
        goal[1],
        goal[0],
        s=180,
        marker="*",
        color="#d62728",
        edgecolor="black",
        zorder=6
    )

    ax.set_title("Lazy Theta* Path Planning")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    rows, cols = len(grid), len(grid[0])

    ax.set_xticks(
        [x - 0.5 for x in range(1, cols)],
        minor=True
    )

    ax.set_yticks(
        [y - 0.5 for y in range(1, rows)],
        minor=True
    )

    ax.grid(
        which="minor",
        color="#d0d0d0",
        linewidth=0.35
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    handles = [
        Patch(
            facecolor="#ffffff",
            edgecolor="#777777",
            label="Free"
        ),
        Patch(
            facecolor="#252525",
            edgecolor="#777777",
            label="Obstacle"
        ),
        Patch(
            facecolor="#b8dcff",
            edgecolor="#777777",
            label="Expanded"
        ),
        Line2D(
            [0], [0],
            color="#ff9800",
            marker="o",
            label="Path"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="#2ca02c",
            markeredgecolor="black",
            label="Start"
        ),
        Line2D(
            [0], [0],
            marker="*",
            color="w",
            markerfacecolor="#d62728",
            markeredgecolor="black",
            label="Goal"
        ),
    ]

    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0)
    )

    fig.tight_layout()

    if save_path is not None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        print(f"结果已保存：{output.resolve()}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    """读取命令行参数"""
    parser = argparse.ArgumentParser(
        description="Lazy Theta*二维路径规划"
    )

    parser.add_argument(
        "--save",
        metavar="FILE",
        help="保存结果图片"
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="不显示窗口"
    )

    return parser.parse_args()


def main() -> None:
    """主程序"""
    args = parse_args()

    grid = build_map()

    start: Point = (1, 1)
    goal: Point = (18, 28)

    path, expanded, cost, los_count = lazy_theta_star(
        grid,
        start,
        goal
    )

    if path:
        print("Lazy Theta* 搜索成功！")
        print(f"起点：{start}")
        print(f"终点：{goal}")
        print(f"路径关键节点数：{len(path)}")
        print(f"路径总代价：{cost:.3f}")
        print(f"扩展节点数：{len(expanded)}")
        print(f"LOS检测次数：{los_count}")
        print("路径：")
        print(" -> ".join(map(str, path)))
    else:
        print("搜索失败：不存在可行路径。")

    visualize(
        grid,
        start,
        goal,
        path,
        expanded,
        save_path=args.save,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
