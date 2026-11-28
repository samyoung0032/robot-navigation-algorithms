"""Theta* 任意角栅格路径规划。"""

from __future__ import annotations

import argparse
import heapq
import math
from pathlib import Path
Point = tuple[int, int]
Grid = list[list[int]]


def distance(a: Point, b: Point) -> float:
    """计算两个节点之间的欧氏距离，同时作为 Theta* 的启发函数 h(n)。"""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def is_free(grid: Grid, point: Point) -> bool:
    """判断节点是否位于地图内部，并且该栅格不是障碍物。"""
    row, col = point
    return len(grid) > row >= 0 == grid[row][col] and 0 <= col < len(grid[0])


def line_of_sight(grid: Grid, a: Point, b: Point) -> bool:
    """
    判断节点 a 与节点 b 之间是否能够直接连接。

    Theta* 与普通 A* 最大区别之一就是：
    Theta* 会判断当前节点的父节点是否可以直接连接到邻居节点。

    如果父节点与邻居之间没有障碍物，就可以跳过当前节点，
    从而减少不必要的转折，使路径更加平滑。
    """

    if not is_free(grid, a) or not is_free(grid, b):
        return False

    row_a, col_a = a
    row_b, col_b = b
    x, y = col_a, row_a
    target_x, target_y = col_b, row_b

    nx, ny = abs(target_x - x), abs(target_y - y)

    sx = 1 if target_x > x else -1
    sy = 1 if target_y > y else -1

    ix = iy = 0

    while ix < nx or iy < ny:

        cross_x = (2 * ix + 1) * ny
        cross_y = (2 * iy + 1) * nx

        # 情况1：直线恰好经过栅格角点
        if cross_x == cross_y:

            # 如果角点两侧存在障碍物，则不允许从障碍物夹角中穿过去
            if not is_free(grid, (y, x + sx)) or not is_free(grid, (y + sy, x)):
                return False

            x += sx
            y += sy
            ix += 1
            iy += 1

        elif cross_x < cross_y:
            x += sx
            ix += 1

        else:
            y += sy
            iy += 1

        if not is_free(grid, (y, x)):
            return False

    return True


def theta_star(grid: Grid, start: Point, goal: Point) -> tuple[list[Point], list[Point], float]:
    """Theta* 路径规划算法。"""

    if not is_free(grid, start):
        raise ValueError(f"起点 {start} 非法或位于障碍物中。")

    if not is_free(grid, goal):
        raise ValueError(f"终点 {goal} 非法或位于障碍物中。")

    g: dict[Point, float] = {start: 0.0}

    parent: dict[Point, Point] = {start: start}

    closed: set[Point] = set()

    expanded_order: list[Point] = []

    opened: list[tuple[float, float, Point]] = []

    heapq.heappush(opened, (distance(start, goal), 0.0, start))

    moves = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    while opened:

        _, old_g, current = heapq.heappop(opened)

        if current in closed:
            continue

        if old_g > g[current]:
            continue

        if current == goal:

            path = [goal]

            while path[-1] != start:
                path.append(parent[path[-1]])

            path.reverse()

            return path, expanded_order, g[goal]

        closed.add(current)

        expanded_order.append(current)

        for d_row, d_col in moves:

            neighbor = (current[0] + d_row, current[1] + d_col)

            if not is_free(grid, neighbor):
                continue

            if neighbor in closed:
                continue

            # 尤其用于防止对角穿过障碍物角点
            if not line_of_sight(grid, current, neighbor):
                continue

            best_parent = current

            new_g = g[current] + distance(current, neighbor)

            p = parent[current]

            if p != current and line_of_sight(grid, p, neighbor):

                shortcut_g = g[p] + distance(p, neighbor)

                if shortcut_g <= new_g:
                    new_g = shortcut_g
                    best_parent = p

            if new_g < g.get(neighbor, math.inf):

                g[neighbor] = new_g

                parent[neighbor] = best_parent

                h = distance(neighbor, goal)

                f = new_g + h

                heapq.heappush(opened, (f, new_g, neighbor))

    return [], expanded_order, math.inf


def build_map() -> Grid:
    grid = [[0] * 30 for _ in range(20)]
    for row in range(14):
        grid[row][10] = 1
    for row in range(7, 20):
        grid[row][20] = 1
    return grid


def visualize(grid: Grid, start: Point, goal: Point, path: list[Point], expanded_order: list[Point], *, save_path: str | Path | None = None, show: bool = True) -> None:
    """
    绘制 Theta* 搜索过程。

    颜色：
        白色     = Free      未搜索自由区域
        黑色     = Obstacle  障碍物
        浅蓝色   = Expanded  已扩展节点
        黄色     = Path      最终路径节点
        绿色     = Start     起点
        红色     = Goal      终点
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ModuleNotFoundError as exc:
        raise SystemExit("缺少 matplotlib，请执行：pip install matplotlib") from exc

    display = [row.copy() for row in grid]

    for row, col in expanded_order:
        if display[row][col] == 0:
            display[row][col] = 2

    for row, col in path:
        display[row][col] = 3

    display[start[0]][start[1]] = 4
    display[goal[0]][goal[1]] = 5

    colors = ["#ffffff", "#252525", "#b8dcff", "#ffd43b", "#2ca02c", "#d62728"]

    labels = ["Free", "Obstacle", "Expanded", "Theta* Path", "Start", "Goal"]
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(display, cmap=ListedColormap(colors), vmin=0, vmax=5, origin="upper", interpolation="nearest")

    if path:

        path_rows = [point[0] for point in path]

        path_cols = [point[1] for point in path]

        ax.plot(path_cols, path_rows, color="#ff8c00", linewidth=2.5, marker="o", markersize=4, zorder=10)

    ax.set_title("Theta* Grid Path Planning", fontsize=15)
    ax.set_xlabel("Column", fontsize=12)
    ax.set_ylabel("Row", fontsize=12)

    rows, cols = len(grid), len(grid[0])
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticks([x - 0.5 for x in range(1, cols)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, rows)], minor=True)

    ax.grid(which="minor", color="#d0d0d0", linewidth=0.35)

    ax.tick_params(which="minor", bottom=False, left=False)

    ax.tick_params(axis="both", labelsize=8)
    ax.legend(handles=[Patch(facecolor=color, edgecolor="#777777", label=label) for color, label in zip(colors, labels)], loc="upper left", bbox_to_anchor=(1.01, 1.0))

    ax.set_aspect("equal")

    fig.tight_layout()

    if save_path is not None:

        output = Path(save_path)

        output.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(output, dpi=180, bbox_inches="tight")
        print(f"可视化结果已保存至：{output.resolve()}")

    if show:
        plt.show()
    else:
        plt.close(fig)

def parse_args() -> argparse.Namespace:
    """解析程序运行时的命令行参数。"""
    parser = argparse.ArgumentParser(description="Theta* 二维栅格路径规划演示")

    parser.add_argument("--save", metavar="FILE", help="将可视化结果保存为图片")

    parser.add_argument("--no-show", action="store_true", help="不弹出可视化窗口")
    return parser.parse_args()


def main() -> None:
    """运行 Theta* 路径规划，并输出、显示搜索结果。"""

    args = parse_args()
    grid = build_map()
    start: Point = (1, 1)
    goal: Point = (18, 28)

    path, expanded, cost = theta_star(grid, start, goal)

    if path:
        print("Theta* 搜索成功！")

        print(f"起点：{start}，终点：{goal}")

        print(f"路径节点数：{len(path)}")

        print(f"路径总代价：{cost:.3f}")

        print(f"扩展节点数：{len(expanded)}")

        print("路径：")
        print(" -> ".join(map(str, path)))
    else:

        print("搜索失败：起点与终点之间不存在可行路径。")
        print(f"扩展节点数：{len(expanded)}")

    visualize(grid, start, goal, path, expanded, save_path=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
