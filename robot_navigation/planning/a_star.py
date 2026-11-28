"""八邻域 A* 栅格搜索，禁止对角穿角。"""

import argparse
import heapq
import math
from itertools import count
from pathlib import Path
from typing import Iterable

Point = tuple[int, int]
Grid = list[list[int]]

def build_map(rows: int = 20, cols: int = 30) -> Grid:
    """构建固定的演示场景，0 表示空地，1 表示障碍。"""
    if rows < 12 or cols < 22:
        raise ValueError("演示地图至少需要 12 行、22 列")
    grid = [[0] * cols for _ in range(rows)]
    for row in range(1, rows - 3):
        if row != 5:
            grid[row][7] = 1
    for col in range(7, cols - 3):
        if col != 14:
            grid[10][col] = 1
    for row in range(5, rows):
        if row != 15:
            grid[row][21] = 1
    for row in range(2, 5):
        grid[row][12:16] = [1] * 4
    return grid


def octile_distance(a: Point, b: Point) -> float:
    """适用于 8 邻域的八方向距离的启发函数"""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)


def valid_neighbors(grid: Grid, current: Point) -> Iterable[tuple[Point, float]]:
    """生成可达邻居和移动代价，斜向移动时禁止穿角"""
    rows, cols = len(grid), len(grid[0])
    row, col = current
    for dr, dc in (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ):
        nr, nc = row + dr, col + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            continue
        if grid[nr][nc] == 1:
            continue

        # 对角移动时，俩个相邻正交格必须都能通行，避免穿墙
        if dr != 0 and dc != 0:
            if grid[row + dr][col] == 1 or grid[row][col + dc] == 1:
                continue
            move_cost = math.sqrt(2)
        else:
            move_cost = 1.0
        yield (nr, nc), move_cost


def reconstruct_path(came_from: dict[Point, Point], goal: Point) -> list[Point]:
    """从终点沿父节点反向回溯，得到起始节点到终点的路径"""
    path = [goal]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    path.reverse()
    return path

def a_star(grid: Grid, start: Point, goal: Point) -> tuple[list[Point], list[Point], float]:
    """在二维栅格上执行 A* 搜索。

       f(n) = g(n) + h(n)
         g(n)：起点到当前节点的实际代价
         h(n)：当前节点到终点的估计代价

       返回 (最优路径, 扩展节点顺序, 路径总代价)。无路可达时路径为空，
       代价为正无穷。
       """
    if not grid or not grid[0]:
        raise ValueError("地图不能为空")
    if any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("地图的每一行必须等长")

    rows, cols = len(grid), len(grid[0])
    for name, point in (("起点", start), ("终点", goal)):
        row, col = point
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"{name}{point}超出地图范围")
        if grid[row][col] == 1:
            raise ValueError(f"{name}{point}位于障碍中")

    # 堆中保存 (f, h, 插入序号, 节点)。序号用于稳定地处理并列优先级。
    open_heap: list[tuple[float, float, int, Point]] = []
    tie_break = count()
    start_h = octile_distance(start, goal)
    heapq.heappush(open_heap, (start_h, start_h, next(tie_break), start))

    came_from: dict[Point, Point] = {}
    g_score: dict[Point, float] = {start: 0.0}
    closed: set[Point] = set()
    expanded_order: list[Point] = []

    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)
        # 同一节点可能以旧代价多次留在堆中；已经扩展的旧条目直接忽略。
        if current in closed:
            continue

        closed.add(current)
        expanded_order.append(current)

        if current == goal:
            return reconstruct_path(came_from, goal), expanded_order, g_score[goal]
        for neighbor, move_cost in valid_neighbors(grid, current):
            if neighbor in closed:
                continue

            tentative_g = g_score[current] + move_cost
            if tentative_g >= g_score.get(neighbor, math.inf):
                continue
            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            h = octile_distance(neighbor, goal)
            heapq.heappush(
                open_heap,
                (tentative_g + h, h, next(tie_break), neighbor),
            )
    return [], expanded_order, math.inf

def visualize(
        grid: Grid,
        start: Point,
        goal: Point,
        path:list[Point],
        expanded_order: list[Point],
        *,
        save_path:str | Path | None = None,
        show:bool = True,
) -> None:
    """"绘制地图、搜索过的区域以及最终路径"""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "缺少可视化依赖的相关包"
        ) from exc

    display = [row.copy() for row in grid]
    for row, col in expanded_order:
        if display[row][col] == 0:
            display[row][col] = 2
    for row,col in path:
        display[row][col] = 3
    display[start[0]][start[1]] = 4
    display[goal[0]][goal[1]] = 5

    colors = ["#ffffff", "#252525", "#b8dcff", "#ffd43b", "#2ca02c", "#d62728"]
    labels = ["Free", "Obstacle", "Expanded", "Path", "Start", "Goal"]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(display, cmap=ListedColormap(colors), vmin=0, vmax=5, origin="upper")
    ax.set_title("A* Grid Path Planning")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    rows, cols = len(grid), len(grid[0])
    ax.set_xticks([x - 0.5 for x in range(1, cols)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, rows)], minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.legend(
        handles=[Patch(facecolor=color, edgecolor="#777777", label=label) for color, label in zip(colors, labels)],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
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
    parser = argparse.ArgumentParser(description="A* 二维栅格路径规划演示")
    parser.add_argument("--save", metavar="FILE", help="将可视化结果保存为图片")
    parser.add_argument("--no-show", action="store_true", help="不弹出可视化窗口")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grid = build_map()
    start: Point = (1, 1)
    goal: Point = (18, 28)

    path, expanded, cost = a_star(grid, start, goal)

    if path:
        print("A* 搜索成功！")
        print(f"起点：{start}，终点：{goal}")
        print(f"路径节点数：{len(path)}")
        print(f"路径总代价：{cost:.3f}")
        print(f"扩展节点数：{len(expanded)}")
        print("路径：")
        print(" -> ".join(map(str, path)))
    else:
        print("搜索失败：起点与终点之间不存在可行路径。")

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
