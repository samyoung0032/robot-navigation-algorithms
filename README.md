# 移动机器人导航算法

用 Python 实现的二维导航算法和仿真演示，涵盖全局规划、路径跟踪、局部避障、轨迹生成和状态估计。

## 运行

建议使用 Python 3.11 或更新版本。在项目根目录创建虚拟环境并安装依赖。

```bash
python -m venv .venv
```

Windows PowerShell 使用 `\.venv\Scripts\Activate.ps1` 激活，Linux/macOS 使用 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
python -m robot_navigation.planning.a_star
python -m robot_navigation.control.pure_pursuit
python -m robot_navigation.demos.kalman_dwa
```

保存 A* 结果，或使用固定种子运行 Informed RRT*。

```bash
python -m robot_navigation.planning.a_star --no-show --save outputs/a_star.png
python -m robot_navigation.planning.informed_rrt_star --seed 42 --no-show
```

交互动画使用 Matplotlib 的图形后端。Ubuntu 使用 Tk 后端时，安装系统包 `python3-tk`。若图中中文显示为空框，可安装思源黑体等中文字体。

## 算法目录

以下模块均可从项目根目录使用 `python -m robot_navigation.<目录>.<模块>` 运行。

| 目录 | 模块 |
| --- | --- |
| [planning](robot_navigation/planning) | `a_star`、`jps`、`theta_star`、`lazy_theta_star`、`rrt`、`goal_bias_rrt`、`rrt_star`、`informed_rrt_star`、`voronoi` |
| [control](robot_navigation/control) | `pid`、`apf_pid`、`dwa`、`pure_pursuit`、`path_tracker`、`regulated_pure_pursuit`、`random_controller` |
| [trajectory](robot_navigation/trajectory) | `bezier`、`bezier_smoothing`、`bspline`、`cubic_spline`、`dubins`、`quintic` |
| [estimation](robot_navigation/estimation) | `kalman_filter` |
| [demos](robot_navigation/demos) | `kalman_dwa`、`voronoi_dwa` |

栅格坐标写作 `(行, 列)`，连续空间坐标写作 `(x, y)`。A* 对斜向移动检查两个相邻正交格，现有 JPS 演示允许斜向穿角。比较规划结果时需要统一碰撞规则。RRT 与目标偏置 RRT 使用点机器人模型，RRT* 和 Informed RRT* 将机器人半径加到圆形障碍半径上。

原有算法图例见 [docs/figures](docs/figures)。

## 验证

```bash
python -m unittest discover -s tests -v
```
