# 量子计算 - TSP-TW 与优化

本仓库面向**带时间窗的旅行商问题（TSP-TW）**，提供多种经典启发式算法与量子/量子启发式求解方案的 Python 实现与对比。

## 问题简介

- **TSP-TW**：单条路线访问所有节点各一次，在满足每个节点时间窗的前提下，规划访问顺序，最小化总行驶距离（及等待/延误等时间惩罚）。
- 数据格式：节点坐标、最早/最晚服务时间、服务时长等，与 Solomon、Dumas 等标准 TSP-TW benchmark 兼容。

## 仓库结构

```
├── dataset/                 # 标准测试数据
│   ├── Dumas/               # Dumas benchmark（JSON + 原始文本）
│   └── SolomonTSPTW/        # Solomon RC 系列 TSPTW 实例
├── m1-simulated_annealing.py   # 模拟退火
├── m2-genetic_algorithm.py     # 遗传算法
├── m3-tabu_search.py           # 禁忌搜索
├── m4-ortools_search.py       # Google OR-Tools 求解器
├── m5-alns.py                  # 自适应大邻域搜索 (ALNS)
├── m6-random+alns.py           # 随机初始解 + ALNS
├── m7-quantum_no_tw+alns.py    # 量子退火（无时间窗）+ ALNS
└── m8-quantum+alns.py          # 量子退火（含时间窗）+ ALNS
```

## 算法说明

| 模块 | 方法 | 说明 |
|------|------|------|
| m1 | 模拟退火 | 经典 SA，以距离与时间惩罚为目标 |
| m2 | 遗传算法 | 基于种群的进化优化 |
| m3 | 禁忌搜索 | 邻域搜索 + 禁忌表避免循环 |
| m4 | OR-Tools | 使用 Google OR-Tools 的精确/启发式求解 |
| m5 | ALNS | 自适应大邻域搜索，多种破坏与修复算子 |
| m6 | Random + ALNS | 随机初始解再经 ALNS 改进 |
| m7 | Quantum + ALNS（无 TW） | 基于 QUBO/退火采样（dimod/neal），不考虑时间窗的简化版 + ALNS |
| m8 | Quantum + ALNS（含 TW） | 完整时间窗下的量子启发式 + ALNS，可选动态规划时间计算 |

量子相关脚本（m7、m8）依赖 **D-Wave Ocean** 的 `dimod` 与 `neal`（模拟退火采样器），用于构建二元二次模型（BQM）并进行退火采样，可与真实量子退火机或本地模拟配合使用。

## 数据说明

- **SolomonTSPTW**：`solomon_rc.json` 等，Solomon RC 系列带时间窗实例。
- **Dumas**：`dumas.json` 及对应 `.txt`，Dumas benchmark 的 TSP-TW 实例。

各脚本从上述 JSON 中读取 `example_name`、`customers`（含 `XCOORD`、`YCOORD`、`READY_TIME`、`DUE_DATE`、`SERVICE_TIME`、`CUST_NO`）等字段。

## 运行与依赖

- **环境**：Python 3.x。
- **经典算法（m1–m6）**：仅需标准库及脚本内已注明的依赖（如 `ortools` 用于 m4）。
- **量子相关（m7、m8）**：需安装 `dimod`、`neal`；m8 若使用动态规划时间计算，需项目内提供的 `dynamic_programming_time` 模块。

在仓库根目录下直接运行对应脚本即可（具体用法见各文件内参数与注释），例如：

```bash
python m5-alns.py
python m8-quantum+alns.py
```

## 许可与用途

本仓库以研究与教学为目的，便于对比经典启发式与量子/量子启发式方法在 TSP-TW 上的表现。使用第三方数据与 OR-Tools 时请遵守其各自许可。
