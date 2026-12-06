# Project 2 · 分类器可视化（Classifier Visualization）

用 Matplotlib 把训练好的 Iris 分类器画出来：看它们在不同坐标下怎么切分平面、概率怎么分布，以及一个自选的扩展——用存档权重回放整个学习过程。

所有图都基于同一套训练/验证划分和同一个标准化器，绘图函数只读取模型参数，不重新训练。

---

## 1. 环境要求

| 项目 | 版本 |
| --- | --- |
| Python | 3.10 及以上（开发与验证使用 3.14） |
| numpy | ≥ 1.26, < 3 |
| matplotlib | ≥ 3.6, < 4 |
| scikit-learn | ≥ 1.3, < 2 |
| Pillow | ≥ 10, < 13 |

操作系统：Windows / macOS / Linux 均可，无 GPU 需求，全程 CPU 运行，约 10 秒内跑完。

> 注意：numpy 2.x 已移除 `ndarray.ptp`，本项目统一使用 `np.ptp(...)`，不受影响。

---

## 2. 安装

在项目根目录（`project2-visualization-student/`）打开终端：

```bash
python -m pip install -r requirements.txt
```

建议用虚拟环境，避免与系统里其他包冲突：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

---

## 3. 运行

### 3.1 生成全部必需图（Task 1–3，共六张）

```bash
python main.py
```

### 3.2 严格模式：确认没有未实现的绘图函数

```bash
python main.py --completed
```

该模式在仍有 `NotImplementedError` 时以非零退出码结束。本次提交的运行结果为：

```
Unfinished plotting calls: 0
```

### 3.3 生成 Task 4 扩展（学习回放）

```bash
python extension_replay.py
```

输出 7 个关键 epoch 的拼版图与一段 151 帧动画。

### 3.4 重新生成报告用的流程图（可选）

```bash
python make_framework.py
```

---

## 4. 运行产生的文件

全部写入 `outputs/`：

| 文件 | 内容 | 生成命令 |
| --- | --- | --- |
| `logistic_regions.png` | 逻辑回归的预测区域 + 实测花 | `main.py` |
| `logistic_probabilities.png` | 逻辑回归的三类概率三联图 | `main.py` |
| `forest_regions.png` | 随机森林的预测区域 + 实测花 | `main.py` |
| `forest_probabilities.png` | 随机森林的三类概率三联图 | `main.py` |
| `boundary_3d.png` | 三维决策平面 `P(virginica)=0.5` | `main.py` |
| `probability_3d.png` | 三维概率场（768 个探测点） | `main.py` |
| `extension_states.png` | 第 0/5/15/40/100/200/300 轮区域图 + 准确率曲线 | `extension_replay.py` |
| `extension_replay.gif` | 全部 epoch 的动画（151 帧） | `extension_replay.py` |
| `framework.png` | 项目流程图（报告配图） | `make_framework.py` |

---

## 5. 目录结构

```
project2-visualization-student/
├── main.py                 # 课程提供：准备数据、拟合模型、调用绘图函数
├── tasks.py                # 本次实现：5 个绘图函数
├── extension_replay.py     # Task 4：用存档权重逐帧回放
├── make_framework.py       # 生成报告流程图
├── requirements.txt
├── README.md               # 本文件
├── data/                   # 数据（Iris 由 scikit-learn 直接加载）
├── task-sources/           # Task 1–4 讲义 PDF
├── outputs/                # 所有运行产物
└── report/                 # 实验报告
    ├── main_zh.tex         # 报告正文（XeLaTeX + ctex）
    ├── figs/               # 代码截图与流程图
    └── result/             # 报告引用的结果图
```

---

## 6. 实现了什么

`tasks.py` 中五个函数，均只读参数、不训练：

| 函数 | 作用 |
| --- | --- |
| `plot_regions(ax, xx, yy, region, X, y)` | 在 160×120 网格上画预测类别色块，再叠加 150 朵实测花 |
| `plot_probabilities(axes, xx, yy, probabilities, class_names)` | 三个物种各一块概率面板，共用 0–1 色标 |
| `plot_boundary_3d(ax, model, X, y)` | 由 `w₂x₂+w₃x₃+w₄x₄+b=0` 解出 `x₄`，画决策平面 |
| `plot_probability_3d(ax, model)` | 8×12×8 探测网格上的 `P(virginica)` 概率场 |
| `draw_frame(ax, state, grid, shape, X, y)` | 给定一组存档 `(W, b)`，画出该轮的预测区域 |

配色在全项目统一：底色 `#dce6f2 / #f7e2d2 / #d8eee1`，散点 `#4c72b0 / #dd8452 / #55a868`，分别对应 setosa / versicolor / virginica。

---

## 7. 复现时可核对的关键数值

- 2D 对比在 45 朵留出花（105 朵训练）上，逻辑回归 41/45 = **91.1%**，随机森林 43/45 = **95.6%**。
- 二分类模型拟合全部 100 朵非 setosa 花，系数 `w₂=-0.6069, w₃=2.7950, w₄=2.4374, b=-15.980358`；代入 `(x₂,x₃)=(3.00,5.00)` 得 `x₄=1.570 cm`，与讲义一致。
- Task 4 用 301 组存档 `(W, b)` 只凭权重重算的准确率为 `26.7% / 70.5% / 97.1%`（epoch 0/15/300），与 `learning_history.csv` 的记录一致，可作为回放没有走样的证据。

---

## 8. 常见问题

**图上中文变成方框**：`make_framework.py` 会自动在 Microsoft YaHei / SimHei / Noto Sans CJK 中挑选可用字体；若三者都没有，请改脚本顶部的 `pick` 或安装 `fonts-noto-cjk`。

**找不到 `outputs/` 目录**：脚本会自动创建，若被手动删除，直接重跑命令即可。

**图表窗口一闪而过 / 无显示**：脚本使用非交互后端保存图片，不会弹窗，图片直接写入 `outputs/`。

---

## 9. 报告

报告源码在 `report/main_zh.tex`，使用 **XeLaTeX** 编译（依赖 `ctex`，中文字体 Noto Serif CJK SC）。建议在 Overleaf 中将 Compiler 设为 XeLaTeX 后直接编译。

`report/result/` 与 `report/figs/` 中的图片需一并上传，否则会报找不到文件。
