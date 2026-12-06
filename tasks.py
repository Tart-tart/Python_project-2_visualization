"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    fills = ["#dce6f2", "#f7e2d2", "#d8eee1"]      # 0=setosa, 1=versicolor, 2=virginica
    points = ["#4c72b0", "#dd8452", "#55a868"]

    # 每个格点按预测类别填色
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=fills, alpha=0.9)
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="#37474f",
               linewidths=0.9, alpha=0.45)

    # 150朵实测花按真实物种上色
    names = ["setosa", "versicolor", "virginica"]
    for k in range(3):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], s=16, c=points[k],
                   edgecolors="white", linewidths=0.35,
                   label=names[k], zorder=3)

    # 坐标轴：X[:,0]花瓣长 x3，X[:,1]花瓣宽 x4
    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(title="Observed species", loc="upper left", fontsize=8)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # 三块面板共用同一套颜色，进行横向比较
    levels = np.linspace(0.0, 1.0, 11)

    for k, (ax, name) in enumerate(zip(axes, class_names)):
        # probabilities[..., k]：第 k 个物种在每个格点上的概率
        im = ax.contourf(xx, yy, probabilities[..., k], levels=levels,
                         cmap="viridis", vmin=0.0, vmax=1.0)

        ax.set_title(f"P({name})", fontsize=11)
        ax.set_xlabel("Petal length $x_3$ (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        if k == 0:               # 只有第一块标y轴，三块共用同一纵轴
            ax.set_ylabel("Petal width $x_4$ (cm)")

        # 每块都配colorbar，刻度固定0 / 0.5 / 1，避免色标不一致
        cb = plt.colorbar(im, ax=ax, ticks=[0.0, 0.5, 1.0])
        if k == len(axes) - 1:           # 只在最后一块写说明
            cb.set_label("Predicted probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 实测花：两类各一种颜色，
    points = {"versicolor": "#dd8452", "virginica": "#55a868"}
    for k, (label, colour) in enumerate(points.items(), start=1):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=20, c=colour,
                   edgecolors="white", linewidths=0.35, depthshade=False,
                   label=label)

    # P(virginica)=0.5 ，w2*x2 + w3*x3 + w4*x4 + b = 0，对每个 (x2, x3) 解出 x4
    n = 200
    x2, x3 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), n),
                         np.linspace(X[:, 1].min(), X[:, 1].max(), n))
    x4 = -(w2 * x2 + w3 * x3 + b) / w4

    # 超出花瓣宽度范围的平面部分置空，避免平面穿出坐标盒
    zlo, zhi = X[:, 2].min() - 0.15, X[:, 2].max() + 0.15
    x4 = np.where((x4 < zlo) | (x4 > zhi), np.nan, x4)
    ax.plot_surface(x2, x3, x4, color="#9aa0a6", alpha=0.4,
                    linewidth=0, antialiased=True)

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_zlim(zlo, zhi)
    # 刻度取整，避免 2.25/2.50 这类标签挤在一起
    ax.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax.set_yticks([3, 4, 5, 6, 7])
    ax.set_title("Plane where P(virginica) = 0.5", fontsize=11)
    ax.view_init(elev=18, azim=-58)
    ax.legend(loc="upper left", fontsize=8)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # 在三个特征的范围里铺一张 8×12×8 的探测网格（PS：合成输入，不是实测花！！）
    n2, n3, n4 = 8, 12, 8
    g2, g3, g4 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), n2),
                             np.linspace(X[:, 1].min(), X[:, 1].max(), n3),
                             np.linspace(X[:, 2].min(), X[:, 2].max(), n4))
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]

    # classes_ 是 [1, 2]，第二列才是 P(virginica)
    q = model.predict_proba(probes)[:, 1]

    # 每个探测点按概率上色，色标固定0–1
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q,
                    cmap="viridis", vmin=0.0, vmax=1.0,
                    marker="s", s=9, alpha=0.45, depthshade=False)

    # 实测花叠在上层（黑描边）
    for k, (label, colour) in enumerate(
            {"versicolor": "#dd8452", "virginica": "#55a868"}.items(), start=1):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], X[mask, 2], s=24, c=colour,
                   edgecolors="black", linewidths=0.4, depthshade=False,
                   label=f"{label} (observed)")

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax.set_yticks([3, 4, 5, 6, 7])
    ax.set_title("P(virginica) on a 3D probe grid", fontsize=11)
    ax.view_init(elev=18, azim=-58)
    ax.legend(loc="upper left", fontsize=8)

    # 同一个colorbar对应整张图，刻度固定 0 / 0.5 / 1
    cb = ax.figure.colorbar(sc, ax=ax, shrink=0.65, pad=0.08, ticks=[0.0, 0.5, 1.0])
    cb.set_label("P(virginica)")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # state里是一组存档的权重 W、偏置 b，以及训练时用的标准化器
    W, b, scaler = state["W"], state["b"], state["scaler"]

    # 存档的权重是在标准化后的[花瓣长, 花瓣宽]上训练的，先转换再打分
    scores = scaler.transform(grid) @ W + b
    region = scores.argmax(axis=1).reshape(shape)

    # 配色与Task 1保持一致
    fills = ["#dce6f2", "#f7e2d2", "#d8eee1"]
    points = ["#4c72b0", "#dd8452", "#55a868"]

    gx, gy = grid[:, 0].reshape(shape), grid[:, 1].reshape(shape)
    ax.contourf(gx, gy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=fills, alpha=0.9)
    ax.contour(gx, gy, region, levels=[0.5, 1.5], colors="#37474f",
               linewidths=0.8, alpha=0.45)

    # 花的位置固定不动，只有底色随(W, b)变化
    names = ["setosa", "versicolor", "virginica"]
    for k in range(3):
        mask = y == k
        ax.scatter(X[mask, 0], X[mask, 1], s=14, c=points[k],
                   edgecolors="white", linewidths=0.3,
                   label=names[k], zorder=3)

    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
