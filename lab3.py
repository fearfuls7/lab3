"""Лабораторная работа № 3. Хиневич Владислав Викторович.

Python 3.12. Установка зависимостей:
python -m pip install numpy pandas matplotlib plotly scikit-learn
Запуск: python lab3.py
Таблицы CSV, рисунки PNG и автономные HTML сохраняются в results.
"""

# %% 1. Подготовка данных
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_iris

out = Path("results")
out.mkdir(exist_ok=True)
rng = np.random.default_rng(67)
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.r_[rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)]
rng.shuffle(C)
samples = pd.DataFrame({"A": A, "B": B, "C": C})
samples.to_csv(out / "samples.csv", index=False)

raw = load_iris(as_frame=True)
iris = raw.data.copy()
iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris["species"] = pd.Categorical.from_codes(raw.target, raw.target_names)
iris.to_csv(out / "iris.csv", index=False)
print(iris.head().to_string(), iris.shape, sep="\n")
print(pd.DataFrame({"Тип": iris.dtypes, "Пропуски": iris.isna().sum()}))
groups = iris.groupby("species", observed=True)
counts = groups.size()
print(counts)
assert iris.shape == (150, 5) and counts.eq(50).all() and not iris.isna().any().any()


# %% 2. Описательная статистика
def summary(df):
    t = df.describe().T.rename(columns={"50%": "median"})
    t["count"] = t["count"].astype(int)
    t["R"] = t["max"] - t["min"]
    t["IQR"] = t["75%"] - t["25%"]
    return t


X = iris.drop(columns="species")
stats = pd.concat([summary(samples), summary(X)])
length = groups.petal_length
by = length.agg(["count", "mean", "median", "std"])
by["Q1"], by["Q3"] = length.quantile(0.25), length.quantile(0.75)
by["IQR"] = by.Q3 - by.Q1
for name, t in [("summary", stats), ("species", by)]:
    t.to_csv(out / f"{name}.csv")
    print(t.round(4).to_string())
ordered = np.sort(A)
print(ordered[:5], ordered[-5:])
print("Максимум s:", stats.loc[samples.columns, "std"].idxmax())
print("Максимум IQR:", stats.loc[X.columns, "IQR"].idxmax())
# %% 3.1. Сравнение распределений
colors = ["steelblue", "seagreen", "darkorange"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "axes.edgecolor": "#8194A2",
        "text.color": "#123047",
    }
)


def save(fig, name):
    fig.savefig(out / f"{name}.png", dpi=190)
    if __name__ != "__main__" or "get_ipython" in globals():
        plt.show()
    plt.close(fig)


def interactive(fig, name):
    fig.update_layout(template="plotly_white", font_size=15)
    fig.write_html(out / f"{name}.html", include_plotlyjs=True, include_mathjax=False)


def histograms(series, bins, title, name):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True, layout="constrained")
    fig.suptitle(title, weight="bold")
    for i, (ax, (label, x), k) in enumerate(zip(axes, series, bins)):
        edges = np.linspace(samples.min().min(), samples.max().max(), k + 1)
        ax.hist(x, bins=edges, color="steelblue", ec="white")
        ax.set(
            title=("Выборка " + label if name == "01" else label),
            xlabel="Значение, усл. ед.",
        )
        ax.grid(axis="y", alpha=0.2)
        if name == "01":
            ax.axvline(x.mean(), color="firebrick", lw=2, label="Среднее")
            ax.axvline(np.median(x), color="darkorange", ls="--", lw=2, label="Медиана")
    axes[0].set_ylabel("Число наблюдений")
    if name == "01":
        for ax in axes[:2]:
            ax.legend(fontsize=8, loc="upper right")
        axes[2].set_ylim(top=182)
        axes[2].legend(fontsize=8, loc="upper right")
    save(fig, name)


histograms(
    samples.items(), [20] * 3, "Выборки A, B и C на общей сетке из 20 интервалов", "01"
)
# %% 3.2. Выбор числа интервалов
ks = [5, 15, 40]
histograms(
    [(f"{k} интервалов", C) for k in ks], ks, "Два скопления значений в выборке C", "02"
)
# %% 3.3. Состав Iris
species = counts.index.tolist()
labels = [f"{n} ({n / counts.sum():.1%})" for n in counts]
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.bar_label(ax.bar(species, counts, color=colors, width=0.56), labels, padding=5)
ax.set(
    title="Число растений каждого вида",
    xlabel="Вид",
    ylabel="Число растений",
    ylim=(0, 62),
)
save(fig, "03")
p = go.Figure(
    go.Bar(
        x=species,
        y=counts.tolist(),
        text=labels,
        textposition="outside",
        marker_color=colors,
    )
)
p.update_layout(
    title="Состав Iris",
    xaxis_title="Вид",
    yaxis_title="Число растений",
    yaxis_range=[0, 62],
)
interactive(p, "03")
# %% 3.4. Длина лепестка по видам
petals = {k: g.petal_length.to_numpy() for k, g in groups}
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
boxes = ax.boxplot(
    list(petals.values()),
    tick_labels=species,
    whis=1.5,
    patch_artist=True,
    widths=0.45,
    medianprops={"color": "#071B31", "lw": 2},
)
for box, c in zip(boxes["boxes"], colors):
    box.set_facecolor(c)
    box.set_alpha(0.65)
ax.set(title="Разброс длины лепестка", xlabel="Вид", ylabel="Длина лепестка, см")
ax.grid(axis="y", alpha=0.25)
save(fig, "04")
# %% 3.5. Связь длины и ширины лепестка
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
p = go.Figure()
for (k, g), c, m in zip(groups, colors, ["o", "s", "^"]):
    ax.scatter(g.petal_length, g.petal_width, label=k, c=c, marker=m, alpha=0.75)
    p.add_scatter(
        x=g.petal_length.tolist(),
        y=g.petal_width.tolist(),
        name=k,
        mode="markers",
        marker={"color": c, "size": 10, "opacity": 0.7},
    )
title = "Длина и ширина лепестка у трёх видов ириса"
xl, yl = "Длина лепестка, см", "Ширина лепестка, см"
ax.set(title=title, xlabel=xl, ylabel=yl)
ax.legend()
ax.grid(alpha=0.2)
save(fig, "05")
p.update_layout(title=title, xaxis_title=xl, yaxis_title=yl, legend_title="Вид")
interactive(p, "05")
# %% 3.6–3.7. Корреляции Пирсона
corr = X.corr(method="pearson")
corr.to_csv(out / "correlation.csv")
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1))
pair = upper.abs().stack().idxmax()
print(corr.round(4).to_string(), pair, corr.loc[pair], sep="\n")
assert pair == ("petal_length", "petal_width")
names = X.columns.tolist()
p = go.Figure(
    go.Heatmap(
        z=corr.values.tolist(),
        x=names,
        y=names,
        zmin=-1,
        zmax=1,
        colorscale="RdBu_r",
        texttemplate="%{z:.2f}",
        colorbar_title="r",
    )
)
p.update_layout(
    title="Iris • корреляции Пирсона",
    xaxis_title="Признак (см)",
    yaxis_title="Признак (см)",
    yaxis_autorange="reversed",
)
interactive(p, "06")
fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
for (i, j), v in np.ndenumerate(corr.values):
    ax.text(
        j,
        i,
        f"{v:.2f}",
        ha="center",
        va="center",
        color="white" if abs(v) > 0.65 else "black",
    )
ax.set(
    xticks=range(4),
    yticks=range(4),
    xticklabels=names,
    yticklabels=names,
    title="Корреляции Пирсона в Iris",
    xlabel="Признак (см)",
    ylabel="Признак (см)",
)
fig.colorbar(im, ax=ax, label="r")
save(fig, "06")


# %% 3.8. Эмпирические функции распределения
def ecdf_plot(data, title, name, is_iris=False):
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    lo = min(min(x) for x in data.values()) - 0.3
    hi = max(max(x) for x in data.values()) + 0.3
    ax.axhline(0.5, ls="--", color="gray", lw=1)
    if is_iris:
        ax.axvline(4, ls=":", color="#212738")
    for (k, x), c, marker in zip(data.items(), colors, ["o", "s", "^"]):
        u, f = np.unique(x, return_counts=True)
        F = f.cumsum() / len(x)
        m = np.median(x)
        ax.step(
            np.r_[lo, u, hi],
            np.r_[0, F, 1],
            where="post",
            color=c,
            label=f"{k}   (Me = {m:.3f})",
        )
        ax.axvline(m, color=c, ls="--", alpha=0.55, lw=1)
        ax.scatter(m, 0.5, marker=marker, color=c, ec="white", zorder=4, s=45)
        assert np.mean(x < m) <= 0.5 <= np.mean(x <= m)
    ax.set(
        xlim=(lo, hi),
        ylim=(-0.025, 1.025),
        yticks=[0, 0.2, 0.4, 0.5, 0.6, 0.8, 1],
        xlabel=xl if is_iris else "Значение, усл. ед.",
        ylabel="Накопленная доля",
        title=title,
    )
    ax.grid(alpha=0.18)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9, framealpha=0.93)
    save(fig, name)


ecdf_plot(dict(samples.items()), "Эмпирические функции распределения A, B и C", "07")
ecdf_plot(petals, "Длина лепестка • накопленные доли по видам", "08", True)
# %% 3.8. Проверка порога 4 см
for k, x in petals.items():
    n4 = np.count_nonzero(x <= 4)
    m = np.median(x)
    print(k, "F(Me−), F(Me):", np.mean(x < m), np.mean(x <= m))
    print(k, n4, len(x), n4 / len(x))
    assert n4 == np.searchsorted(np.sort(x), 4, side="right")
# %% 4. Сопоставление связей внутри видов
comparison = pd.DataFrame(index=counts.index)
for k, g in groups:
    comparison.loc[k, "r"] = g.petal_length.corr(g.petal_width)
    for col in ["petal_length", "sepal_width"]:
        for q in [0.25, 0.75]:
            comparison.loc[k, f"{col}_{q}"] = g[col].quantile(q)
print(comparison.round(4).to_string())
comparison.to_csv(out / "comparison.csv")
# %% 5. Устойчивость среднего и медианы
x = petals["versicolor"]
boot = rng.choice(x, size=(1000, len(x)), replace=True)
res = pd.DataFrame({"mean": boot.mean(axis=1), "median": np.median(boot, axis=1)})
res.to_csv(out / "bootstrap.csv", index=False)
original = [x.mean(), np.median(x)]
print("Исходные оценки:", *original)
print(res.head().to_string())
print(summary(res).round(5).to_string())
print("Отношение стандартных ошибок:", res["median"].std() / res["mean"].std())
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
fig.suptitle("Versicolor • 1000 повторных выборок по 50 растений", weight="bold")
edges = np.arange(3.975, 4.98, 0.05)
for ax, key, v, t, c in zip(axes, res, original, ["Среднее", "Медиана"], colors):
    assert np.histogram(res[key], bins=edges)[0].sum() == 1000
    ax.hist(res[key], bins=edges, color=c, ec="white")
    ax.axvline(v, color="#291531", ls="--", lw=2, label=f"Исходное значение {v:.2f} см")
    ax.set(xlabel=t + " (см)", title=t)
    ax.legend(fontsize=9)
axes[0].set_ylabel("Число повторов")
save(fig, "09")
