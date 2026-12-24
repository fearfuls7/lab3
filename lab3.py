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
groups = iris.groupby("species", observed=True)
counts = groups.size()

print(iris.head().to_string())
print("Размер таблицы:", iris.shape)
print(pd.DataFrame({"Тип": iris.dtypes, "Пропуски": iris.isna().sum()}))
print(counts)

features = iris.drop(columns="species")
stats = pd.concat([samples.describe().T, features.describe().T])
stats = stats.rename(columns={"50%": "median"})
stats["count"] = stats["count"].astype(int)
stats["R"] = stats["max"] - stats["min"]
stats["IQR"] = stats["75%"] - stats["25%"]

length = groups.petal_length
by = length.agg(["count", "mean", "median", "std"])
by["Q1"] = length.quantile(0.25)
by["Q3"] = length.quantile(0.75)
by["IQR"] = by.Q3 - by.Q1
stats.to_csv(out / "summary.csv")
by.to_csv(out / "species.csv")
print(stats.round(4).to_string())
print(by.round(3).to_string())

ordered = np.sort(A)
print("Первые пять:", ordered[:5].round(3))
print("Последние пять:", ordered[-5:].round(3))
print("Максимум s:", stats.loc[samples.columns, "std"].idxmax())
print("Максимум IQR:", stats.loc[features.columns, "IQR"].idxmax())

left, right = samples.min().min(), samples.max().max()
edges = np.linspace(left, right, 21)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
fig.suptitle("Распределения синтетических данных")
for ax, (name, x) in zip(axes, samples.items()):
    ax.hist(x, bins=edges, color="steelblue", edgecolor="white")
    ax.axvline(x.mean(), color="red", label="Среднее")
    ax.axvline(x.median(), color="orange", linestyle="--", label="Медиана")
    ax.set(title=f"Выборка {name}", xlabel="Значение (усл. ед.)", xlim=(left, right))
    ax.legend(loc="upper right", fontsize=9)
axes[0].set_ylabel("Число наблюдений")
axes[0].set_ylim(0, 180)
fig.tight_layout()
fig.savefig(out / "01.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Гистограмма выборки C")
for ax, n_bins in zip(axes, [5, 15, 40]):
    edges = np.linspace(left, right, n_bins + 1)
    ax.hist(C, bins=edges, color="steelblue", edgecolor="white")
    ax.set(title=f"{n_bins} интервалов", xlim=(left, right),
           xlabel="Значение (усл. ед.)", ylabel="Число наблюдений")
fig.tight_layout()
fig.savefig(out / "02.png", dpi=180)
plt.close(fig)

colors = ["steelblue", "seagreen", "darkorange"]
species = counts.index.tolist()
labels = [f"{n} ({n / len(iris):.1%})" for n in counts]
title = "Количество ирисов каждого вида"
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(species, counts, color=colors)
ax.bar_label(bars, labels, padding=3)
ax.set(title=title, xlabel="Вид ириса", ylabel="Число растений", ylim=(0, 60))
fig.tight_layout()
fig.savefig(out / "03.png", dpi=180)
plt.close(fig)

chart = go.Figure(go.Bar(x=species, y=counts.tolist(), text=labels,
                         textposition="outside", marker_color=colors))
chart.update_layout(title=title, xaxis_title="Вид ириса",
                    yaxis_title="Число растений", yaxis_range=[0, 60])
chart.write_html(out / "03.html", include_plotlyjs=True)

petals = {k: g.petal_length.to_numpy() for k, g in groups}
xl = "Длина лепестка (см)"
yl = "Ширина лепестка (см)"
fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot(list(petals.values()), tick_labels=species, whis=1.5)
ax.set(title="Длина лепестка по видам ирисов", xlabel="Вид ириса", ylabel=xl)
fig.tight_layout()
fig.savefig(out / "04.png", dpi=180)
plt.close(fig)

title = "Связь длины и ширины лепестка"
fig, ax = plt.subplots(figsize=(7, 5))
chart = go.Figure()
for (name, group), color in zip(groups, colors):
    x, y = group.petal_length, group.petal_width
    ax.scatter(x, y, label=name, color=color, alpha=0.8)
    chart.add_scatter(x=x.tolist(), y=y.tolist(), name=name, mode="markers", marker_color=color)
ax.set(title=title, xlabel=xl, ylabel=yl)
ax.legend()
fig.tight_layout()
fig.savefig(out / "05.png", dpi=180)
plt.close(fig)
chart.update_layout(title=title, xaxis_title=xl, yaxis_title=yl)
chart.write_html(out / "05.html", include_plotlyjs=True)

corr = features.corr(method="pearson")
corr.to_csv(out / "correlation.csv")
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1))
pair = upper.abs().stack().idxmax()
print(corr.round(4).to_string())
print("Наиболее связанная пара:", pair, corr.loc[pair])

names = corr.columns.tolist()
chart = go.Figure(go.Heatmap(z=corr.values.tolist(), x=names, y=names,
                             zmin=-1, zmax=1, colorscale="RdBu_r",
                             texttemplate="%{z:.2f}", colorbar_title="r"))
chart.update_layout(title="Корреляции Пирсона признаков Iris", xaxis_title="Признак",
                    yaxis_title="Признак", yaxis_autorange="reversed")
chart.write_html(out / "06.html", include_plotlyjs=True)

for data, title, label, file in [
    (dict(samples.items()), "Эмпирические функции распределения A, B и C", "Значение (усл. ед.)", "07.png"),
    (petals, "Эмпирические функции распределения длины лепестка", xl, "08.png"),
]:
    lo = min(min(x) for x in data.values()) - 0.2
    hi = max(max(x) for x in data.values()) + 0.2
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, x), color in zip(data.items(), colors):
        values, freq = np.unique(x, return_counts=True)
        shares = freq.cumsum() / len(x)
        ax.step(np.r_[lo, values, hi], np.r_[0, shares, 1], where="post", color=color, label=name)
        ax.axvline(np.median(x), color=color, linestyle="--", alpha=0.7)
    ax.axhline(0.5, linestyle=":", color="gray", label="Доля 0.5")
    if data is petals:
        ax.axvline(4, linestyle=":", color="black", label="4 см")
    ax.set(title=title, xlabel=label, ylabel="Накопленная доля наблюдений", ylim=(-0.02, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / file, dpi=180)
    plt.close(fig)

for name, x in petals.items():
    n = np.count_nonzero(x <= 4)
    print(name, n, "из", len(x), n / len(x))

x = petals["versicolor"]
original = [x.mean(), np.median(x)]
boot = rng.choice(x, size=(1000, len(x)), replace=True)
res = pd.DataFrame({"mean": boot.mean(axis=1), "median": np.median(boot, axis=1)})
res.to_csv(out / "bootstrap.csv", index=False)
print("Число растений:", len(x))
print("Среднее и медиана:", *original)
print(res.head())
print("Стандартные отклонения:")
print(res.std().round(5))

edges = np.linspace(res.min().min(), res.max().max(), 21)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
fig.suptitle("Распределения среднего и медианы для versicolor")
for ax, key, v, color in zip(axes, res, original, colors[:2]):
    ax.hist(res[key], bins=edges, color=color, edgecolor="white")
    label = "Исходное среднее" if key == "mean" else "Исходная медиана"
    ax.axvline(v, color="red", label=label)
    ax.legend()
axes[0].set(title="Бутстреп средних", xlabel="Среднее (см)", ylabel="Число выборок")
axes[1].set(title="Бутстреп медиан", xlabel="Медиана (см)")
fig.tight_layout()
fig.savefig(out / "09.png", dpi=180)
plt.close(fig)
