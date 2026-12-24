import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_iris

os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(67)

A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)

C1 = rng.normal(-2, 0.5, 500)
C2 = rng.normal(2, 0.5, 500)
C = np.concatenate([C1, C2])
rng.shuffle(C)

samples = pd.DataFrame({"A": A, "B": B, "C": C})
samples.to_csv("results/samples.csv", index=False)

data = load_iris(as_frame=True)
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
iris = data.data.copy()
iris.columns = features

species = list(data.target_names)
names = []
for code in data.target:
    names.append(species[code])

iris["species"] = pd.Categorical(names)
iris.to_csv("results/iris.csv", index=False)

print("Первые пять строк Iris:")
print(iris.head())
print("Размер таблицы:", iris.shape)
print("Типы столбцов:")
print(iris.dtypes)
print("Количество пропусков:")
print(iris.isna().sum())

counts = iris["species"].value_counts().sort_index()
print("Количество растений каждого вида:")
print(counts)

sample_stats = samples.describe().T
iris_stats = iris[features].describe().T
stats = pd.concat([sample_stats, iris_stats])

stats = stats.rename(columns={"50%": "median"})
stats["count"] = stats["count"].astype(int)
stats["R"] = stats["max"] - stats["min"]
stats["IQR"] = stats["75%"] - stats["25%"]

print("Основные характеристики:")
print(stats.round(4).to_string())
stats.to_csv("results/summary.csv")

groups = iris.groupby("species", observed=True)["petal_length"]
petal_stats = pd.DataFrame()
petal_stats["count"] = groups.count()
petal_stats["mean"] = groups.mean()
petal_stats["median"] = groups.median()
petal_stats["std"] = groups.std()
petal_stats["Q1"] = groups.quantile(0.25)
petal_stats["Q3"] = groups.quantile(0.75)
petal_stats["IQR"] = petal_stats["Q3"] - petal_stats["Q1"]

print("Длина лепестка по видам:")
print(petal_stats.round(3))
petal_stats.to_csv("results/species.csv")

sorted_A = np.sort(A)
print("Первые пять значений A:", sorted_A[:5].round(3))
print("Последние пять значений A:", sorted_A[-5:].round(3))

iris_iqr = iris_stats["75%"] - iris_stats["25%"]
print("Наибольшее стандартное отклонение:", sample_stats["std"].idxmax())
print("Наибольший IQR:", iris_iqr.idxmax())

left = min(A.min(), B.min(), C.min())
right = max(A.max(), B.max(), C.max())
edges = np.linspace(left, right, 21)
sample_names = ["A", "B", "C"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
fig.suptitle("Распределения синтетических данных")

for i in range(3):
    name = sample_names[i]
    values = samples[name]
    ax = axes[i]

    ax.hist(values, bins=edges, color="steelblue", edgecolor="white")
    ax.axvline(values.mean(), color="red", label="Среднее")
    ax.axvline(values.median(), color="orange", linestyle="--", label="Медиана")
    ax.set_title("Выборка " + name)
    ax.set_xlabel("Значение (усл. ед.)")
    ax.set_xlim(left, right)
    ax.legend(loc="upper right", fontsize=9)

axes[0].set_ylabel("Число наблюдений")
axes[0].set_ylim(0, 180)
plt.tight_layout()
plt.savefig("results/01.png", dpi=180)
plt.close()

intervals = [5, 15, 40]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Гистограмма выборки C")

for i in range(3):
    k = intervals[i]
    ax = axes[i]
    ax.hist(C, bins=k, range=(left, right), color="steelblue", edgecolor="white")
    ax.set_title(str(k) + " интервалов")
    ax.set_xlabel("Значение (усл. ед.)")
    ax.set_ylabel("Число наблюдений")
    ax.set_xlim(left, right)

plt.tight_layout()
plt.savefig("results/02.png", dpi=180)
plt.close()

colors = ["steelblue", "seagreen", "darkorange"]
labels = []

for name in species:
    count = counts[name]
    percent = round(count / len(iris) * 100, 1)
    labels.append(f"{count} ({percent}%)")

plt.figure(figsize=(7, 4))
bars = plt.bar(species, counts, color=colors)
plt.bar_label(bars, labels, padding=3)
plt.title("Количество ирисов каждого вида")
plt.xlabel("Вид ириса")
plt.ylabel("Число растений")
plt.ylim(0, 60)
plt.tight_layout()
plt.savefig("results/03.png", dpi=180)
plt.close()

chart = go.Figure()
chart.add_bar(x=species, y=counts.tolist(), marker_color=colors,
              text=labels, textposition="outside")
chart.update_layout(title="Количество ирисов каждого вида",
                    xaxis_title="Вид ириса", yaxis_title="Число растений",
                    yaxis_range=[0, 60])
chart.write_html("results/03.html", include_plotlyjs=True)

petals = []
for name in species:
    group = iris[iris["species"] == name]
    petals.append(group["petal_length"])

plt.figure(figsize=(7, 4))
plt.boxplot(petals, whis=1.5)
plt.xticks([1, 2, 3], species)
plt.title("Длина лепестка по видам ирисов")
plt.xlabel("Вид ириса")
plt.ylabel("Длина лепестка (см)")
plt.tight_layout()
plt.savefig("results/04.png", dpi=180)
plt.close()

plt.figure(figsize=(7, 5))
chart = go.Figure()

for i in range(3):
    name = species[i]
    group = iris[iris["species"] == name]
    x = group["petal_length"]
    y = group["petal_width"]

    plt.scatter(x, y, color=colors[i], label=name, alpha=0.8)
    chart.add_scatter(x=x.tolist(), y=y.tolist(), mode="markers",
                      marker_color=colors[i], name=name)

plt.title("Связь длины и ширины лепестка")
plt.xlabel("Длина лепестка (см)")
plt.ylabel("Ширина лепестка (см)")
plt.legend()
plt.tight_layout()
plt.savefig("results/05.png", dpi=180)
plt.close()

chart.update_layout(title="Связь длины и ширины лепестка",
                    xaxis_title="Длина лепестка (см)",
                    yaxis_title="Ширина лепестка (см)")
chart.write_html("results/05.html", include_plotlyjs=True)

corr = iris[features].corr(method="pearson")
print("Корреляции Пирсона:")
print(corr.round(4))
corr.to_csv("results/correlation.csv")

chart = go.Figure()
chart.add_heatmap(x=features, y=features, z=corr.values.tolist(),
                  zmin=-1, zmax=1, colorscale="RdBu_r",
                  texttemplate="%{z:.2f}", colorbar_title="r")
chart.update_layout(title="Корреляции Пирсона признаков Iris",
                    xaxis_title="Признак", yaxis_title="Признак",
                    yaxis_autorange="reversed")
chart.write_html("results/06.html", include_plotlyjs=True)

best_corr = 0
for i in range(4):
    for j in range(i + 1, 4):
        value = corr.iloc[i, j]
        if abs(value) > abs(best_corr):
            best_corr = value
            first = features[i]
            second = features[j]

print("Самая сильная связь:", first, second)
print("Коэффициент корреляции:", round(best_corr, 4))

def draw_ecdf(values, name, color, start, end):
    ordered = np.sort(values)
    n = len(ordered)
    x = [start]
    y = [0]

    for i in range(n):
        x.append(ordered[i])
        y.append((i + 1) / n)

    x.append(end)
    y.append(1)

    plt.step(x, y, where="post", label=name, color=color)
    plt.axvline(np.median(values), color=color, linestyle="--", alpha=0.7)


plt.figure(figsize=(8, 5))
for i in range(3):
    name = sample_names[i]
    draw_ecdf(samples[name], name, colors[i], left - 0.2, right + 0.2)

plt.axhline(0.5, linestyle=":", color="gray", label="Доля 0.5")
plt.title("Эмпирические функции распределения A, B и C")
plt.xlabel("Значение (усл. ед.)")
plt.ylabel("Накопленная доля наблюдений")
plt.ylim(-0.02, 1.02)
plt.legend()
plt.tight_layout()
plt.savefig("results/07.png", dpi=180)
plt.close()

start = iris["petal_length"].min() - 0.2
end = iris["petal_length"].max() + 0.2

plt.figure(figsize=(8, 5))
for i in range(3):
    draw_ecdf(petals[i], species[i], colors[i], start, end)

plt.axhline(0.5, linestyle=":", color="gray", label="Доля 0.5")
plt.axvline(4, linestyle=":", color="black", label="4 см")
plt.title("Эмпирические функции распределения длины лепестка")
plt.xlabel("Длина лепестка (см)")
plt.ylabel("Накопленная доля наблюдений")
plt.ylim(-0.02, 1.02)
plt.legend()
plt.tight_layout()
plt.savefig("results/08.png", dpi=180)
plt.close()

for i in range(3):
    count = 0
    for length in petals[i]:
        if length <= 4:
            count += 1

    n = len(petals[i])
    print(species[i], count, "из", n, "доля:", count / n)

versicolor = iris[iris["species"] == "versicolor"]
values = versicolor["petal_length"].to_numpy()
n = len(values)
original_mean = np.mean(values)
original_median = np.median(values)

print("Количество растений:", n)
print("Среднее:", original_mean)
print("Медиана:", original_median)

means = []
medians = []

for i in range(1000):
    sample = rng.choice(values, size=n, replace=True)
    means.append(np.mean(sample))
    medians.append(np.median(sample))

bootstrap = pd.DataFrame({"mean": means, "median": medians})
bootstrap.to_csv("results/bootstrap.csv", index=False)
print(bootstrap.head())
print("Стандартные отклонения:")
print(bootstrap.std().round(5))

low = min(min(means), min(medians))
high = max(max(means), max(medians))
edges = np.linspace(low, high, 21)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
fig.suptitle("Распределения среднего и медианы для versicolor")

axes[0].hist(means, bins=edges, color="steelblue", edgecolor="white")
axes[0].axvline(original_mean, color="red", label="Исходное среднее")
axes[0].set_title("Бутстреп средних")
axes[0].set_xlabel("Среднее (см)")
axes[0].set_ylabel("Число выборок")
axes[0].legend()

axes[1].hist(medians, bins=edges, color="seagreen", edgecolor="white")
axes[1].axvline(original_median, color="red", label="Исходная медиана")
axes[1].set_title("Бутстреп медиан")
axes[1].set_xlabel("Медиана (см)")
axes[1].legend()

plt.tight_layout()
plt.savefig("results/09.png", dpi=180)
plt.close()
