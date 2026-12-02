import ast
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import utils
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import pdist, squareform


def format_label(value):
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = None

    if isinstance(parsed, (list, tuple)):
        text = ", ".join(map(str, parsed))
    elif isinstance(parsed, dict):
        text = ", ".join(f"{key}: {count}" for key, count in parsed.items())

    return textwrap.fill(text, width=65)


def distance_correlation(x, y):
    """Korelacja całych wektorów; do 2000 wspólnych, kompletnych obserwacji."""
    rows = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1))
    if len(rows) < 2:
        return np.nan
    if len(rows) > 2000:
        rows = np.random.default_rng(42).choice(rows, 2000, replace=False)

    def centered_distances(values):
        distances = squareform(pdist(values, metric="euclidean"))
        row_means = distances.mean(axis=1, keepdims=True)
        grand_mean = distances.mean()
        distances -= row_means
        distances -= row_means.T
        distances += grand_mean
        return distances

    a = centered_distances(x[rows])
    b = centered_distances(y[rows])
    covariance = np.einsum("ij,ij->", a, b)
    normalization = np.sqrt(
        np.einsum("ij,ij->", a, a) * np.einsum("ij,ij->", b, b)
    )
    if normalization == 0:
        return 0.0
    return np.sqrt(np.clip(covariance / normalization, 0, 1))


folder = utils.prepare_build_dir("charakterystyka")
folder_wykresy = utils.prepare_build_dir("wykresy")
data = utils.get_data("games_march2025_cleaned_review_scored")


with open(f"{folder}/charakterystyka.txt", "w") as f:
    for column in data.columns:
        if column == "appid":
            continue

        column_data = data[column]

        min = None
        max = None
        mean = None
        median = None
        zero_values = None
        if pd.api.types.is_numeric_dtype(column_data) and column != "review_score":
            min = column_data.min()
            max = column_data.max()
            mean = column_data.mean()
            median = column_data.median()
            zero_values = len(column_data[column_data == 0])
        else:
            zero_values = len(column_data[column_data == "[]"])
            if column == "tags" or column == "genres" or column == "categories":
                d = column_data.apply(utils.decode_multi_hot, args=(column,))
                d = d.apply(tuple)
                zero_values = len(d[d != ()])

        print(column, file=f)
        print("Minimum:", min, file=f)
        print("Maximum:", max, file=f)
        print("Średnia:", mean, file=f)
        print("Mediana:", median, file=f)
        print("Ilość wartości zerowych:", zero_values, file=f)
        print("", file=f)

folder = folder_wykresy
for column in data.columns:
    if column == "appid" or column == "name":
        continue

    if data[column].dtype == "object" or data[column].dtype == "string" or column == "review_score":
        column_data = data[column][data[column] != "[]"]
        if column == "tags" or column == "genres" or column == "categories":
            column_data = column_data.apply(utils.decode_multi_hot, args=(column,))
            column_data = column_data.apply(tuple)
            column_data = column_data[column_data != ()]

        if column == "review_score":
            counts = column_data.value_counts().reindex(
                [5, 4, 3, 2, 1, 0],
                fill_value=0
            )
        else:
            counts = column_data.value_counts().head(30)
        labels = [format_label(label) for label in counts.index]
        total_lines = sum(label.count("\n") + 1 for label in labels)
        height = 6 if total_lines <= 20 else total_lines * 0.3
        plt.figure(figsize=(16, height))
        counts.plot(kind="barh")

        if column == "review_score":
            plt.title(f"{column}")
            labels = ["Overwhelmingly Positive","Very Positive","Mostly Positive","Mixed","Mostly Negative","Overwhelmingly Negative"]
        else:
            plt.title(f"Najczęstsze 30 kombinacje {column}")
        plt.xlabel("Częstość")
        plt.ylabel(column)
        plt.yticks(range(len(counts)), labels, fontsize=8)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f"{folder}/bar_{column}.png", dpi=150)
        plt.close()

        continue

    values = data[column][data[column] != 0]

    log_scale = (
        True
        if column in {"achievements", "negative", "positive", "recommendations"}
        else False
    )
    n_bins = len(np.histogram_bin_edges(np.log10(values[values > 0]), bins="auto"))
    bins = np.logspace(np.log10(values.min()), np.log10(values.max()), n_bins)
    bins = bins if log_scale else "auto"

    # Log X
    plt.figure()
    plt.hist(values, bins=bins, edgecolor="black")
    plt.title(f"Histogram {column}")
    if log_scale:
        plt.xscale("log")
    plt.xlabel(f"{column}")
    plt.ylabel("Liczebność")
    plt.savefig(f"{folder}/histogram_{column}.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.boxplot(values)
    plt.title(f"Wykres pudełkowy {column}")
    if log_scale:
        plt.yscale("log")
    plt.ylabel(f"{column}")
    plt.savefig(f"{folder}/boxplot_{column}.png", dpi=300, bbox_inches="tight")
    plt.close()

correlation_data = data[
    ["positive", "negative", "recommendations", "achievements", "metacritic_score", "review_score"]
].copy()

correlation_data["metacritic_score"] = correlation_data["metacritic_score"].replace(0, np.nan)
correlation = correlation_data.corr(method="spearman")

plt.figure(figsize=(10, 8))
sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
)
plt.title("Macierz korelacji Spearmana")
plt.xticks(rotation=40, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{folder_wykresy}/macierz_korelacji.png", dpi=300, bbox_inches="tight")
plt.close()

feature_groups = {
    column: correlation_data[[column]].to_numpy(dtype=float)
    for column in correlation_data.columns
}
for column in ("tags", "genres", "categories"):
    vectors = data[column].apply(
        lambda value: ast.literal_eval(value) if isinstance(value, str) else value
    )
    feature_groups[column] = np.asarray(vectors.tolist(), dtype=float)

group_correlation = pd.DataFrame(
    index=list(feature_groups), columns=list(feature_groups), dtype=float
)
for i, (name_x, values_x) in enumerate(feature_groups.items()):
    for j, (name_y, values_y) in enumerate(feature_groups.items()):
        if j > i:
            break
        value = distance_correlation(values_x, values_y)
        group_correlation.loc[name_x, name_y] = value
        group_correlation.loc[name_y, name_x] = value

plt.figure(figsize=(12, 10))
sns.heatmap(
    group_correlation,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    vmin=0,
    vmax=1,
    square=True,
    cbar_kws={"label": "Siła zależności (bez kierunku)"},
)
plt.title(
    "Macierz korelacji odległościowej — całe grupy cech\n"
    "Losowa próba do 2000 gier na parę, seed=42"
)
plt.xticks(rotation=40, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{folder_wykresy}/macierz_korelacji_grup.png", dpi=300, bbox_inches="tight")
plt.close()
