from pathlib import Path
from time import perf_counter

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import model


def get_best_features(model_name):
    features, removed = [], set()
    completed = False
    output_path = Path(__file__).resolve().parent / "build" / "wyniki" / "wyniki_exp1.txt"
    for line in output_path.read_text(encoding="utf-8").splitlines():
        name, _, details = line.partition(" | ")
        if name.casefold() != model_name.strip().casefold():
            continue
        if details.startswith("Iteracja: 1 | Bez: "):
            features.append(details.split(" | ")[1].removeprefix("Bez: "))
        elif details.startswith("USUNIĘTO: "):
            removed.add(details.split(" | ")[0].removeprefix("USUNIĘTO: "))
        elif details.startswith("Wynik końcowy: "):
            completed = True
    if not completed or not features:
        raise ValueError(f"Brak kompletnych wyników cech dla modelu: {model_name}")
    return [feature for feature in features if feature not in removed]


def evaluate(estimator, data, columns):
    start = perf_counter()
    classifier = clone(estimator)
    classifier.fit(data["X_train"][columns], data["y_train"])
    predictions = classifier.predict(data["X_val"][columns])
    accuracy = accuracy_score(data["y_val"], predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        data["y_val"], predictions, average="macro", zero_division=0
    )
    metrics = {"Accuracy": accuracy, "Precision (macro)": precision,
               "Recall (macro)": recall, "F1 (macro)": f1}
    return metrics, perf_counter() - start


def main():
    data = model.load_data()
    models = { #COMMENTED OUT ARE THE OPTIMAL PARAMETERS FOUND THROUGH GRID SEARCH
        "k-NN": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
            #StandardScaler(),
            #KNeighborsClassifier(n_neighbors=64, p=2, weights="uniform")
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
            #n_estimators=600, criterion="gini", max_depth=None,
            #max_features="sqrt", min_samples_leaf=1, min_samples_split=10,
            #random_state=42, n_jobs=-1
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
            #StandardScaler(),
            #LogisticRegression(C=0.01, penalty="l2", solver="lbfgs",
                #max_iter=2000, random_state=42)
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42
            #criterion="gini", max_depth=10, min_samples_leaf=2,
            #min_samples_split=2, splitter="best", random_state=42
        ),
    }
    groups = {}
    for column in data["X_train"].columns:
        feature = next((prefix for prefix in ("tags", "genres", "categories")
                        if column.startswith(f"{prefix}_")), column)
        groups.setdefault(feature, []).append(column)
    output_path = Path(__file__).resolve().parent / "build" / "wyniki" / "wyniki_exp1.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output:
        def log(message):
            print(message, flush=True)
            print(message, file=output, flush=True)

        states = {}
        for name, estimator in models.items():
            columns = list(data["X_train"].columns)
            metrics, seconds = evaluate(estimator, data, columns)
            states[name] = (columns, metrics)
            metric_text = " | ".join(f"{key}: {value:.4%}" for key, value in metrics.items())
            log(f"{name} | Bazowy | {metric_text} | Czas: {seconds:.3f} s")

        for name, estimator in models.items():
            columns, current_metrics = states[name]
            current_accuracy = current_metrics["Accuracy"]
            features = list(groups)
            iteration = 1

            while len(features) > 1:
                iteration_start = perf_counter()
                best_feature = None
                best_accuracy = current_accuracy
                best_metrics = current_metrics

                for feature in features:
                    selected = [value for value in columns if value not in groups[feature]]
                    metrics, seconds = evaluate(estimator, data, selected)
                    accuracy = metrics["Accuracy"]
                    improvement_pp = 100 * (accuracy - current_accuracy)
                    metric_text = " | ".join(f"{key}: {value:.4%}" for key, value in metrics.items())
                    log(
                        f"{name} | Iteracja: {iteration} | Bez: {feature} | "
                        f"{metric_text} | Zmiana: {improvement_pp:+.4f} p.p. | "
                        f"Czas: {seconds:.3f} s"
                    )

                    if improvement_pp > 0.5 + 1e-10 and accuracy > best_accuracy:
                        best_feature = feature
                        best_accuracy = accuracy
                        best_metrics = metrics

                iteration_seconds = perf_counter() - iteration_start
                if best_feature is None:
                    log(f"{name} | STOP: brak poprawy > 0,5 p.p. | Czas iteracji: {iteration_seconds:.3f} s")
                    break

                improvement_pp = 100 * (best_accuracy - current_accuracy)
                features.remove(best_feature)
                columns = [value for value in columns if value not in groups[best_feature]]
                current_accuracy = best_accuracy
                current_metrics = best_metrics
                metric_text = " | ".join(f"{key}: {value:.4%}" for key, value in current_metrics.items())
                log(
                    f"{name} | USUNIĘTO: {best_feature} | "
                    f"Poprawa: {improvement_pp:+.4f} p.p. | "
                    f"{metric_text} | Pozostało kolumn: {len(columns)} | "
                    f"Czas iteracji: {iteration_seconds:.3f} s"
                )
                iteration += 1

            metric_text = " | ".join(f"{key}: {value:.4%}" for key, value in current_metrics.items()
                                     if key != "Accuracy")
            log(f"{name} | Wynik końcowy: {current_accuracy:.4%} | {metric_text} | Kolumn: {len(columns)}\n")
            states[name] = (columns, current_metrics)

        for name, estimator in models.items():
            columns, _ = states[name]
            metrics, seconds = evaluate(estimator, data, columns)
            metric_text = " | ".join(f"{key}: {value:.4%}" for key, value in metrics.items())
            log(
                f"{name} | Ponowny test po selekcji | {metric_text} | "
                f"Kolumn: {len(columns)} | Czas: {seconds:.3f} s"
            )


if __name__ == "__main__":
    main()
