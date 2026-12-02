from pathlib import Path
from time import perf_counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import model


def main():
    data = model.load_data()
    X_train = data["X_train"].drop(columns=["metacritic_score"])
    X_test = data["X_test"].drop(columns=["metacritic_score"])

    classifier = RandomForestClassifier(
        n_estimators=600, criterion="gini", max_depth=None,
        max_features="sqrt", min_samples_leaf=1, min_samples_split=10,
        random_state=42, n_jobs=-1
    )

    start = perf_counter()
    classifier.fit(X_train, data["y_train"])
    predictions = classifier.predict(X_test)
    accuracy = accuracy_score(data["y_test"], predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        data["y_test"], predictions, average="macro", zero_division=0
    )
    seconds = perf_counter() - start

    result = (
        "Random Forest — dane testowe, bez metacritic_score\n"
        f"Trening: {len(X_train)} gier | Test: {len(X_test)} gier\n"
        f"Accuracy: {accuracy:.4%}\n"
        f"Precision (macro): {precision:.4%}\n"
        f"Recall (macro): {recall:.4%}\n"
        f"F1 (macro): {f1:.4%}\n"
        f"Czas uczenia i oceny: {seconds:.3f} s\n"
    )
    print(result, end="", flush=True)
    output_path = Path(__file__).resolve().parent / "build" / "wyniki" / "test_random_forest.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
