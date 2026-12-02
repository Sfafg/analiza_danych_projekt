from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import plotly.express as px
import pandas as pd
import model
import utils


def plot_grid_search(grid_search, score, top_n=None):
    results = pd.DataFrame(grid_search.cv_results_)
    param_cols = [col for col in results.columns if col.startswith("param_")]
    df = results[param_cols + [score]].copy()
    df.columns = [
        col.replace("param_", "") if col.startswith("param_") else col
        for col in df.columns
    ]
    for col in param_cols:
        col = col.replace("param_", "")

        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).astype("category").cat.codes

    dimensions = [col for col in df.columns if df[col].nunique() > 1]

    if top_n is not None:
        df = df.nlargest(top_n, score)
    fig = px.parallel_coordinates(
        df,
        dimensions=dimensions,
        color=score,
        title=f"Grid Search Results - {grid_search.estimator.__class__.__name__}",
    )

    fig.show()

    return fig


folder = utils.prepare_build_dir("exp_grid_search")


models = {
    "k-NN": (
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {
            "kneighborsclassifier__n_neighbors": [1, 2, 4, 8, 16, 32],
            "kneighborsclassifier__weights": ["uniform", "distance"],
            "kneighborsclassifier__p": [1, 2],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": [100, 200, 400, 800],
            "criterion": ["gini", "entropy", "log_loss"],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
            "class_weight": [None, "balanced", "balanced_subsample"],
        },
    ),
    "Logistic Regression": (
        make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=42),
        ),
        {
            "logisticregression__C": [0.01, 0.1, 1, 10, 100],
            "logisticregression__penalty": ["l2"],
            "logisticregression__solver": ["lbfgs"],
        },
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {
            "criterion": ["gini", "entropy"],
            "splitter": ["best", "random"],
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
    ),
}

for model_name, m in models.items():
    _model, params = m

    data = model.load_data(model_name)
    val_fold = [-1] * len(data["X_train"]) + [0] * len(data["X_val"])
    X_combined = pd.concat([data["X_train"], data["X_val"]])
    y_combined = pd.concat([data["y_train"], data["y_val"]])
    ps = PredefinedSplit(val_fold)

    grid_search = GridSearchCV(
        estimator=_model,
        param_grid=params,
        cv=ps,
        scoring="accuracy",
        n_jobs=-1,
        verbose=3,
    )
    grid_search.fit(X_combined, y_combined)
    print("Best parameters:", grid_search.best_params_)
    print(
        "Test accuracy:",
        grid_search.best_estimator_.score(data["X_val"], data["y_val"]),
    )

    fig = plot_grid_search(grid_search, score="mean_test_score")
    fig.write_html(folder + f"/{model_name}_paralel_coordinates.html")
