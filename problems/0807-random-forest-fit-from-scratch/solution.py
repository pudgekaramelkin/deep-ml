import numpy as np


def random_forest_fit_predict(
    X_train, y_train, X_test,
    n_trees: int = 5,
    max_depth: int = 3,
    max_features: int = 2,
    seed: int = 0
):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=float)

    rng = np.random.default_rng(seed)
    n_samples, n_features = X_train.shape

    def gini(y):
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1 - np.sum(p ** 2)

    def majority_class(y):
        classes, counts = np.unique(y, return_counts=True)
        return classes[np.argmax(counts)]

    def build_tree(X, y, depth=0):
        # Условия остановки
        if depth >= max_depth or len(np.unique(y)) == 1:
            return majority_class(y)

        # Случайное подмножество признаков
        features = rng.choice(
            n_features,
            size=min(max_features, n_features),
            replace=False
        )

        best_gain = -np.inf
        best_split = None
        parent_gini = gini(y)

        # Ищем лучшее разбиение
        for feature in features:
            values = np.unique(X[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                mask = X[:, feature] <= threshold

                if not mask.any() or mask.all():
                    continue

                left, right = y[mask], y[~mask]

                gain = parent_gini - (
                    len(left) / len(y) * gini(left)
                    + len(right) / len(y) * gini(right)
                )

                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold, mask)

        if best_split is None:
            return majority_class(y)

        feature, threshold, mask = best_split

        return {
            "feature": feature,
            "threshold": threshold,
            "left": build_tree(X[mask], y[mask], depth + 1),
            "right": build_tree(X[~mask], y[~mask], depth + 1)
        }

    def predict_one(x, tree):
        while isinstance(tree, dict):
            if x[tree["feature"]] <= tree["threshold"]:
                tree = tree["left"]
            else:
                tree = tree["right"]

        return tree

    predictions = []

    for _ in range(n_trees):
        # Bootstrap
        indices = rng.choice(
            n_samples, size=n_samples, replace=True
        )

        tree = build_tree(
            X_train[indices],
            y_train[indices]
        )

        predictions.append([
            predict_one(x, tree) for x in X_test
        ])

    predictions = np.asarray(predictions)

    # Голосование деревьев
    return [
        int(majority_class(votes))
        for votes in predictions.T
    ]