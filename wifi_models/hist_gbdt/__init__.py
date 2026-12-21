from sklearn.ensemble import HistGradientBoostingClassifier


def build(seed):
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                                          early_stopping=False, random_state=seed)
