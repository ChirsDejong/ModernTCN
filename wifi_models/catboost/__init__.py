from catboost import CatBoostClassifier


def build(seed):
    return CatBoostClassifier(iterations=120, depth=4, learning_rate=0.05, random_seed=seed,
                              verbose=False, allow_writing_files=False, thread_count=1)
