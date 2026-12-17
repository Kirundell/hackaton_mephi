"""Параметры обучения LightGBM и выбора весов на валидации для 1m."""

PARAMS = {
    "objective": "multiclass", "num_class": 3, "learning_rate": 0.12,
    "num_leaves": 15, "min_data_in_leaf": 500, "max_bin": 127,
    "deterministic": True, "force_col_wise": True, "num_threads": 4,
    "seed": 42, "verbosity": -1,
}
ROUNDS = 50
WEIGHTS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
