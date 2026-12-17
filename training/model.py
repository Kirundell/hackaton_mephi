"""Единое правило выбора класса для оценки и инференса."""

import json

import lightgbm as lgb
import numpy as np

from data_preprocessing.label_trends import DATA


MODEL_PATH = DATA.parent / "models/direction_1m.json"


def classify(probabilities, weight):
    # Порядок классов LightGBM: снижение, нейтральный, рост.
    return np.argmax(probabilities * [weight, 1.0, weight], axis=1) - 1


def load_model():
    artifact = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    return lgb.Booster(model_str=artifact["model"]), artifact["direction_weight"]
