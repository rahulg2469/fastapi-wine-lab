"""Data loading and splitting for the Wine dataset."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    """Return features X, labels y, feature names and class names."""
    wine = load_wine()
    return wine.data, wine.target, list(wine.feature_names), list(wine.target_names)


def split_data(X, y):
    """Stratified train/test split so every class appears in both sets."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
