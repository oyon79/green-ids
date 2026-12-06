"""Small test: measure a Decision Tree on the saved training split.
Run:  python -m pytest tests/test_energy.py -s
(uses 3 repeats and short loops so it finishes quickly)"""
from sklearn.tree import DecisionTreeClassifier
from src.config import SEED, LABEL, TYPE
from src.split import load_split
from src.energy import measure_inference, measure_training


def test_energy_functions():
    train = load_split("train").sample(20000, random_state=SEED)
    X, y = train.drop(columns=[LABEL, TYPE]), train[LABEL]
    make = lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED).fit(X, y)

    tr = measure_training(make, n_repeats=3)
    model = make()
    inf = measure_inference(model.predict, X.iloc[:1000], n_repeats=3, min_seconds=2.0)
    print("\ntraining :", tr)
    print("inference:", inf)

    assert tr["train_energy_j"] > 0 and tr["train_seconds"] > 0
    assert inf["energy_j_per_1000"] > 0
    assert inf["latency_ms_per_flow"] > 0
    assert inf["co2_g_per_1000"] > 0
    # Stable reading: spread across repeats should be well below the mean
    assert inf["energy_j_per_1000_std"] < inf["energy_j_per_1000"]
