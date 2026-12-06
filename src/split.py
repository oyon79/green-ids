"""Step 2: split ONCE into train/val/test (60/20/20) and build the ratio test sets.

Run:  python -m src.split
Every later experiment must load these saved files (see load_split below).
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import (PROCESSED, SEED, LABEL, TYPE, TEST_SIZE,
                        VAL_SIZE_OF_REST, RATIOS)


def make_ratio_set(test, normal_share, attack_share, seed=SEED):
    """Keep ALL normal flows, undersample attacks to reach the target ratio.
    Attacks are sampled with the same fraction in every attack type (stratified)."""
    normal = test[test[LABEL] == 0]
    attack = test[test[LABEL] == 1]
    n_attack = round(len(normal) * attack_share / normal_share)
    frac = min(1.0, n_attack / len(attack))
    attack = attack.groupby(TYPE, group_keys=False).sample(frac=frac, random_state=seed)
    return pd.concat([normal, attack]).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_split(name):
    """name: train, val, test, test_50_50, test_90_10 or test_99_1"""
    return pd.read_csv(PROCESSED / f"{name}.csv")


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED / "clean.csv")
    # stratify on the attack type so mitm (rare) is present in every split
    rest, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TYPE], random_state=SEED)
    train, val = train_test_split(rest, test_size=VAL_SIZE_OF_REST, stratify=rest[TYPE], random_state=SEED)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.reset_index(drop=True).to_csv(PROCESSED / f"{name}.csv", index=False)
        print(name, part.shape)
    for key, (n, a) in RATIOS.items():
        s = make_ratio_set(test, n, a)
        s.to_csv(PROCESSED / f"test_{key}.csv", index=False)
        print(f"test_{key}", s.shape, "attack share %.2f%%" % (100 * s[LABEL].mean()))
