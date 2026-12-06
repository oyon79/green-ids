"""Shared settings. Every script imports from here so all students use the same values."""
from pathlib import Path

SEED = 42                      # one seed for splits, models, sampling

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "train_test_network.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Columns that identify devices/sessions and would inflate accuracy (see proposal 5.1)
LEAKAGE_COLS = [
    "src_ip", "dst_ip", "src_port", "dst_port", "dns_query", "http_uri",
    "http_user_agent", "ssl_subject", "ssl_issuer", "weird_addl",
]

LABEL = "label"                # 0 normal, 1 attack
TYPE = "type"                  # normal + 9 attack classes

# Split sizes (train/val/test = 60/20/20)
TEST_SIZE = 0.20
VAL_SIZE_OF_REST = 0.25        # 25% of the remaining 80% = 20% of all

# Test-set ratios as (normal share, attack share)
RATIOS = {"50_50": (50, 50), "90_10": (90, 10), "99_1": (99, 1)}

# Energy measurement
COUNTRY_ISO = "BGD"
N_REPEATS = 10
