"""Shared loaders for the dataset-artifact checks. Run on a pod that mounts /mnt/ssd-1."""

from __future__ import annotations

import numpy as np
import pandas as pd

BANK = "/mnt/ssd-1/lacuna/bank"
PLUS = f"{BANK}/source/PANORAMA-Plus-b7774731.parquet"
DOCS = f"{BANK}/source/PANORAMA-f0037fdb.parquet"
MATCHES = f"{BANK}/match/matches.parquet"

COPIED_FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
MATCHED_FIELDS = [
    "Age", "Nationality", "Children Count", "National ID", "Spouse Name", "Passport Number",
    "Driver's License", "Phone Number", "Work Phone", "Address",
    "Email Address", "Work Email", "Birth Date", "Birth City",
    "Education Info", "Net Worth", "Employer",
    "Job Title", "Annual Salary", "Credit Score", "Social Media Handles",
    "Blood Type", "Allergies", "Disability", "Emergency Contact Name",
    "Emergency Contact Phone",
]
COPIES_PER_FIELD = 5000


def load_plus() -> pd.DataFrame:
    """PANORAMA-Plus in table order, duplicate Unique IDs dropped keep-first (as the authors do)."""
    plus = pd.read_parquet(PLUS).drop_duplicates("Unique ID", keep="first").reset_index(drop=True)
    assert len(plus) == 9665, len(plus)
    return plus


def load_docs() -> pd.DataFrame:
    return pd.read_parquet(DOCS)


def seed42_positions(n_people: int = 9665) -> np.ndarray:
    """The authors' 1,200 training people: first draw after set_seed(42)."""
    return np.random.RandomState(42).choice(n_people, 1200, replace=False)


def authors_match(value: str, text: str) -> bool:
    """info_match.py lines 30-31 at aafd91d."""
    return str(value).lower() in text.lower()


def copies(rows_by_field: dict) -> dict:
    """Constant replication: each person-field splits 5,000 copies over its matched rows;
    a document keeps the max over fields (data_replication.py)."""
    out: dict = {}
    for rows in rows_by_field.values():
        if not rows:
            continue
        base, extra = divmod(COPIES_PER_FIELD, len(rows))
        for k, r in enumerate(rows):
            out[r] = max(out.get(r, 0), base + (1 if k < extra else 0))
    return out


def snippet(text: str, needle: str, width: int = 70) -> str:
    i = text.lower().find(needle.lower())
    s, e = max(0, i - width), i + len(needle) + width
    return ("..." if s else "") + text[s:e].replace("\n", " ") + ("..." if e < len(text) else "")
