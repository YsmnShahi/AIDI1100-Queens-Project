"""Queens address lookup, feature preparation and prediction with the saved A4 model."""

import csv
import hashlib
import json
from collections import namedtuple
from datetime import date
from functools import cache
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from features import PLUTO_FIELDS, build_features
from finalize_model import model_frame

LOTS_CSV = Path(__file__).resolve().parent / "data/processed/queens_lots.csv"
METADATA = Path(__file__).resolve().parent / "final_model/metadata.json"
MODEL = METADATA.with_name("model.cbm")
EXPECTED_UNITS = {
    **{f"A{digit}": "1" for digit in range(10)},
    **{code: "2" for code in ("B1", "B2", "B3", "B9")},
    "C0": "3",
}


def normalize_address(address: str) -> str:
    """Match the PLUTO import's case and spacing rules, preserving hyphens."""
    return " ".join(address.upper().split())


class UnknownAddressError(LookupError):
    """No clean Queens lot matches the address."""


class AmbiguousAddressError(LookupError):
    """Several distinct Queens lots match the address."""


class UnsupportedPropertyError(ValueError):
    """PLUTO cannot confirm a supported one- to three-family home."""


@cache
def load_address_lookup():
    """Read the clean CSV once per process, keeping all lots at each address."""
    lookup = {}
    with LOTS_CSV.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        Lot = namedtuple("Lot", next(reader))
        for fields in reader:
            lot = Lot(*fields)
            # ETL already normalized the addresses and enforced unique BBLs.
            lookup.setdefault(lot.address, []).append(lot)
    return lookup


def _find_unique_lot(address: str):
    """Resolve ambiguity before checking property eligibility."""
    matches = load_address_lookup().get(normalize_address(address))
    if not matches:
        raise UnknownAddressError("No Queens lot found. Check the house number and street name.")
    if len(matches) > 1:
        raise AmbiguousAddressError(
            "Multiple Queens lots match. Verify the tax lot before requesting a prediction."
        )
    return matches[0]


def find_bbl(address: str) -> str:
    """Return the unique BBL regardless of property type."""
    return _find_unique_lot(address).bbl


def get_lot_inputs(address: str) -> tuple[str, dict[str, str]]:
    """Return the BBL and raw A4 fields for a supported Queens home."""
    lot = _find_unique_lot(address)
    expected = EXPECTED_UNITS.get(lot.bldgclass)
    if expected is None or lot.unitsres != expected:
        raise UnsupportedPropertyError(
            "PLUTO cannot confirm a one- to three-family home. Check the building class and residential unit count."
        )
    return lot.bbl, {name: getattr(lot, name) for name in PLUTO_FIELDS}


@cache
def load_metadata() -> dict:
    return json.loads(METADATA.read_text(encoding="utf-8"))


def get_features(address: str, sale_date: date) -> tuple[str, dict]:
    """Select A4 inputs in saved order, preserving missing values for parity checks."""
    bbl, lot = get_lot_inputs(address)
    candidates = build_features(lot, sale_date)
    return bbl, {name: candidates[name] for name in load_metadata()["features"]}


def prepare_model_frame(features: dict) -> pd.DataFrame:
    """Apply A4's categorical and numeric missing-value conventions."""
    return model_frame(pd.DataFrame([features]), load_metadata())


@cache
def load_model() -> CatBoostClassifier:
    """Verify and cache the frozen A4 classifier for this process."""
    metadata = load_metadata()
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Saved model checksum does not match A4 metadata.")
    model = CatBoostClassifier()
    model.load_model(str(MODEL))
    if list(model.feature_names_) != metadata["features"]:
        raise ValueError("Saved model feature order does not match A4 metadata.")
    return model


def predict(address: str, sale_date: date) -> dict:
    """Estimate the probability of an above-median sale for one supported lot."""
    bbl, features = get_features(address, sale_date)
    frame = prepare_model_frame(features)
    metadata = load_metadata()
    model = load_model()
    positive = list(model.classes_).index(metadata["positive_class"])
    probability = float(model.predict_proba(frame)[0, positive])
    return {
        "probability_above_median": probability,
        "predicted_class": int(probability >= metadata["evaluation_threshold"]),
        "bbl": bbl,
        "model_version": metadata["model_version"],
        "pluto_version": metadata["pluto_version"],
    }
