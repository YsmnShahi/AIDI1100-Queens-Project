import csv
import json
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from import_pluto import extract_queens, load, transform
from inference import get_features
from main import app


def test_feature_parity():
    example_path = Path(__file__).resolve().parents[1] / "final_model" / "example.json"
    example = json.loads(example_path.read_text(encoding="utf-8"))
    expected = example["features"]
    bbl, actual = get_features(example["address"], date.fromisoformat(example["sale_date"]))

    assert bbl == example["bbl"]
    assert len(actual) == len(expected) == 11
    assert list(actual) == list(expected)
    for name, value in expected.items():
        assert type(actual[name]) is type(value), name
        assert actual[name] == value, name


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as api:
        yield api


GOOD_REQUEST = {"address": "91-11 68 AVENUE", "sale_date": "2025-06-15"}
DATE_ERROR = "Enter a valid calendar date in YYYY-MM-DD format."
ADDRESS_ERROR = "Enter a nonblank Queens address with a house number and street name."
PROPERTY_ERROR = (
    "PLUTO cannot confirm a one- to three-family home. "
    "Check the building class and residential unit count."
)


def test_predict_success(client):
    response = client.post("/predict", json=GOOD_REQUEST)
    assert response.status_code == 200
    assert response.json() == {
        "probability_above_median": 0.33123886371061007,
        "predicted_class": 0,
        "bbl": "4031820022",
        "model_version": "queens-catboost-v1",
        "pluto_version": "24v2",
    }


@pytest.mark.parametrize(
    "payload, status, message",
    [
        pytest.param(
            dict(GOOD_REQUEST, address="999-99 68 AVENUE"), 404,
            "No Queens lot found. Check the house number and street name.", id="unknown",
        ),
        pytest.param(
            dict(GOOD_REQUEST, address="108-20 68 ROAD"), 409,
            "Multiple Queens lots match. Verify the tax lot before requesting a prediction.",
            id="ambiguous",
        ),
        pytest.param(dict(GOOD_REQUEST, sale_date="2025-02-30"), 422, DATE_ERROR, id="invalid-date"),
        pytest.param(dict(GOOD_REQUEST, sale_date="2025-6-15"), 422, DATE_ERROR, id="date-format"),
        pytest.param({"address": "91-11 68 AVENUE"}, 422, DATE_ERROR, id="missing-date"),
        pytest.param(dict(GOOD_REQUEST, address="  "), 422, ADDRESS_ERROR, id="blank-address"),
        pytest.param({"sale_date": "2025-06-15"}, 422, ADDRESS_ERROR, id="missing-address"),
        pytest.param(dict(GOOD_REQUEST, address="147-64 WELLER LANE"), 422, PROPERTY_ERROR, id="four-family"),
        pytest.param(dict(GOOD_REQUEST, address="117-43 168 STREET"), 422, PROPERTY_ERROR, id="unit-mismatch"),
    ],
)
def test_predict_error(client, payload, status, message):
    response = client.post("/predict", json=payload)
    assert response.status_code == status
    assert response.json() == {"detail": message}


def run_test_etl(destination):
    archive = Path(__file__).resolve().parents[1] / "data/test_negative_area/test_input.zip"
    lots, rejects, _ = transform(extract_queens(archive))
    load(lots, rejects, destination=destination)


def test_etl_rejects_negative_area(tmp_path):
    run_test_etl(tmp_path)
    with (tmp_path / "queens_lots.csv").open(encoding="utf-8", newline="") as clean:
        assert [row["bbl"] for row in csv.DictReader(clean)] == ["4135720097"]
    with (tmp_path / "rejects.csv").open(encoding="utf-8", newline="") as rejected:
        rows = list(csv.DictReader(rejected))
    assert len(rows) == 1
    assert rows[0]["bbl"] == "4031820022"
    assert rows[0]["lotarea"] == "-100"
    assert rows[0]["reason"] == "Lot area cannot be negative"


def test_etl_rerun_creates_no_duplicates(tmp_path):
    run_test_etl(tmp_path)
    clean = tmp_path / "queens_lots.csv"
    rejected = tmp_path / "rejects.csv"
    first_run = (clean.read_bytes(), rejected.read_bytes())

    run_test_etl(tmp_path)
    assert (clean.read_bytes(), rejected.read_bytes()) == first_run
