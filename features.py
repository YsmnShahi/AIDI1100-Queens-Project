"""Prediction-time features shared by training and serving."""

from math import isfinite

PLUTO_FIELDS = (
    "zipcode", "lotarea", "bldgarea", "resarea", "bldgclass", "proxcode",
    "numfloors", "unitsres", "garagearea", "yearbuilt", "yearalter1",
    "yearalter2", "builtfar",
)
FEATURE_NAMES = (
    "zipcode", "lotarea", "bldgarea", "resarea_per_unit", "bldgclass",
    "proxcode", "numfloors", "unitsres", "garagearea", "building_age",
    "years_since_alteration", "builtfar",
)


def number(value, *, allow_zero=False):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        return None
    return result


def zip_code(value):
    result = number(value)
    if result is not None and result.is_integer() and 10000 <= result <= 99999:
        return str(int(result))
    return None


def valid_year(value, sale_year):
    year = number(value)
    if year is not None and year.is_integer() and 1000 <= year <= sale_year:
        return int(year)
    return None


def build_features(lot, sale_date):
    """Return ordered features from a PLUTO lot mapping and a datetime.date."""
    units = number(lot["unitsres"])
    if units is not None and not units.is_integer():
        units = None
    residential_area = number(lot["resarea"])
    year = valid_year(lot["yearbuilt"], sale_date.year)
    alterations = [valid_year(lot[field], sale_date.year)
                   for field in ("yearalter1", "yearalter2")]
    latest = max((value for value in alterations if value is not None), default=None)
    proximity = number(lot["proxcode"])
    return {
        "zipcode": zip_code(lot["zipcode"]),
        "lotarea": number(lot["lotarea"]),
        "bldgarea": number(lot["bldgarea"]),
        "resarea_per_unit": residential_area / units if residential_area and units else None,
        "bldgclass": str(lot["bldgclass"] or "").strip().upper() or None,
        "proxcode": str(int(proximity)) if proximity in (1, 2, 3) else None,
        "numfloors": number(lot["numfloors"]),
        "unitsres": units,
        "garagearea": number(lot["garagearea"], allow_zero=True),
        "building_age": sale_date.year - year if year is not None else None,
        "years_since_alteration": sale_date.year - latest if latest is not None else None,
        "builtfar": number(lot["builtfar"], allow_zero=True),
    }
