"""Shared PLUTO feature values for training and A5."""

from datetime import date
from math import isfinite

FEATURES = ("zipcode", "bldgclass", "lotarea", "bldgarea", "unitsres", "building_age")
CATEGORICAL = FEATURES[:2]
NUMERIC = FEATURES[2:]


def number(value, minimum=0):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) and parsed >= minimum else None


def zip_code(value):
    parsed = number(value, 10000)
    if parsed is None or not parsed.is_integer() or parsed > 99999:
        return None
    return str(int(parsed))


def build_features(lot, sale_date):
    """Translate a mapping of lower-case PLUTO fields into model inputs."""
    year = date.fromisoformat(str(sale_date)[:10]).year
    built = number(lot.get("yearbuilt"), 1)
    age = year - int(built) if built is not None and built.is_integer() and built <= year else None
    return {
        "zipcode": zip_code(lot.get("zipcode")),
        "bldgclass": str(lot.get("bldgclass") or "").strip().upper() or None,
        "lotarea": number(lot.get("lotarea")),
        "bldgarea": number(lot.get("bldgarea")),
        "unitsres": number(lot.get("unitsres")),
        "building_age": age,
    }
