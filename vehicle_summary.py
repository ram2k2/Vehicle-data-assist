import csv
import io
import math
import re
from statistics import mean


_COLUMN_ALIASES = {
    "distance": (
        "total distance (km)",
        "total distance km",
        "odometer (km)",
        "odometer km",
    ),
    "fuel": (
        "fuel efficiency",
        "average fuel efficiency",
    ),
    "soh": (
        "high voltage battery state of health (soh)",
        "high voltage battery state of health soh",
        "battery state of health",
        "battery soh",
        "state of health",
    ),
    "speed": (
        "current vehicle speed",
        "vehicle speed",
        "current speed",
        "speed",
    ),
}
_INVALID_VALUES = {"", "NV", "NA"}
_NUMBER_PREFIX = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _normalize_header(value: str) -> str:
    """Normalize punctuation and whitespace while preserving all header words."""
    value = (value or "").strip().casefold()
    value = re.sub(r"[()\[\].,:]", " ", value)
    return " ".join(value.split())


def _resolve_columns(fieldnames):
    normalized_headers = {
        _normalize_header(header): header
        for header in fieldnames
        if header
    }

    resolved = {}
    for key, aliases in _COLUMN_ALIASES.items():
        match = None
        for alias in aliases:
            match = normalized_headers.get(_normalize_header(alias))
            if match:
                break

        if match is None:
            alias_words = tuple(_normalize_header(alias).split() for alias in aliases)
            candidates = []
            for normalized, original in normalized_headers.items():
                if any(
                    all(word in normalized.split() for word in words)
                    for words in alias_words
                ):
                    candidates.append(original)
            match = candidates[0] if len(candidates) == 1 else None

        resolved[key] = match

    return resolved


def _parse_numeric(value):
    """Return (number, trailing unit) or None for invalid/non-numeric values."""
    text = str(value or "").strip()
    if text.upper() in _INVALID_VALUES:
        return None

    normalized = text.replace(",", "")
    match = _NUMBER_PREFIX.match(normalized)
    if not match:
        return None

    try:
        number = float(match.group(0))
    except ValueError:
        return None

    if not math.isfinite(number):
        return None

    unit = normalized[match.end():].strip().strip("()% ")
    return number, unit


def _unit_from_header(header: str) -> str:
    match = re.search(r"[([]\s*([^\])]+?)\s*[)\]]", header)
    return match.group(1).strip() if match else ""


def _format_number(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def summarize_vehicle_csv(csv_content: str, filename: str = "uploaded_data.csv") -> str:
    """Calculate vehicle metrics from a semicolon-delimited CSV."""
    reader = csv.DictReader(io.StringIO(csv_content or ""), delimiter=";")
    if not reader.fieldnames:
        return "**Summary**\n\nCould not summarize the CSV because it is empty or has no header row."

    resolved = _resolve_columns(reader.fieldnames)
    columns = {key: [] for key in _COLUMN_ALIASES}

    for row in reader:
        for key, header in resolved.items():
            if header is None:
                continue
            parsed = _parse_numeric(row.get(header))
            if parsed is not None:
                columns[key].append(parsed)

    def unit_for(key, default=""):
        header = resolved[key]
        if header:
            unit = _unit_from_header(header)
            if unit:
                return unit
        for _, observed_unit in columns[key]:
            if observed_unit:
                return observed_unit
        return default

    def unavailable(key):
        return not resolved[key] or not columns[key]

    if unavailable("distance"):
        total_distance = "Not available (column missing or no valid values)"
    else:
        values = [value for value, _ in columns["distance"]]
        distance = values[-1] - values[0]
        total_distance = f"{_format_number(distance)} km"

    if unavailable("fuel"):
        average_fuel = "Not available (column missing or no valid values)"
    else:
        fuel_unit = unit_for("fuel")
        average_fuel = _format_number(mean(value for value, _ in columns["fuel"]))
        if fuel_unit:
            average_fuel += f" {fuel_unit}"

    if unavailable("soh"):
        latest_soh = "Not available (column missing or no valid values)"
    else:
        soh_unit = unit_for("soh", "%")
        latest_soh = f"{_format_number(columns['soh'][-1][0])} {soh_unit}"

    if unavailable("speed"):
        average_speed = "Not available (column missing or no valid values)"
    else:
        speed_unit = unit_for("speed", "km/h")
        average_speed = f"{_format_number(mean(value for value, _ in columns['speed']))} {speed_unit}"

    return (
        "**Summary**\n\n"
        f"- **Total Distance:** {total_distance}\n"
        f"- **Average Fuel Efficiency:** {average_fuel}\n"
        f"- **Latest Battery SOH:** {latest_soh}\n"
        f"- **Average Vehicle Speed:** {average_speed}\n\n"
        f"_Data extracted from {filename}_"
    )
