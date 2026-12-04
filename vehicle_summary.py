import csv
import io
import math
import re
from statistics import mean


_REQUIRED_COLUMNS = {
    "distance": "Total distance (km)",
    "fuel": "Fuel efficiency",
    "soh": "High voltage battery State of Health (SOH).",
    "speed": "Current vehicle speed.",
}
_INVALID_VALUES = {"", "NV", "NA"}
_NUMBER_PREFIX = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _normalize_header(value: str) -> str:
    return " ".join((value or "").strip().casefold().split())


def _parse_numeric(value):
    """Return (number, trailing unit) or None for invalid/non-numeric values."""
    text = str(value or "").strip()
    if text.upper() in _INVALID_VALUES:
        return None

    # CSV numeric values may use a thousands separator; remove it before parsing.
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
    """Calculate the requested vehicle summary from valid semicolon-delimited CSV values."""
    reader = csv.DictReader(io.StringIO(csv_content or ""), delimiter=";")
    if not reader.fieldnames:
        return "**Summary**\n\nCould not summarize the CSV because it is empty or has no header row."

    headers = {_normalize_header(header): header for header in reader.fieldnames if header}
    resolved = {
        key: headers.get(_normalize_header(label))
        for key, label in _REQUIRED_COLUMNS.items()
    }
    columns = {key: [] for key in _REQUIRED_COLUMNS}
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
        fuel_unit = unit_for("fuel", "unit not specified")
        average_fuel = f"{_format_number(mean(value for value, _ in columns['fuel']))} {fuel_unit}"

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
