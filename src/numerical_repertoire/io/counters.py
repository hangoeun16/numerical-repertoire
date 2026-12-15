"""Counter-only CSV interchange, including the anonymised study schema."""

import csv
from pathlib import Path

from ..models import Observation

FIELDS = (
    "study_id",
    "row_index",
    "assistant_index",
    "role",
    "main",
    "model",
    "kind",
    "value",
    "exact",
    "number_text",
    "unit",
    "display",
    "format",
    "platform",
    "platform_source",
)
REQUIRED = set(FIELDS[:12])


def _bool(value):
    s = value.strip().lower()
    if s in ("true", "1", "1.0"):
        return True
    if s in ("false", "0", "0.0"):
        return False
    raise ValueError("Invalid boolean in counter CSV")


def write_counters(stream, rows):
    """Write only counter fields. Caller must first supply safe study labels."""
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    for r in rows:
        writer.writerow(
            dict(
                study_id=r.conversation_key,
                row_index=r.position,
                assistant_index="" if r.reply_index is None else r.reply_index,
                role=r.author,
                main=r.on_main_path,
                model=r.model,
                kind=r.kind,
                value=r.value,
                exact=r.format == "exact_int",
                number_text=r.number_text,
                unit=r.unit,
                display=r.display,
                format=r.format,
                platform=r.platform,
                platform_source=r.platform_source,
            )
        )


def read_counters(path):
    """Read either CLI exports or the published study CSV without reindexing."""
    rows = []
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED <= set(reader.fieldnames or ()):
            raise ValueError(
                "Counter CSV is missing required columns: "
                + ", ".join(sorted(REQUIRED - set(reader.fieldnames or ())))
            )
        for line, r in enumerate(reader, 2):
            try:
                unit = r["unit"]
                exact = _bool(r["exact"])
                display = r["display"]
                fmt = r.get("format") or (
                    "exact_int"
                    if exact
                    else "ko_unit"
                    if unit in ("만", "천")
                    else "abbr_" + str(len(display.split(".")[1].rstrip("kKmM"))) + "dp"
                    if "." in display
                    else "abbr_int"
                )
                if exact != (fmt == "exact_int"):
                    raise ValueError("Inconsistent format and exact flag")
                rows.append(
                    Observation(
                        r["study_id"],
                        int(r["assistant_index"]) if r["assistant_index"] else None,
                        int(r["row_index"]),
                        r["model"],
                        _bool(r["main"]),
                        r["role"],
                        r["kind"],
                        fmt,
                        display,
                        float(r["value"]),
                        platform=r.get("platform") or "unknown",
                        platform_source=r.get("platform_source") or "unknown",
                        number_text=r["number_text"],
                        unit=unit,
                    )
                )
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                raise ValueError(f"Invalid counter CSV row {line}") from e
    return rows
