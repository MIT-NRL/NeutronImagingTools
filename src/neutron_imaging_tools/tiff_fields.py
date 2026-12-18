"""Read named TIFF metadata and identify explicit numeric selections without pixels."""

from dataclasses import dataclass
import json
import math
import re


@dataclass(frozen=True)
class TiffField:
    code: int
    tag: str
    name: str
    value: str
    number: float | None
    unit: str
    dtype: str
    raw: str

    @property
    def selector(self):
        return f"TIFF[{self.code}] {self.name}"


def is_selector(key):
    return isinstance(key, str) and bool(re.fullmatch(r"TIFF\[[0-9]{1,5}\] [^\r\n]+", key))


def _items(name, value):
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _items(f"{name}:{key}" if name else key, item)
    else:
        yield name, value


def _entries(tag):
    if tag.valuebytecount > 1024 * 1024:
        yield tag.name, f"[{tag.valuebytecount:,} bytes, omitted]"
        return
    value = tag.value
    if isinstance(value, str):
        if value.lstrip().startswith("{"):
            try:
                yield from _items("", json.loads(value))
                return
            except (ValueError, RecursionError):
                pass
        if tag.name == "DateTime":
            yield tag.name, value
            return
        for line in re.split(r"[;\r\n]+", value):
            parts = re.split(r"[:=](?=[^:=]*$)", line, maxsplit=1)
            if len(parts) == 2 and parts[0].strip():
                yield parts[0].strip(), parts[1].strip()
            elif line.strip():
                yield tag.name, line.strip()
        if not value.strip():
            yield tag.name, ""
    else:
        yield tag.name, value


def tiff_fields(page):
    """Keep tag number and field name together because private IDs can be reused."""
    for tag in page.tags.values():
        original = str(tag.value) if tag.valuebytecount <= 1024 * 1024 else ""
        for name, raw in _entries(tag):
            value = str(raw)
            match = re.fullmatch(
                r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*([a-zµ°%/]+)?\s*",
                value, re.I,
            )
            number = float(match[1]) if match else None
            if number is not None and not math.isfinite(number):
                number = None
            if tag.dtype.name in ("RATIONAL", "SRATIONAL") and tag.count == 1:
                numerator, denominator = raw
                number = numerator / denominator if denominator else None
            yield TiffField(
                tag.code, tag.name, name or tag.name, value, number,
                (match[2] or "") if match else "", tag.dtype.name, original,
            )


def selected_field(page, selector):
    matches = [field for field in tiff_fields(page) if field.selector == selector]
    if len(matches) == 1 and matches[0].number is not None:
        return matches[0]
