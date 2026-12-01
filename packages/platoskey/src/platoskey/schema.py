"""Stdlib-only validator for the Key Card v0 JSON Schema.

Supports exactly the JSON Schema keywords used by ``spec/key-card-v0.schema.json``:
``type`` (incl. union with ``null``), ``const``, ``enum``, ``pattern``, ``required``,
``properties``, ``additionalProperties``, ``items``, ``minItems``, ``maxItems``,
``minimum``, ``oneOf`` and local ``$ref`` (``#/$defs/...``). Unknown keywords are
rejected at load time so the validator cannot silently drift from the spec.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import resources
from typing import Any

SCHEMA_VERSION = "0.1.0"

_SUPPORTED = {
    "$schema", "$id", "$defs", "$ref", "title", "description", "default",
    "type", "const", "enum", "pattern", "required", "properties",
    "additionalProperties", "items", "minItems", "maxItems", "minimum", "oneOf",
}


class CardValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Key Card failed schema validation:\n  - " + "\n  - ".join(errors))


@lru_cache(maxsize=1)
def load_schema() -> dict:
    text = resources.files("platoskey").joinpath("schemas/key-card-v0.schema.json").read_text()
    schema = json.loads(text)
    _check_keywords(schema, "#")
    return schema


def _check_keywords(node: Any, path: str) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if path.endswith("/properties") or path.endswith("/$defs"):
                _check_keywords(v, f"{path}/{k}")
                continue
            if k not in _SUPPORTED:
                raise RuntimeError(f"schema keyword {k!r} at {path} not supported by platoskey validator")
            if k in ("properties", "$defs"):
                _check_keywords(v, f"{path}/{k}")
            elif k in ("items", "additionalProperties") and isinstance(v, dict):
                _check_keywords(v, f"{path}/{k}")
            elif k == "oneOf":
                for i, sub in enumerate(v):
                    _check_keywords(sub, f"{path}/oneOf/{i}")


def _type_ok(value: Any, t: str) -> bool:
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and value.is_integer()
        )
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "string":
        return isinstance(value, str)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    raise RuntimeError(f"unknown type {t}")


def _resolve(root: dict, ref: str) -> dict:
    if not ref.startswith("#/"):
        raise RuntimeError(f"only local refs supported, got {ref}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _validate(value: Any, schema: dict, root: dict, path: str, errors: list[str]) -> None:
    if "$ref" in schema:
        _validate(value, _resolve(root, schema["$ref"]), root, path, errors)
        return
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, t) for t in types):
            errors.append(f"{path}: expected type {types}, got {type(value).__name__} ({value!r:.60})")
            return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if "pattern" in schema and isinstance(value, str) and not re.search(schema["pattern"], value):
        errors.append(f"{path}: {value!r} does not match pattern {schema['pattern']}")
    if "minimum" in schema and isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: allows at most {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                _validate(item, schema["items"], root, f"{path}[{i}]", errors)
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required field {req!r}")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                _validate(v, props[k], root, f"{path}.{k}", errors)
            elif "additionalProperties" in schema:
                ap = schema["additionalProperties"]
                if ap is False:
                    errors.append(f"{path}: unexpected field {k!r}")
                elif isinstance(ap, dict):
                    _validate(v, ap, root, f"{path}.{k}", errors)
    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            sub_errors: list[str] = []
            _validate(value, sub, root, path, sub_errors)
            matches += not sub_errors
        if matches != 1:
            errors.append(f"{path}: must match exactly one oneOf branch (matched {matches})")


def validate_card(card: Any) -> list[str]:
    """Return a list of schema violations (empty list == valid)."""
    schema = load_schema()
    errors: list[str] = []
    _validate(card, schema, schema, "$", errors)
    return errors


def assert_valid_card(card: Any) -> None:
    errors = validate_card(card)
    if errors:
        raise CardValidationError(errors)
