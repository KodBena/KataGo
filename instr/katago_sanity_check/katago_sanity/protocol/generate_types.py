"""Generate Python TypedDict response views from the canonical JSON Schema.

Run from instr/katago_sanity_check:
    python -m katago_sanity.protocol.generate_types
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("analysis-response-v1.schema.json")
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "protocol_types.py"


def _type_expr(spec: dict[str, Any]) -> str:
    if "$ref" in spec:
        return spec["$ref"].rsplit("/", 1)[-1]
    if "const" in spec:
        return f"Literal[{spec['const']!r}]"
    if "enum" in spec:
        values = ", ".join(repr(value) for value in spec["enum"])
        return f"Literal[{values}]"
    for union_key in ("oneOf", "anyOf"):
        if union_key in spec:
            return " | ".join(f"({_type_expr(item)})" for item in spec[union_key])
    value_type = spec.get("type")
    if isinstance(value_type, list):
        return " | ".join(_type_for_name(name, spec) for name in value_type)
    return _type_for_name(value_type, spec)


def _type_for_name(value_type: str | None, spec: dict[str, Any]) -> str:
    if value_type == "array":
        return f"list[{_type_expr(spec.get('items', {}))}]"
    if value_type == "object":
        return "dict[str, Any]"
    return {
        "string": "str", "integer": "int", "number": "int | float",
        "boolean": "bool", "null": "None",
    }.get(value_type, "Any")


def render_types(schema: dict[str, Any]) -> str:
    lines = [
        '"""Generated from protocol/analysis-response-v1.schema.json; do not edit by hand."""',
        "from __future__ import annotations", "",
        "from typing import Any, Literal, NotRequired, Required, TypedDict", "",
    ]
    for name, definition in schema["$defs"].items():
        if definition.get("type") == "object" and "properties" in definition:
            lines.append(f"class {name}(TypedDict, total=False):")
            required = set(definition.get("required", []))
            if not definition["properties"]:
                lines.append("    pass")
            else:
                for field, spec in definition["properties"].items():
                    qualifier = "Required" if field in required else "NotRequired"
                    lines.append(f"    {field}: {qualifier}[{_type_expr(spec)}]")
            lines.append("")
        else:
            lines.extend([f"{name} = {_type_expr(definition)}", ""])
    lines.extend([
        "AnalysisResponse = AnalysisResult | NoResults | AnalysisError | AnalysisWarning", ""
    ])
    return "\n".join(lines)


def main() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    OUTPUT_PATH.write_text(render_types(schema), encoding="utf-8")


if __name__ == "__main__":
    main()
