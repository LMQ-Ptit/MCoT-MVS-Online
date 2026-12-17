"""Validate the Qwen object used by the service and benchmark telemetry."""

import json


def parse_model_response(raw_text):
    if not isinstance(raw_text, str):
        return None

    fields = ("target", "retained", "deleted")
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw_text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw_text, index)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(
            isinstance(obj.get(field), str) and obj[field].strip() for field in fields
        ):
            return {field: obj[field] for field in fields}
    return None
