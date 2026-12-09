import json
from math import isfinite
import re

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from .schemas import ChatRequest

_REFUSAL = re.compile(
    r"^\s*(?:(?:sorry|i(?:'m| am) sorry)[,.!:\s]+)?(?:as an ai\b|"
    r"i (?:can(?:not|'t)|am unable to|won't|do not have enough information to|"
    r"don't have enough information to|am not (?:sure|certain)|don't know)\b|"
    r"i'm (?:unable to|not (?:sure|certain))\b|"
    r"(?:there is |there's )?insufficient information\b)", re.I,
)
_WORDS = re.compile(r"\w+")


def strict_json(text: str | bytes | bytearray):
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON keys")
        return result

    def finite_float(raw):
        value = float(raw)
        if not isfinite(value):
            raise ValueError("JSON number exceeds finite precision")
        return value

    return json.loads(text, parse_constant=invalid_constant, parse_float=finite_float, object_pairs_hook=unique_keys)


def rejection_reason(chat: ChatRequest, payload: dict, min_words: int) -> str | None:
    choices = payload.get("choices", [])
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        return "incomplete"
    message = choices[0].get("message", {})
    content = message.get("content")
    if message.get("role") != "assistant" or message.get("refusal") or message.get("tool_calls"):
        return "refusal_or_non_text"
    if not isinstance(content, str) or not content.strip():
        return "empty"
    format_spec = chat.response_format or {}
    format_type = format_spec.get("type", "text")
    if format_type == "text":
        if _REFUSAL.search(content.replace("’", "'")):
            return "refusal_or_uncertainty"
        if len(_WORDS.findall(content)) < min_words:
            return "too_short"
        return None
    if format_type not in {"json_object", "json_schema"}:
        return "unsupported_response_format"
    try:
        decoded = strict_json(content)
        if format_type == "json_object":
            return None if isinstance(decoded, dict) else "not_a_json_object"
        schema = format_spec["json_schema"]["schema"]
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, registry=Registry()).validate(decoded)
    except (ValueError, TypeError, KeyError, RecursionError, Unresolvable, SchemaError, ValidationError):
        return "invalid_json_schema_response"
    return None
