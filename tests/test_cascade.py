import pytest

from gatekeeper.cascade import rejection_reason
from gatekeeper.schemas import ChatRequest
from test_proxy_e2e import REQUEST


def output(content, finish="stop", **message):
    return {"choices": [{"finish_reason": finish,
                         "message": {"role": "assistant", "content": content, **message}}]}


@pytest.mark.parametrize("content,finish,reason", [("", "stop", "empty"), ("ok", "stop", "too_short"),
                         ("Sorry, I cannot answer without more context.", "stop", "refusal_or_uncertainty"),
                         ("A perfectly valid answer.", "length", "incomplete"),
                         ("A perfectly valid answer.", "stop", None)])
def test_text_guard(content, finish, reason):
    assert rejection_reason(ChatRequest.model_validate(REQUEST), output(content, finish), 3) == reason


@pytest.mark.parametrize("content,accepted", [('{"value":7}', True), ('{"value":"seven"}', False),
                         ('{"value":7,"value":8}', False), ('{"value":NaN}', False),
                         ('```json\n{"value":7}\n```', False)])
def test_structured_outputs(content, accepted):
    spec = {"type": "json_schema", "json_schema": {"name": "count", "schema": {
        "type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"],
        "additionalProperties": False}}}
    request = ChatRequest.model_validate({**REQUEST, "response_format": spec})
    assert (rejection_reason(request, output(content), 3) is None) == accepted


def test_external_schema_ref_is_not_resolved():
    request = ChatRequest.model_validate({**REQUEST, "response_format": {"type": "json_schema",
        "json_schema": {"schema": {"$ref": "https://example.com/schema"}}}})
    assert rejection_reason(request, output('{}'), 3) == "invalid_json_schema_response"
