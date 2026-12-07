"""Search-R1 action truncation and parsing (no framework imports)."""

import re

_ACTION_RE = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)


def postprocess_response_text(text: str) -> str:
    """Stop at the first ``</search>``, otherwise the first ``</answer>``."""
    if "</search>" in text:
        return text.split("</search>")[0] + "</search>"
    if "</answer>" in text:
        return text.split("</answer>")[0] + "</answer>"
    return text


def parse_action(prediction: str):
    """Return ``(action, content)`` using Search-R1's first-tag rule.

    ``action`` is ``"search"``, ``"answer"``, or ``None`` when the text is invalid.
    """
    if not isinstance(prediction, str):
        return None, ""
    match = _ACTION_RE.search(prediction)
    if not match:
        return None, ""
    return match.group(1), match.group(2).strip()


def wrap_information(passages: str, template: str) -> str:
    body = "" if passages is None else str(passages).strip()
    if "{passages}" in template:
        return template.replace("{passages}", body)
    return template + body


def passages_to_search_r1_string(retrieval_result) -> str:
    """Search-R1 passage layout: ``Doc {n}(Title: {title}) {text}\\n`` (1-based)."""
    formatted = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        formatted += f"Doc {idx + 1}(Title: {title}) {text}\n"
    return formatted


def unwrap_search_tool_output(tool_output: str) -> str:
    """Turn the skyrl tool JSON payload into the passage string."""
    if not isinstance(tool_output, str):
        return "" if tool_output is None else str(tool_output)
    stripped = tool_output.strip()
    if not stripped.startswith("{"):
        return tool_output
    try:
        import json
        payload = json.loads(stripped)
    except Exception:
        return tool_output
    if isinstance(payload, dict) and "result" in payload:
        result = payload["result"]
        return "" if result is None else str(result)
    return tool_output
