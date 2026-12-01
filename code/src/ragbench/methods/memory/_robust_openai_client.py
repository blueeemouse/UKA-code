from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, ModelSize
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.prompts.models import Message

logger = logging.getLogger(__name__)

_DEBUG_LOG = Path("/tmp/zep_graphiti_json_failures.log")


def _extract_text(message) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                v = item.get("text") or item.get("content")
                if isinstance(v, str) and v.strip():
                    parts.append(v.strip())
        if parts:
            return "\n".join(parts)
    return ""


def _coerce_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _normalize_relation_type(value) -> str:
    relation = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "RELATES_TO")).strip("_")
    relation = re.sub(r"_+", "_", relation)
    return relation.upper() or "RELATES_TO"


def _parse_json_payload(payload: str) -> Any:
    """Multi-stage JSON parser that handles code fences, truncation, and lenient parsing."""

    def _close_json_fragment(fragment: str) -> str:
        candidate = re.sub(r",\s*$", "", fragment.strip())
        stack = []
        in_string = False
        escape = False
        pairs = {"{": "}", "[": "]"}
        rev = {"}": "{", "]": "["}
        for ch in candidate:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch in pairs:
                stack.append(ch)
            elif ch in rev and stack and stack[-1] == rev[ch]:
                stack.pop()
        if in_string:
            candidate += '"'
        while stack:
            candidate += pairs[stack.pop()]
        return re.sub(r",\s*([}\]])", r"\1", candidate)

    cleaned = payload.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    candidates = [cleaned]
    for opener, closer in (("{", "}"), ("[", "]")):
        s = cleaned.find(opener)
        e = cleaned.rfind(closer)
        if s != -1 and e != -1 and e > s:
            candidates.append(cleaned[s : e + 1])

    decoder = json.JSONDecoder()
    last_error = None
    seen = set()

    for candidate in candidates:
        for variant in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            if not variant or variant in seen:
                continue
            seen.add(variant)

            try:
                return json.loads(variant)
            except json.JSONDecodeError as exc:
                last_error = exc

            try:
                parsed, _ = decoder.raw_decode(variant)
                return parsed
            except json.JSONDecodeError as exc:
                last_error = exc

            for parser_name in ("dirtyjson", "demjson3"):
                try:
                    if parser_name == "dirtyjson":
                        import dirtyjson
                        return dirtyjson.loads(variant)
                    import demjson3
                    return demjson3.decode(variant)
                except Exception as exc:
                    last_error = exc

            balanced = _close_json_fragment(variant)
            if balanced != variant:
                try:
                    return json.loads(balanced)
                except json.JSONDecodeError as exc:
                    last_error = exc
                try:
                    parsed, _ = decoder.raw_decode(balanced)
                    return parsed
                except json.JSONDecodeError as exc:
                    last_error = exc
                for parser_name in ("dirtyjson", "demjson3"):
                    try:
                        if parser_name == "dirtyjson":
                            import dirtyjson
                            return dirtyjson.loads(balanced)
                        import demjson3
                        return demjson3.decode(balanced)
                    except Exception as exc:
                        last_error = exc

            for closer_ch in ("}", "]"):
                end = variant.rfind(closer_ch)
                while end != -1:
                    truncated = re.sub(r",\s*([}\]])", r"\1", variant[: end + 1])
                    try:
                        return json.loads(truncated)
                    except json.JSONDecodeError as exc:
                        last_error = exc
                    for parser_name in ("dirtyjson", "demjson3"):
                        try:
                            if parser_name == "dirtyjson":
                                import dirtyjson
                                return dirtyjson.loads(truncated)
                            import demjson3
                            return demjson3.decode(truncated)
                        except Exception as exc:
                            last_error = exc
                    balanced_trunc = _close_json_fragment(truncated)
                    if balanced_trunc != truncated:
                        try:
                            return json.loads(balanced_trunc)
                        except json.JSONDecodeError as exc:
                            last_error = exc
                    end = variant.rfind(closer_ch, 0, end)

    if last_error is not None:
        raise last_error
    raise json.JSONDecodeError("Empty JSON payload", payload, 0)


def _normalize_entity_items(items) -> dict[str, list[dict[str, Any]]]:
    normalized = []
    seen = set()
    for item in items or []:
        if isinstance(item, str):
            name = item.strip()
            lowered = name.lower()
            if name and lowered not in seen:
                seen.add(lowered)
                normalized.append({"name": name, "entity_type_id": 0})
            continue
        if not isinstance(item, dict):
            continue
        name = (item.get("name") or item.get("entity") or item.get("text")
                or item.get("label") or item.get("entity_name"))
        if not isinstance(name, str) or not name.strip():
            continue
        lowered = name.strip().lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        normalized.append({"name": name.strip(), "entity_type_id": 0})
        if len(normalized) >= 16:
            break
    return {"extracted_entities": normalized}


def _normalize_edge_items(items) -> dict[str, list[dict[str, Any]]]:
    normalized = []
    seen = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue

        # Graphiti <= 0.24 used numeric entity IDs here.  The version pinned by
        # this repository (0.29.x) uses the entity names from the ENTITIES list
        # instead.  Keep the current Graphiti schema intact; numeric IDs cannot
        # be safely converted without the entity list, so legacy ID-only items
        # are ignored rather than emitted as an invalid response model.
        src = item.get("source_entity_name") or item.get("source_name")
        tgt = item.get("target_entity_name") or item.get("target_name")
        if not isinstance(src, str) or not src.strip():
            src = item.get("source") if isinstance(item.get("source"), str) else None
        if not isinstance(tgt, str) or not tgt.strip():
            tgt = item.get("target") if isinstance(item.get("target"), str) else None
        if isinstance(src, str):
            src = src.strip()
        if isinstance(tgt, str):
            tgt = tgt.strip()

        fact = (item.get("fact") or item.get("description")
                or item.get("sentence") or item.get("text"))
        if (not src or not tgt or src.casefold() == tgt.casefold()
                or not isinstance(fact, str) or not fact.strip()):
            continue
        relation = _normalize_relation_type(
            item.get("relation_type") or item.get("predicate")
            or item.get("relation") or item.get("edge_type") or item.get("type"))
        episode_indices = []
        raw_episode_indices = item.get("episode_indices")
        if isinstance(raw_episode_indices, list):
            episode_indices = [
                index for index in (_coerce_int(value) for value in raw_episode_indices)
                if index is not None
            ]
        if not episode_indices:
            episode_indices = [0]

        key = (relation, src.casefold(), tgt.casefold(), fact.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        normalized.append({
            "source_entity_name": src,
            "target_entity_name": tgt,
            "relation_type": relation,
            "fact": fact.strip(),
            "valid_at": item.get("valid_at") or item.get("start_time"),
            "invalid_at": item.get("invalid_at") or item.get("end_time"),
            "episode_indices": episode_indices,
        })
        if len(normalized) >= 24:
            break
    return {"edges": normalized}


def _normalize_string_list(parsed, key, alt_keys) -> dict[str, list[str]]:
    if isinstance(parsed, list):
        return {key: [str(v).strip() for v in parsed if str(v).strip()]}
    if isinstance(parsed, dict):
        for k in (key, *alt_keys):
            if isinstance(parsed.get(k), list):
                return {key: [str(v).strip() for v in parsed[k] if str(v).strip()]}
    return {key: []}


def _normalize_payload_for_schema(parsed, response_model) -> Any:
    if response_model is None:
        return parsed
    model_name = getattr(response_model, "__name__", "")

    if model_name == "ExtractedEntities":
        if isinstance(parsed, dict) and "extracted_entities" in parsed:
            return _normalize_entity_items(parsed["extracted_entities"])
        if isinstance(parsed, dict):
            for k in ("entities", "entity_nodes", "items", "results", "extractedNodes"):
                if k in parsed:
                    return _normalize_entity_items(parsed[k])
            if any(k in parsed for k in ("name", "entity", "text", "label")):
                return _normalize_entity_items([parsed])
        return _normalize_entity_items(parsed if isinstance(parsed, list) else [])

    if model_name == "ExtractedEdges":
        if isinstance(parsed, dict) and "edges" in parsed:
            return _normalize_edge_items(parsed["edges"])
        if isinstance(parsed, dict):
            for k in ("facts", "relationships", "relations", "triples", "items", "extracted_edges"):
                if k in parsed:
                    return _normalize_edge_items(parsed[k])
            if any(k in parsed for k in ("relation_type", "predicate", "relation",
                                          "source_entity_id", "target_entity_id",
                                          "source_entity_name", "target_entity_name",
                                          "source_name", "target_name", "fact")):
                return _normalize_edge_items([parsed])
        return _normalize_edge_items(parsed if isinstance(parsed, list) else [])

    if model_name == "MissingFacts":
        return _normalize_string_list(parsed, "missing_facts",
                                       ("facts", "missed_facts", "extracted_facts", "items"))

    if model_name == "MissedEntities":
        return _normalize_string_list(parsed, "missed_entities",
                                       ("entities", "missing_entities", "items"))

    return parsed


_FALLBACK_EMPTY: dict[str, list] = {"extracted_entities": [], "edges": [],
                                      "missing_facts": [], "missed_entities": []}


class RobustOpenAIGenericClient(OpenAIGenericClient):
    """OpenAI-compatible Graphiti client with tolerant JSON parsing.

    Local 7B models frequently produce invalid JSON that breaks the base client's
    ``json.loads``, triggering expensive retries. This subclass intercepts the
    response with multi-stage parsing (code-fence extraction, raw_decode,
    dirtyjson / demjson3 fallback, fragment balancing) and emits an LLM repair
    prompt when all parsing attempts fail. As a last resort it returns an empty
    result so ingestion can continue.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_usage_stats()

    def reset_usage_stats(self) -> None:
        """Reset low-level Graphiti LLM accounting for the next prepare stage."""
        self._usage_stats = {
            "call_count": 0,
            "successful_call_count": 0,
            "failed_call_count": 0,
            "usage_call_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0.0,
        }

    def get_usage_stats(self) -> dict[str, int | float]:
        """Return a snapshot of API calls made by Graphiti's LLM client."""
        return dict(self._usage_stats)

    def _record_usage(self, response, latency_ms: float, *, failed: bool = False) -> None:
        usage = getattr(response, "usage", None) if response is not None else None
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        self._usage_stats["call_count"] += 1
        self._usage_stats["latency_ms"] += float(latency_ms)
        if failed:
            self._usage_stats["failed_call_count"] += 1
        else:
            self._usage_stats["successful_call_count"] += 1
        if usage is not None:
            self._usage_stats["usage_call_count"] += 1
        self._usage_stats["prompt_tokens"] += prompt_tokens
        self._usage_stats["completion_tokens"] += completion_tokens

    def _model_name(self) -> str:
        return str(getattr(self, "model", "") or "")

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
    ) -> dict[str, Any]:
        openai_messages: list[dict[str, str]] = []
        for m in messages:
            content = self._clean_input(m.content)
            if m.role == "user":
                openai_messages.append({"role": "user", "content": content})
            elif m.role == "system":
                openai_messages.append({"role": "system", "content": content})

        response_format: dict[str, Any] = {"type": "json_object"}
        if response_model is not None:
            schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
            model_name = getattr(response_model, "__name__", "")
            extra = ""
            if model_name == "ExtractedEntities":
                extra = (" Keep only the most salient unique entities. "
                         "Do not emit duplicates or pronouns. Prefer no more than 16 entities.")
            elif model_name == "ExtractedEdges":
                extra = (" Keep only the most salient unique facts. "
                         "Do not emit duplicates. Prefer no more than 24 edges.")
            openai_messages.insert(0, {
                "role": "system",
                "content": ("Return only one valid JSON object matching this schema exactly. "
                            f"Schema: {schema_json}.{extra}"),
            })

        request_kwargs: dict[str, Any] = {
            "model": self.model or "gpt-4.1-mini",
            "messages": openai_messages,
            "temperature": self.temperature,
            "max_tokens": min(max_tokens or self.max_tokens, self.max_tokens),
            "response_format": response_format,
        }
        # Only needed for Qwen3+thinking; no-op for Qwen2.5
        try:
            request_kwargs["extra_body"] = {
                "enable_thinking": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        except Exception:
            pass

        request_t0 = time.perf_counter()
        try:
            response = await self.client.chat.completions.create(**request_kwargs)
        except Exception:
            self._record_usage(None, (time.perf_counter() - request_t0) * 1000.0, failed=True)
            raise
        self._record_usage(response, (time.perf_counter() - request_t0) * 1000.0)
        result = _extract_text(response.choices[0].message)
        if not result:
            from graphiti_core.llm_client.errors import EmptyResponseError
            raise EmptyResponseError("LLM returned an empty response")

        # Stage 1: parse with enhanced parser
        parsed = None
        try:
            parsed = _parse_json_payload(result)
            parsed = _normalize_payload_for_schema(parsed, response_model)
            if response_model is not None:
                response_model.model_validate(parsed)
            return parsed
        except Exception as exc:
            _log_failure("initial_parse", response_model, result, exc)

        # Stage 2: repair prompt
        repair_prompt = (
            "Repair or rewrite the JSON below so it becomes a valid JSON object "
            "that matches the target schema exactly. Return only the corrected JSON object."
        )
        if response_model is not None:
            repair_prompt += (
                "\n\nTarget schema:\n"
                f"{json.dumps(response_model.model_json_schema(), ensure_ascii=False)}"
            )
        repair_source = json.dumps(parsed, ensure_ascii=False) if parsed is not None else result
        repair_kwargs: dict[str, Any] = {
            "model": self.model or "gpt-4.1-mini",
            "messages": [
                {"role": "system", "content": repair_prompt},
                {"role": "user", "content": repair_source},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            repair_kwargs["extra_body"] = {
                "enable_thinking": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        except Exception:
            pass

        repair_t0 = time.perf_counter()
        try:
            repair_resp = await self.client.chat.completions.create(**repair_kwargs)
        except Exception:
            self._record_usage(None, (time.perf_counter() - repair_t0) * 1000.0, failed=True)
            raise
        self._record_usage(repair_resp, (time.perf_counter() - repair_t0) * 1000.0)
        repaired = _extract_text(repair_resp.choices[0].message)
        try:
            repaired_parsed = _parse_json_payload(repaired)
            repaired_parsed = _normalize_payload_for_schema(repaired_parsed, response_model)
            if response_model is not None:
                response_model.model_validate(repaired_parsed)
            return repaired_parsed
        except Exception as exc:
            _log_failure("repair_parse", response_model, repaired, exc)

        # Stage 3: fallback — empty results so ingestion continues
        model_name = getattr(response_model, "__name__", "") if response_model else ""
        fallback = _FALLBACK_EMPTY.get(model_name, {})
        if response_model is not None and fallback:
            try:
                response_model.model_validate(fallback)
                return fallback
            except Exception:
                pass
        return fallback if fallback else (parsed if parsed is not None else {})


def _log_failure(stage: str, response_model, payload: str, error: Exception) -> None:
    try:
        entry = {
            "stage": stage,
            "response_model": getattr(response_model, "__name__", None),
            "error": repr(error),
            "payload": payload[:2000],
        }
        _DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
        with _DEBUG_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
