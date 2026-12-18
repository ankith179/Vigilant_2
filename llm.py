"""Local LLM judge through Ollama. Optional, evidence-bound, strict.

Default model qwen3:8b (CPU/local), GPU config qwen3:14b. The model
only judges one requirement against retrieved evidence and returns
strict JSON. Any timeout, HTTP error, invalid JSON, unknown evidence
id or bad label falls back to unresolved. It never edits code and
never upgrades its own links to deterministic provenance.
No secrets: local Ollama needs no key, and none is read or sent.
"""
import json
import urllib.error
import urllib.request

from config import settings

LABELS = {"supported", "contradicted", "unresolved"}
AXES = ("trace", "consistency", "test_obligation", "contract_authority")


def _budget(text, limit):
    return text if len(text) <= limit else text[:limit] + "\n[truncated]"


_TEMPLATE = (
    "Judge requirement against evidence only. Reply JSON only: "
    '{{"decision":"supported|contradicted|unresolved",'
    '"axes":{{"trace":"...","consistency":"...",'
    '"test_obligation":"...","contract_authority":"..."}},'
    '"confidence":0.0,"evidence_ids":["id"],'
    '"reason":"short"}}\nRequirement: {requirement}'
    "\nEvidence: {evidence}")


def build_prompt(requirement_text, evidence_json):
    """Judge prompt via a LangChain PromptTemplate chain when
    langchain-core is installed, else the identical plain format.
    Same text either way; LangChain owns templating, not deciding.
    """
    try:
        from langchain_core.prompts import PromptTemplate
        from langchain_core.runnables import RunnableLambda
        chain = PromptTemplate.from_template(_TEMPLATE) \
            | RunnableLambda(lambda value: value.to_string())
        return chain.invoke({"requirement": requirement_text,
                             "evidence": evidence_json})
    except ImportError:
        # Plain fallback: substitute only the two placeholders;
        # str.format would choke on the JSON braces in the template.
        return (_TEMPLATE.replace("{{", "{").replace("}}", "}")
                .replace("{requirement}", requirement_text)
                .replace("{evidence}", evidence_json))


class OllamaClient:
    """Small Ollama /api/generate client, temperature 0, JSON mode."""

    def __init__(self, model=None, url=None, timeout=None, transport=None,
                 context_tokens=None, evidence_chars=None):
        self.model = model or settings.llm_model
        self.url = (url or settings.ollama_url).rstrip("/")
        self.timeout = settings.llm_timeout if timeout is None else timeout
        self.context_tokens = context_tokens or settings.context_tokens
        self.evidence_chars = evidence_chars or settings.evidence_chars
        self.transport = transport  # injectable for tests, no network

    @classmethod
    def gpu(cls, **kwargs):
        return cls(model=settings.llm_gpu_model, **kwargs)

    def _post(self, payload):
        if self.transport is not None:
            return self.transport(payload)
        request = urllib.request.Request(
            self.url + "/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            return json.loads(reply.read().decode())

    def judge(self, requirement, evidence_items):
        """Return validated verdict dict, or unresolved fallback dict."""
        fallback = {"decision": "unresolved", "axes": {},
                    "confidence": 0.0, "evidence_ids": [],
                    "reason": "llm unavailable or invalid, human review",
                    "model": self.model, "provenance": "llm"}
        evidence = []
        used = 0
        for item in evidence_items:
            text = _budget(item.text, max(200, self.evidence_chars // 4))
            if used + len(text) > self.evidence_chars:
                break
            used += len(text)
            evidence.append({"id": item.id, "kind": item.kind,
                             "path": item.path, "line": item.line,
                             "symbol": item.name, "text": text})
        if not evidence:
            fallback["reason"] = "no evidence for llm judge"
            return fallback
        prompt = build_prompt(_budget(requirement.text, 1000),
                              json.dumps(evidence))
        payload = {"model": self.model, "prompt": prompt, "stream": False,
                   "format": "json",
                   "options": {"temperature": 0, "seed": 0,
                               "num_ctx": self.context_tokens}}
        try:
            reply = self._post(payload)
            verdict = json.loads(reply.get("response", ""))
        except (OSError, ValueError, AttributeError,
                urllib.error.URLError):
            return fallback
        return validate_verdict(verdict, {e["id"] for e in evidence},
                                self.model) or fallback


def validate_verdict(verdict, evidence_ids, model=""):
    """Strict schema check. Returns None on any violation."""
    if not isinstance(verdict, dict):
        return None
    if verdict.get("decision") not in LABELS:
        return None
    axes = verdict.get("axes")
    if not isinstance(axes, dict) or set(axes) != set(AXES):
        return None
    if any(axes[axis] not in LABELS for axis in AXES):
        return None
    confidence = verdict.get("confidence")
    if not isinstance(confidence, (int, float)) \
            or isinstance(confidence, bool) \
            or not 0.0 <= confidence <= 1.0:
        return None
    cited = verdict.get("evidence_ids")
    if not isinstance(cited, list) or not cited \
            or any(not isinstance(i, str) or i not in evidence_ids
                   for i in cited):
        return None
    reason = verdict.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None
    return {"decision": verdict["decision"], "axes": dict(axes),
            "confidence": float(confidence), "evidence_ids": list(cited),
            "reason": reason.strip()[:300], "model": model,
            "provenance": "llm"}
