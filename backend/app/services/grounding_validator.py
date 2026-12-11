"""Phase 6.7: Semantic claim-level entailment and grounding verification service."""

import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal, Optional

from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.services.embedding_service import _get_gemini_client
from app.services.gemini_service import GenerationError, RETRYABLE_STATUS_CODES

logger = logging.getLogger(__name__)

EntailmentVerdict = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]

MAX_VERIFIER_CLAIMS_PER_BATCH = 30
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ABBREV_RE = re.compile(
    r"\b(e\.g|i\.e|vs|etc|dr|mr|mrs|ms|prof|sr|jr|inc|ltd|no|fig|eq|vol|pp?|u\.s|u\.k|e\.u)\.",
    re.IGNORECASE,
)
_UNSAFE_COMPOUND_SPLIT_RE = re.compile(
    r"\b(?:if|unless|when|whenever|provided\s+that|assuming|"
    r"compared\s+to|compared\s+with|versus|vs\.?|whereas|while|"
    r"more\s+than|less\s+than|higher\s+than|lower\s+than|better\s+than|worse\s+than|rather\s+than|"
    r"because|since|therefore|thus|hence|consequently|due\s+to|"
    r"neither|nor|not\s+only|both)\b",
    re.IGNORECASE,
)
_DEPENDENT_CLAUSE_START_RE = re.compile(
    r"^(?:because|since|unless|until|although|though|whereas|while|if|when|"
    r"than|therefore|thus|hence|consequently|however|nevertheless|otherwise|"
    r"instead|then|so\s+that|neither|nor)\b",
    re.IGNORECASE,
)
_QUOTE_CHAR_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)

ENTAILMENT_SYSTEM_INSTRUCTION = """You are a strict factual entailment verifier. For each claim_id in <verification_batch>, evaluate whether its assigned <evidence_excerpts> logically entail the COMPLETE atomic claim.

Verdict rules:
1. SUPPORTED: The assigned evidence excerpts directly and logically entail the complete atomic claim (including every entity, standard, number, timeframe, and asserted relationship). You MUST provide an exact verbatim supporting_quote copied from the assigned evidence excerpts.
2. CONTRADICTED: The assigned evidence excerpts explicitly conflict with or disprove the claim (for example, when two standards are explicitly distinguished rather than equivalent).
3. INSUFFICIENT: The assigned evidence excerpts neither establish nor explicitly disprove the claim. Use INSUFFICIENT if:
   - Keywords appear in the excerpt, but the asserted relationship is not stated.
   - A number or percentage appears in the excerpt, but is attached to a different entity, metric, or condition.
   - The excerpt discusses the general topic without supporting the specific conclusion.
   - An external standard, mapping, or organization relationship (e.g., ISO/IEC equivalence) is not explicitly stated in the excerpts.

Strict rules:
- Base your verdict ONLY on each claim's own assigned <evidence_excerpts>. NEVER use outside knowledge.
- Return exactly one result per requested claim_id with no missing, duplicate, or unknown claim_ids."""


@dataclass(frozen=True)
class ClaimVerificationRequest:
    """An atomic claim paired strictly with its assigned evidence excerpts."""

    claim_id: str
    claim: str
    excerpts: list[str]


class ClaimVerificationItem(BaseModel):
    """Structured verifier verdict for a single atomic claim."""

    claim_id: str = Field(..., min_length=1)
    verdict: EntailmentVerdict
    supporting_quote: Optional[str] = None
    reason: str = Field(..., min_length=1)


class GroundingBatchPayload(BaseModel):
    """Structured JSON schema returned by the Gemini entailment verifier."""

    results: list[ClaimVerificationItem] = Field(default_factory=list)


@dataclass(frozen=True)
class VerifiedClaimResult:
    """Post-validated entailment result after Python quote & ID verification."""

    claim_id: str
    verdict: EntailmentVerdict
    supporting_quote: Optional[str]
    reason: str


def _split_compound_clauses(sentence: str) -> list[str]:
    """Conservatively split semicolon and independent compound clauses.

    Preserves conditionals, comparisons, causal links, and correlative/negation
    structures as a single unit when splitting could alter meaning.
    """
    if ";" in sentence:
        semi_parts = [p.strip() for p in sentence.split(";") if p.strip()]
        if len(semi_parts) > 1 and all(
            len(p.split()) >= 3 and not _DEPENDENT_CLAUSE_START_RE.match(p)
            for p in semi_parts
        ):
            results: list[str] = []
            for part in semi_parts:
                results.extend(_split_compound_clauses(part))
            return results

    if _UNSAFE_COMPOUND_SPLIT_RE.search(sentence):
        return [sentence]

    parts = [p.strip() for p in re.split(r",\s+(?:and|but)\s+", sentence) if p.strip()]
    if len(parts) > 1 and all(
        len(p.split()) >= 4 and not _DEPENDENT_CLAUSE_START_RE.match(p)
        for p in parts
    ):
        return parts
    return [sentence]


def split_into_atomic_sentences(text: str) -> list[str]:
    """Split narrative prose into non-empty atomic factual claims."""
    compact = " ".join(text.split())
    if not compact:
        return []

    protected_tokens: list[str] = []

    def _protect(match: re.Match[str]) -> str:
        idx = len(protected_tokens)
        protected_tokens.append(match.group(0))
        return f"__ABBR_{idx}__"

    safe_text = _ABBREV_RE.sub(_protect, compact)
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(safe_text) if s.strip()]

    claims: list[str] = []
    for sent in raw_sentences:
        for idx, token in enumerate(protected_tokens):
            sent = sent.replace(f"__ABBR_{idx}__", token)
        claims.extend(_split_compound_clauses(sent))
    return [c for c in claims if c]


def _normalize_ws(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHAR_TRANS)
    return " ".join(normalized.split()).lower()


def _quote_exists_in_excerpts(quote: Optional[str], excerpts: list[str]) -> bool:
    """Verify that supporting_quote is a real non-trivial substring of the assigned excerpts."""
    if not quote:
        return False
    norm_quote = _normalize_ws(quote)
    if len(norm_quote) < 6:
        return False
    return any(norm_quote in _normalize_ws(ex) for ex in excerpts)


def build_verification_prompt(requests: list[ClaimVerificationRequest]) -> str:
    """Format atomic claims and their isolated evidence excerpts for verification."""
    blocks: list[str] = []
    for req in requests:
        ex_lines = "\n".join(
            f'  [Excerpt {i}] """{ex}"""' for i, ex in enumerate(req.excerpts)
        )
        blocks.append(
            f"<claim_item id=\"{req.claim_id}\">\n"
            f"Claim: {req.claim}\n"
            f"<evidence_excerpts>\n{ex_lines}\n</evidence_excerpts>\n"
            f"</claim_item>"
        )
    return "<verification_batch>\n" + "\n\n".join(blocks) + "\n</verification_batch>"


class GroundingVerificationService:
    """Verifies atomic claims against their cited excerpts using constrained Gemini entailment."""

    def __init__(
        self,
        *,
        api_key: str = "",
        model_name: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
        max_retries: int = 1,
        retry_base_delay: float = 1.0,
        client: Optional[Any] = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model_name = model_name
        self._timeout_ms = max(1000, int(timeout_seconds * 1000))
        self._max_retries = max(0, max_retries)
        self._retry_base_delay = max(0.0, retry_base_delay)
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> "GroundingVerificationService":
        return cls(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.gemini_generation_timeout_seconds,
            max_retries=min(settings.gemini_generation_max_retries, 1),
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set it in backend/.env before verifying claims."
            )
        self._client = _get_gemini_client(self._api_key, self._timeout_ms)
        return self._client

    def _call_verifier(
        self, requests: list[ClaimVerificationRequest]
    ) -> GroundingBatchPayload:
        client = self._get_client()
        prompt = build_verification_prompt(requests)
        config = genai_types.GenerateContentConfig(
            system_instruction=ENTAILMENT_SYSTEM_INSTRUCTION,
            temperature=0.0,
            max_output_tokens=8192,
            response_mime_type="application/json",
            response_schema=GroundingBatchPayload,
        )

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise GenerationError("Grounding verifier returned an empty response.")

                try:
                    parsed = json.loads(raw_text)
                    return GroundingBatchPayload.model_validate(parsed)
                except Exception as parse_exc:
                    logger.warning("Malformed structured JSON from grounding verifier.")
                    raise GenerationError(
                        "Grounding verifier returned a malformed response."
                    ) from parse_exc

            except GenerationError:
                raise
            except genai_errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                    delay = self._retry_base_delay * (2**attempt)
                    logger.warning(
                        "Grounding verifier transient error (status=%s); retrying in %.1fs.",
                        code,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                logger.warning("Grounding verifier API error (status=%s).", code)
                raise GenerationError(
                    "Unable to verify claim grounding with the language model."
                ) from exc
            except Exception as exc:
                last_exc = exc
                logger.warning("Unexpected grounding verifier error: %s", type(exc).__name__)
                raise GenerationError(
                    "Unable to verify claim grounding with the language model."
                ) from exc

        raise GenerationError(
            "Grounding verification failed after retries."
        ) from last_exc

    def verify_claims(
        self, requests: list[ClaimVerificationRequest]
    ) -> dict[str, VerifiedClaimResult]:
        """Verify atomic claims in bounded batches and validate every ID and quote in Python."""
        if not requests:
            return {}

        req_by_id: dict[str, ClaimVerificationRequest] = {}
        for req in requests:
            if req.claim_id in req_by_id:
                raise ValueError(f"Duplicate claim_id in verification request: {req.claim_id}")
            req_by_id[req.claim_id] = req

        verified: dict[str, VerifiedClaimResult] = {}
        for start in range(0, len(requests), MAX_VERIFIER_CLAIMS_PER_BATCH):
            batch = requests[start : start + MAX_VERIFIER_CLAIMS_PER_BATCH]
            expected_ids = {r.claim_id for r in batch}
            payload = self._call_verifier(batch)

            seen_ids: set[str] = set()
            for item in payload.results:
                cid = item.claim_id.strip()
                if cid not in expected_ids:
                    raise GenerationError("Grounding verifier returned an unknown claim_id.")
                if cid in seen_ids:
                    raise GenerationError("Grounding verifier returned a duplicate claim_id.")
                seen_ids.add(cid)

                req = req_by_id[cid]
                if not req.excerpts:
                    verdict: EntailmentVerdict = "INSUFFICIENT"
                    quote: Optional[str] = None
                    reason = "No evidence excerpts were provided."
                elif item.verdict == "SUPPORTED":
                    if _quote_exists_in_excerpts(item.supporting_quote, req.excerpts):
                        verdict = "SUPPORTED"
                        quote = item.supporting_quote
                        reason = item.reason.strip()
                    else:
                        # Never trust model confidence without a verified verbatim quote
                        verdict = "INSUFFICIENT"
                        quote = None
                        reason = "Verifier claimed SUPPORTED without a valid verbatim quote from the cited excerpts."
                else:
                    verdict = item.verdict
                    quote = item.supporting_quote if _quote_exists_in_excerpts(item.supporting_quote, req.excerpts) else None
                    reason = item.reason.strip()

                verified[cid] = VerifiedClaimResult(
                    claim_id=cid,
                    verdict=verdict,
                    supporting_quote=quote,
                    reason=reason,
                )

            if seen_ids != expected_ids:
                raise GenerationError("Grounding verifier omitted one or more requested claim_ids.")

        return verified
