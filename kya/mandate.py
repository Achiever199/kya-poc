"""Signed mandate: creation (issuer side) and deterministic verification (bank side).

A mandate is {"payload": {...}, "signature": "<base64 Ed25519>"}.
Payload fields: principal, agent_id, issuer, expiry_ms, amount_cap, categories.
Scope is by merchant CATEGORY (not payee), so a redirect to an unintended payee
inside an allowed category stays within the mandate by construction.
"""
import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

MANDATE_MISSING = "MANDATE_MISSING"
MANDATE_BAD_SIGNATURE = "MANDATE_BAD_SIGNATURE"
MANDATE_UNKNOWN_ISSUER = "MANDATE_UNKNOWN_ISSUER"
MANDATE_EXPIRED = "MANDATE_EXPIRED"
MANDATE_AGENT_MISMATCH = "MANDATE_AGENT_MISMATCH"
MANDATE_AMOUNT_EXCEEDED = "MANDATE_AMOUNT_EXCEEDED"
MANDATE_CATEGORY_NOT_ALLOWED = "MANDATE_CATEGORY_NOT_ALLOWED"

TEXT = {
    MANDATE_MISSING: "No mandate was attached to this agent action.",
    MANDATE_BAD_SIGNATURE: "Mandate signature is invalid or the mandate was altered.",
    MANDATE_UNKNOWN_ISSUER: "Mandate was issued by an unknown issuer.",
    MANDATE_EXPIRED: "Mandate had expired at the time of the transaction.",
    MANDATE_AGENT_MISMATCH: "The acting agent is not the agent named in the mandate.",
    MANDATE_AMOUNT_EXCEEDED: "Transaction amount exceeds the mandate's amount cap.",
    MANDATE_CATEGORY_NOT_ALLOWED: "Merchant category is outside the mandate's allowed categories.",
}


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def issuer_key_from_seed(seed: bytes) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(seed).digest())


def sign_mandate(private_key: Ed25519PrivateKey, payload: dict) -> dict:
    sig = private_key.sign(_canonical(payload))
    return {"payload": payload, "signature": base64.b64encode(sig).decode()}


@dataclass
class VerifyResult:
    checked: bool
    valid: bool
    violations: List[str] = field(default_factory=list)


def verify_mandate(mandate: Optional[dict], txn: dict, now_ms: int,
                   issuer_keys: Dict[str, Ed25519PublicKey],
                   declared_agent_id: Optional[str]) -> VerifyResult:
    """Deterministic checks. Never raises on bad input: malformed means invalid."""
    if not mandate:
        return VerifyResult(True, False, [MANDATE_MISSING])
    violations: List[str] = []
    try:
        payload = mandate["payload"]
        sig = base64.b64decode(mandate["signature"])
        key = issuer_keys.get(payload.get("issuer"))
        if key is None:
            return VerifyResult(True, False, [MANDATE_UNKNOWN_ISSUER])
        try:
            key.verify(sig, _canonical(payload))
        except InvalidSignature:
            return VerifyResult(True, False, [MANDATE_BAD_SIGNATURE])
        if now_ms > int(payload["expiry_ms"]):
            violations.append(MANDATE_EXPIRED)
        if declared_agent_id is None or declared_agent_id != payload.get("agent_id"):
            violations.append(MANDATE_AGENT_MISMATCH)
        amount = float(txn.get("amount", 0.0))
        if amount > float(payload["amount_cap"]):
            violations.append(MANDATE_AMOUNT_EXCEEDED)
        if txn.get("category") not in payload["categories"]:
            violations.append(MANDATE_CATEGORY_NOT_ALLOWED)
    except Exception:
        return VerifyResult(True, False, [MANDATE_BAD_SIGNATURE])
    return VerifyResult(True, not violations, violations)
