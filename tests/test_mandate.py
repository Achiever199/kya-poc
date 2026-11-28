import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kya import mandate as M
from kya.generator import ISSUER, ISSUER_KEY, ISSUER_PUBKEYS

T0 = 1_700_000_000_000
PAYLOAD = {"principal": "u1", "agent_id": "agent-u1", "issuer": ISSUER, "expiry_ms": T0 + 1000,
           "amount_cap": 1000.0, "categories": ["groceries"]}
TXN = {"amount": 500.0, "category": "groceries"}


def check(mandate=None, txn=TXN, now=T0, agent="agent-u1"):
    m = M.sign_mandate(ISSUER_KEY, PAYLOAD) if mandate is None else mandate
    return M.verify_mandate(m, txn, now, ISSUER_PUBKEYS, agent)


class MandateTests(unittest.TestCase):
    def test_valid(self):
        r = check(); self.assertTrue(r.valid); self.assertEqual(r.violations, [])

    def test_missing(self):
        r = M.verify_mandate(None, TXN, T0, ISSUER_PUBKEYS, None)
        self.assertFalse(r.valid); self.assertIn(M.MANDATE_MISSING, r.violations)

    def test_tampered_cap_breaks_signature(self):
        m = M.sign_mandate(ISSUER_KEY, PAYLOAD); m["payload"] = {**PAYLOAD, "amount_cap": 99999.0}
        self.assertEqual(check(m).violations, [M.MANDATE_BAD_SIGNATURE])

    def test_expired(self):
        self.assertIn(M.MANDATE_EXPIRED, check(now=T0 + 5000).violations)

    def test_amount_exceeded(self):
        self.assertIn(M.MANDATE_AMOUNT_EXCEEDED, check(txn={"amount": 1500.0, "category": "groceries"}).violations)

    def test_category_not_allowed(self):
        self.assertIn(M.MANDATE_CATEGORY_NOT_ALLOWED, check(txn={"amount": 10.0, "category": "travel"}).violations)

    def test_agent_mismatch(self):
        self.assertIn(M.MANDATE_AGENT_MISMATCH, check(agent="someone-else").violations)

    def test_garbage_never_raises_and_is_invalid(self):
        for bad in ({}, {"payload": 1}, {"payload": {}, "signature": "!!"}, "str", 5):
            r = M.verify_mandate(bad, TXN, T0, ISSUER_PUBKEYS, "a")
            self.assertFalse(r.valid)

    def test_scope_is_category_not_payee(self):
        # Payee is not part of the mandate, so a redirect inside the category passes the verifier.
        self.assertTrue(check(txn={"amount": 900.0, "category": "groceries", "payee": "fraud_1"}).valid)


if __name__ == "__main__":
    unittest.main()
