import unittest

from guardrails import (
    EMAIL_RE,
    PHONE_RE,
    Allowlist,
    Blocklist,
    Guardrails,
    MaxLength,
    RegexFilter,
)


class GuardrailsTests(unittest.TestCase):
    def test_email_redaction(self):
        guard = Guardrails([RegexFilter(EMAIL_RE, name="email")])
        outcome = guard.check("contact me at alice@example.com please")
        self.assertTrue(outcome.allowed)
        self.assertEqual(outcome.text, "contact me at [REDACTED] please")
        self.assertEqual(len(outcome.violations), 1)
        self.assertEqual(outcome.violations[0].action, "redact")

    def test_phone_redaction(self):
        guard = Guardrails([RegexFilter(PHONE_RE, name="phone")])
        outcome = guard.check("call 555-123-4567 or (212) 555-0100")
        self.assertNotIn("555-123-4567", outcome.text)
        self.assertNotIn("(212) 555-0100", outcome.text)
        self.assertEqual(len(outcome.violations), 2)

    def test_blocklist_and_allowlist(self):
        blocked = Guardrails([Blocklist(["secret", "password"])]).check("my Password is hunter2")
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.violations[0].action, "block")

        allow = Guardrails([Allowlist(["weather", "forecast"])])
        self.assertTrue(allow.check("Weather tomorrow?").allowed)
        self.assertFalse(allow.check("tell me a joke").allowed)

    def test_max_length_blocks_long_input(self):
        guard = Guardrails([MaxLength(10)])
        self.assertTrue(guard.check("short").allowed)
        long_outcome = guard.check("x" * 11)
        self.assertFalse(long_outcome.allowed)
        self.assertEqual(len(long_outcome.violations), 1)

    def test_flag_action_allows_text(self):
        guard = Guardrails([Blocklist(["mild"], action="flag")])
        outcome = guard.check("just a mild issue")
        self.assertTrue(outcome.allowed)
        self.assertEqual(outcome.violations[0].action, "flag")
        self.assertEqual(outcome.text, "just a mild issue")

    def test_clean_text_passes(self):
        guard = Guardrails([
            RegexFilter(EMAIL_RE, name="email"),
            RegexFilter(PHONE_RE, name="phone"),
            MaxLength(200),
            Blocklist(["forbidden"]),
        ])
        outcome = guard.check("hello world, nothing to see here")
        self.assertTrue(outcome.allowed)
        self.assertEqual(outcome.text, "hello world, nothing to see here")
        self.assertEqual(outcome.violations, ())

    def test_multiple_violations_collected_and_composed(self):
        guard = Guardrails([RegexFilter(EMAIL_RE, name="email"), MaxLength(100)])
        guard.add(RegexFilter(PHONE_RE, name="phone")).add(Blocklist(["secret"]))
        text = "secret: a@b.com 555-123-4567"
        outcome = guard.check(text)
        self.assertFalse(outcome.allowed)
        self.assertEqual(len(outcome.violations), 3)
        self.assertNotIn("a@b.com", outcome.text)
        self.assertNotIn("555-123-4567", outcome.text)
        self.assertIn("[REDACTED]", outcome.text)


if __name__ == "__main__":
    unittest.main()
