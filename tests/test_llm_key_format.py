import unittest

from paper_search.llm import GeminiClient, LlmError, check_key

OLD_STYLE = "AIzaFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"
DOTTED = "AQ.FAKEfakeFAKEfakeFAKEfakeFAKEfake-_12345"     # newer keys contain a dot


class KeyFormatTests(unittest.TestCase):
    def test_both_key_styles_are_accepted(self):
        self.assertEqual(check_key(OLD_STYLE), OLD_STYLE)
        self.assertEqual(check_key(DOTTED), DOTTED)
        GeminiClient(DOTTED)

    def test_other_characters_are_still_refused(self):
        for bad in (DOTTED + " ", DOTTED + "\n", '"' + DOTTED + '"', DOTTED + "/", DOTTED + "=", DOTTED + "?x=1",
                    DOTTED + "&a", DOTTED + "%20"):
            with self.assertRaises(LlmError, msg=repr(bad)):
                check_key(bad)

    def test_the_error_names_the_dot_and_hides_the_key(self):
        with self.assertRaises(LlmError) as caught:
            check_key(DOTTED + " extra")
        self.assertIn("digits, . - or _", str(caught.exception))
        self.assertNotIn(DOTTED, str(caught.exception))


if __name__ == "__main__":
    unittest.main()