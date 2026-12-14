import unittest

from checker import check_claims, extract_claims
from examples import REFERENCE, EXAMPLES


class TestClaimChecker(unittest.TestCase):

    def test_claim_extraction(self):
        answer = "Shipping is free. Returns are accepted."

        claims = extract_claims(answer)

        self.assertEqual(
            claims,
            ["Shipping is free.", "Returns are accepted."]
        )

    def test_example_cases(self):
        for example in EXAMPLES:
            with self.subTest(case=example["name"]):
                results = check_claims(
                    REFERENCE,
                    example["answer"]
                )

                actual = [
                    result["verdict"]
                    for result in results
                ]

                self.assertEqual(
                    actual,
                    example["expected"]
                )

    def test_empty_reference(self):
        with self.assertRaises(ValueError):
            check_claims("", "Shipping is free.")

    def test_empty_answer(self):
        with self.assertRaises(ValueError):
            check_claims(REFERENCE, "")


if __name__ == "__main__":
    unittest.main()