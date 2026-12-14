import unittest

from retrieval import PolicyIndex


class TestRetrieval(unittest.TestCase):
    def test_ranks_and_limits_candidates(self):
        policy = PolicyIndex([
            "Customers can change plans.",
            "Customers can cancel subscriptions.",
            "Shipping costs extra.",
        ])
        self.assertEqual(
            policy.retrieve("Can customers cancel?", top_k=1),
            ["Customers can cancel subscriptions."],
        )

    def test_no_overlap_returns_no_candidates(self):
        policy = PolicyIndex(["The trial lasts seven days."])
        self.assertEqual(policy.retrieve("The Eiffel Tower is in Paris."), [])

    def test_preserves_policy_order_and_excludes_unrelated_text(self):
        policy = PolicyIndex(["Returns require receipts.", "Delivery is free.", "Returns cost extra."])
        self.assertEqual(
            policy.retrieve("Returns cost money.", top_k=2),
            ["Returns require receipts.", "Returns cost extra."],
        )
