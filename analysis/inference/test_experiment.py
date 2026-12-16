"""Offline contract tests. Only the standard library is imported."""
import json
import unittest

import experiment as e


class Contracts(unittest.TestCase):
    def test_prompt(self):
        p = e.prompt([(" q1 ", "a1"), ("q2", " a2 ")], "Please answer. Which city?", ("q3", "a3"))
        self.assertEqual(p, "Q: q1\nA: a1\nQ: q2\nA: a2\nQ: q3\nA: a3\nQ: Please answer. Which city?\nA:")
        self.assertEqual(e.match_key(" ‘ＧoLd.’ "), "gold")
        self.assertNotEqual(e.match_key("The answer is gold."), "gold")

    def test_paired_routing(self):
        requests = [dict(kind=kind, prefix=p, i=i, gold="Gold", body="City?", question=p + " City?")
                    for p in e.PREFIXES for kind, i in [("edit", 0), ("loc", 0), ("loc", 1)]]
        hits = {name: [(0, value)] * len(requests) for name, value in
                (("mp_full", .754), ("mp_body", .800), ("bge_full", .1), ("bge_body", .1))}
        calls = []
        def fake(prompts, system):
            calls.append((prompts, system))
            if len(calls) == 1:
                return [("?", 1), ("GOLD.", 2), ("?", 24)]
            return [("Gold", 2), ("Paris", 1)]
        result = e.evaluate([("A", "B"), ("C", "D")], [("Question", "Record")],
                            requests, hits, fake, chat=True)
        self.assertEqual([len(x[0]) for x in calls], [3, 2])
        self.assertTrue(all(x[1] == e.INSTRUCTION for x in calls))
        self.assertTrue(all(p.endswith("Q: contextual City?\nA:") for call in calls for p in call[0]))
        self.assertNotIn("Record", calls[0][0][0])
        self.assertIn("Record", calls[1][0][0])
        self.assertEqual(result[-1]["answers"], {})
        self.assertNotIn("Paris", json.dumps(result))
        summary = {(r["kind"], r["policy"]): r for r in e.summarize(result)}
        self.assertEqual(summary["edit", "mp_800_full"]["correct"], 0)
        self.assertEqual(summary["edit", "mp_754_full"]["correct"], 1)
        self.assertEqual(summary["edit", "mp_800_body"]["correct"], 1)
        self.assertEqual(summary["loc", "mp_800_body"]["n"], 1)
        self.assertEqual(summary["loc", "mp_800_body"]["damage"], 1)
        self.assertEqual(summary["loc", "mp_800_full"]["damage"], 0)

    def test_unconditional_response_for_small_model(self):
        hits = {enc + "_" + side: [(0, 0.1)] for enc, _ in e.POLICIES for side in ("full", "body")}
        rows = [dict(kind="edit", prefix="neutral", i=0, gold="yes", body="X", question="Y X")]
        result = e.evaluate([], [("X", "yes")], rows, hits,
                            lambda qs, _: [("yes", 1)] * len(qs), ungated=True)
        self.assertEqual(result[0]["answers"], {"0": [True, 1]})
        self.assertTrue(all(r["admitted"] == 0 for r in e.summarize(result)))


if __name__ == "__main__":
    unittest.main()
