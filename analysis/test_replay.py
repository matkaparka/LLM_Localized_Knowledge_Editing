"""Small offline checks for comparison boundaries and aggregation."""
import unittest
from fractions import Fraction

import calibration
import fresh
import generator
import history
import routing


class TestReplay(unittest.TestCase):
    def test_fp32(self):
        cut = fresh.f32(.790)
        self.assertEqual(fresh.score(dict(base=0,bge=1,bge_sim=cut),"bge",cut),1)
        self.assertEqual(fresh.score(dict(base=1,bge=0,bge_sim=cut-.00001),"bge",cut),1)

    def test_complete_sign_distribution(self):
        self.assertEqual(fresh.exact_sign_flip([0]*6)["p_two_sided"],1)
        self.assertEqual(fresh.exact_sign_flip([1]*6)["p_two_sided"],Fraction(2,64))
        self.assertEqual(fresh.exact_sign_flip([14,14,10,7,-6,14])["p_two_sided"],Fraction(4,64))

    def test_historical_gate(self):
        top = [[.9,.7,.5], [.85,.83,.5], [.5,.4,.1]]
        bits = {"none":"001","rag:1:0.7":"101","rag:2:0.7":"010"}
        self.assertEqual(history.reconstruct(bits,history.gate_counts(top,2,800)),"111")

    def test_retrieval_identity(self):
        z = dict(idx=2,base=0,mp_full=(2,.7,1),mp_body=(2,.9,1))
        counts = routing.paired([z],"edit","mp",800)["counts"]
        self.assertEqual((counts["identity_changed"],counts["reopened"],counts["repaired"]),(0,1,1))

    def test_new_and_old_tiebreakers(self):
        candidates = [dict(engine="mp", k=1, milli=m, within_budget=True,
                           selection_ordinary=90, reph=90, damage=1) for m in (780,790)]
        self.assertEqual(fresh.choose(candidates,("mp",))["milli"],790)
        self.assertEqual(history.choose(candidates)["milli"],780)

    def test_generator_gate_and_reuse(self):
        right, wrong = "a"*64, "b"*64
        row = dict(base_hash=wrong, answers={"7":right,"8":wrong})
        for enc, mode, idx, sim in [
                ("mp","full",7,.754), ("mp","body",7,.800),
                ("bge","full",8,.790), ("bge","body",9,.789)]:
            row[enc+"_"+mode+"_idx"] = idx
            row[enc+"_"+mode+"_sim"] = fresh.f32(sim)
        decision = generator.decide(row,right,7,False)
        self.assertEqual(generator.required(row), {"7","8"})
        high = generator.compare([decision],"mp",800,"edit")["counts"]
        low = generator.compare([decision],"mp",754,"edit")["counts"]
        bge = generator.compare([decision],"bge",790,"edit")["counts"]
        self.assertEqual((high["repaired"],high["full_wrong_blocked"]),(1,1))
        self.assertEqual((low["repaired"],low["full_correct"]),(0,1))
        self.assertEqual(bge["full_wrong_other_top1"],1)
        del row["answers"]["7"]
        with self.assertRaisesRegex(ValueError,"Missing or unused"):
            generator.decide(row,right,7,False)

    def test_generator_paired_costs(self):
        ref, body = ("mp",800,"full"),("mp",800,"body")
        states = {ref:(0,False,True),body:(1,True,False)}
        reverse = {ref:(0,False,False),body:(0,True,True)}
        sample = dict(edit=[(0,False,reverse)],loc=[(-1,True,states),(-1,True,states)])
        values = generator.point(sample,ref,body)
        self.assertEqual((values["delta_correct"],values["delta_damaged"]),(1,2))
        self.assertEqual(values["over2_streams"],1)
        self.assertEqual(values["damage_pct"],100)

    def test_length_counter(self):
        c = generator.Counter()
        for n,matched in [(2,True),(24,False),(24,True),(8,False)]:
            generator.tally(c,n,matched)
        self.assertEqual((c["n"],c["count_at_24"],c["count_exact"],c["count_exact_at_24"]),
                         (4,2,2,1))
        with self.assertRaises(ValueError):
            generator.tally(c,25,True)

    def test_local_folds(self):
        known = {i:(.76,0,1) for i in range(25)}
        cases = [[(.81,1,0)]*3]
        local = calibration.per("example",known,cases)["local2"]
        self.assertEqual(local["wrong"],0)
        self.assertEqual(sum(f["held"] for f in local["folds"]),25)
        self.assertTrue(all(f["threshold"] > .76 for f in local["folds"]))


if __name__ == "__main__":
    unittest.main()
