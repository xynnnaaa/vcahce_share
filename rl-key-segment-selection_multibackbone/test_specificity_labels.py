import random
import unittest
import numpy as np

from generate_specificity_labels import Search, pairs


class SpecificityTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(prompt=str(i), pair_index=str(i), ID_Set=i//5,
                          dataset_name='x', segments=[str(i), 'IP', 'Test', 'test'])
                     for i in range(15)]
        self.edges = pairs(self.rows, None, random.Random(42))

    def test_regularizer_and_no_repeats(self):
        for eta, expected in [(0, 1), (.01, 3)]:
            def encode(texts):
                return np.ones((len(texts),1))
            s = Search(self.rows, self.edges, encode, eta, 42, 1, 4)
            s.initialize()
            self.assertTrue(all(c == (0,) for c in s.selected))
            s.optimize(False, lambda x: None)
            s.optimize(True, lambda x: None)
            self.assertTrue(all(len(c) == expected for c in s.selected))

    def test_required_question_candidate(self):
        for row in self.rows:
            row["question"] = [2]
        s = Search(self.rows, self.edges, lambda ts: np.ones((len(ts), 1)),
                   .01, 42, 1, 4, "question")
        s.initialize()
        self.assertTrue(all(x == (2,) for x in s.selected))
        s.selected[0] = (0, 2)
        self.assertTrue(all(2 in choice for _, choice in s.options(0, True)))

    def test_gain_and_local_optimum(self):
        rng = np.random.default_rng(42)
        cache = {}
        def encode(texts):
            for t in texts:
                if t not in cache:
                    a = rng.normal(size=8)
                    cache[t] = a/np.linalg.norm(a)
            return np.stack([cache[t] for t in texts])
        s = Search(self.rows,self.edges,encode,.01,42,2,4)
        s.initialize()
        prev = s.stats()['regularized']
        def log(event):
            nonlocal prev
            now = s.stats()['regularized']
            self.assertAlmostEqual(prev-now,event['gain'])
            self.assertLess(now,prev)
            prev = now
        s.optimize(False,log)
        s.optimize(True,log)
        for i, c in enumerate(s.selected):
            self.assertGreaterEqual(len(c),2)
            self.assertIsNone(s.pick(i,local=True))
            self.assertEqual(len(c),len({s.keys[i][k] for k in c}))


if __name__ == '__main__':
    unittest.main()
