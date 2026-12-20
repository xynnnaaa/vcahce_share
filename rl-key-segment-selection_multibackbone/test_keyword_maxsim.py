import random
import unittest
from collections import OrderedDict
from types import SimpleNamespace as NS

import numpy as np
import torch

from generate_specificity_labels import Search, pairs
from generate_heuristic_sft_labels import Sample, Move, MaxSimState
from keyword_maxsim import KeywordTable, torch_maxsim


class MaxSimTests(unittest.TestCase):
    def setUp(self):
        self.data = {"a": [1., 0.], "b": [0., 1.], "c": [-1., 0.], "": [0., -1.]}
        self.encode = lambda words: np.array([self.data[w] for w in words], dtype=np.float32)
        self.table = KeywordTable([list("abc")], self.encode, 4, [""])

    def test_padding_and_negative_scores(self):
        x = self.table.pack(0, [(0, 1), (0,)])
        y = self.table.pack(0, [(0,), (2,)])
        expected = [[.75, -.25], [1., -1.]]
        np.testing.assert_allclose(self.table.cross(x, y), expected)
        np.testing.assert_allclose(self.table.paired(x, y), [.75, -1.])
        a, b = [torch.tensor(self.table.vectors[t]) for t in (x, y)]
        result = torch_maxsim(a, b, torch.tensor(x >= 0), torch.tensor(y >= 0))
        torch.testing.assert_close(result, torch.tensor([.75, -1.]))

    def test_bce_gains_and_audit(self):
        rows = [dict(prompt=w, pair_index=i, ID_Set=i//2, segments=list('abc'))
                for i, w in enumerate(['a','b','c','a'])]
        search = Search(rows, pairs(rows, None, random.Random(42)), self.encode,
                        .03, 42, 2, 3, similarity_mode='maxsim')
        search.initialize()
        prev = search.stats()['regularized']
        def check(move):
            nonlocal prev
            now = search.stats()['regularized']
            self.assertAlmostEqual(prev-now, move['gain'], places=5)
            prev = now
        for local in [False, True]:
            search.optimize(local, check)
        for i in range(len(rows)):
            self.assertIsNone(search.pick(i, local=True))
        self.assertTrue(all(2 <= len(s) <= 3 for s in search.selected))

    def test_mr_gains(self):
        samples = [Sample(i, str(i//2), tuple('abc'), 3) for i in range(3)]
        table = KeywordTable([s.segments for s in samples], self.encode, 3, [""])
        state = MaxSimState(samples, [(0,1),(0,),(2,)], table, .2, .01)
        self.assertAlmostEqual(state.objective().attraction, .75)
        self.assertAlmostEqual(state.objective().repulsion, -1.25)
        for move in [Move(1, (0,1), 'add', ''), Move(0, (2,), 'swap', '')]:
            before = state.objective().contrastive_sparse
            gain = state.gain(move)
            state.apply(move)
            self.assertAlmostEqual(state.objective().contrastive_sparse - before, gain)

    def test_legacy_rl_and_joint_reward(self):
        from KeySegmentEnv import KeySegmentEnv
        from train_generation_augmented_selector_rl import JointReward
        from train_key_segment_selector import selection_similarity
        def selection(ids, words):
            t = torch.tensor([ids])
            return NS(indices=t.clamp_min(0), selected_mask=t>=0,
                      selected=torch.tensor(self.encode(words))[None])
        a, b = selection([0,1], 'ab'), selection([0,-1], 'ac')
        score, _, _ = selection_similarity([list('ab')], [list('ac')], a, b, None,
                                            'cpu', similarity_mode='maxsim')
        self.assertEqual(score.item(), .75)
        env = NS(action_steps=2, append_api_question_keywords=False, compute_device='cpu',
                 similarity_mode='maxsim',
                 encoder=NS(encode_flat=lambda words, device: torch.tensor(self.encode(words))),
                 _batch_rows=lambda td: [NS(metadata=dict(prompt_a='left', prompt_b='right'))],
                 selected_text=lambda row, action, side: 'a b' if side == 'a' else 'a')
        env._maxsim_reward = lambda *args: KeySegmentEnv._maxsim_reward(env, *args)
        generator = NS(rollout=lambda *args, **kwargs: (['', 'b'], None, None))
        joint = JointReward(env, generator, False)
        td = dict(segment_embeddings_a=a.selected, segment_embeddings_b=b.selected)
        self.assertEqual(joint.get_reward(td, torch.tensor([[0,1,0,-1]])).item(), 1.)

    def test_sft_rl_and_benchmark(self):
        from KeySegmentEnv import KeySegmentEnv
        from train_key_segment_selector_teacher_forcing import evaluate_pair_reward
        from benchmarks.benchmark_ucloud import KeySegmentSelectorEmbeddingEngine as Engine
        from benchmarks.benchmark_generation_augmented_selector import GenerationAugmentedEmbeddingEngine

        a = torch.tensor(self.encode(['a', 'b']))
        b = torch.tensor(self.encode(['a', 'c']))
        actions = torch.tensor([[0, 1, 0, -1]])
        td = {'segment_embeddings_a': a[None], 'segment_embeddings_b': b[None]}
        env = NS(action_steps=2, append_api_question_keywords=False, compute_device='cpu',
                 encoder=NS(encode_flat=lambda words, device: torch.tensor(self.encode(words))))
        self.assertEqual(KeySegmentEnv._maxsim_reward(env, td, actions).item(), .75)
        self.assertEqual(KeySegmentEnv._maxsim_reward(env, td, actions, ['','b']).item(), 1.)

        selection = NS(indices=actions.reshape(2,2).clamp_min(0), selected_mask=actions.reshape(2,2)>=0)
        policy = NS(eval=lambda: None, select=lambda *a, **kw: selection)
        batch = dict(examples=[NS(segments=('a','b')), NS(segments=('a','c'))],
                     embeddings=torch.stack([a,b]), valid_mask=torch.ones(2,2,dtype=torch.bool))
        args = NS(similarity_mode='maxsim', reward_min_k=1, reward_concat='space', embedding_batch_size=2)
        pair = NS(segments_a=['a','b'], segments_b=['a','c'], correct=1)
        reward = evaluate_pair_reward(policy, None, [batch], [pair], torch.device('cpu'), args, 2)
        self.assertAlmostEqual(reward, -np.logaddexp(0., -2.5), places=6)

        for cls, score in [(Engine, .75), (GenerationAugmentedEmbeddingEngine, 1.)]:
            engine = object.__new__(cls)
            engine._similarity_mode = 'maxsim'
            engine._cache = OrderedDict()
            engine._selected_keywords = {}
            engine._segment_prompt = lambda key, **kw: list(key)
            engine._policy = NS(select=lambda *a, **kw: NS(
                indices=torch.tensor([[0,1]]), selected_mask=torch.tensor([[True,len(a[0][0])>1]])))
            engine._selector_input = lambda key: (key, [], 'full_prompt')
            engine._word_tokenizer = 'spacy'
            engine._remove_stopwords = engine._distinct_words = engine._require_question_keyword = False
            engine._filter_profile = 'standard'
            engine._segmenter_source = 'test'
            engine._selector_mode = 'keywords'
            engine._selected_text_separator = ' '
            engine._max_k, engine._min_k = 2, 1
            engine._device, engine._torch = 'cpu', torch
            engine._max_segment_length = 128
            engine._encode = lambda words, **kwargs: torch.tensor(self.encode(words))
            engine._summary_policy = lambda keys, sample: (['b' if keys[0]=='a' else ''], None)
            engine._combine_key = lambda x,y: (x+' '+y).strip()
            self.assertEqual(engine.selector_similarity('ab', 'a'), score)
            self.assertEqual(engine.selector_similarity('a', 'ab'), score)


if __name__ == '__main__':
    unittest.main()
