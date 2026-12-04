"""Small CPU tensors check the same math used by both model adapters."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class AlgorithmTests(unittest.TestCase):
    def test_candidate_order_and_pool_size(self):
        import torch
        from loopzip.aggregation import VisualContext, aggregate

        features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
        attention = torch.tensor([1.0, 0.0, 0.0, 0.0])
        context = VisualContext(
            features, features, 2, 2, features[:0], torch.nn.Identity(), attention
        )
        result = aggregate(context, 2, 0.5)
        self.assertEqual(result.vidx.tolist(), [0, 1])
        self.assertTrue(
            torch.allclose(result.emb, torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
        )

    def test_cross_call_selection(self):
        import torch
        from loopzip.algorithm import mean_attention_scores, select_tokens

        views = [
            {"attention": torch.tensor([[[0.2, 0.5, 0.3]]])},
            {"attention": torch.tensor([[[0.4, 0.1, 0.5]]])},
        ]
        scores = mean_attention_scores(views, torch.arange(3))
        self.assertTrue(torch.allclose(scores, torch.tensor([0.3, 0.3, 0.4])))
        self.assertEqual(select_tokens(torch.ones(3), 2).tolist(), [0, 1])
        self.assertEqual(select_tokens(scores, 1).tolist(), [2])

    def test_shared_ridge_fit(self):
        import torch
        from loopzip.algorithm import post_o_cg

        matrix = torch.ones((1, 2, 1))
        error = torch.full((1, 2, 1), 2.0)
        gate = torch.ones((2, 1, 1))
        answer, stats = post_o_cg(
            [matrix, matrix], [error, error], [gate, gate], torch.ones(1, 1), 0.25
        )
        self.assertTrue(torch.allclose(answer, torch.full_like(answer, 1.6)))
        self.assertTrue(stats["cg_converged"])

    @unittest.skipUnless(find_spec("transformers"), "requires Transformers")
    def test_sensenova_grouped_fit(self):
        import torch
        from loopzip.models.sensenova import fit_gqa

        logits = torch.zeros(2, 1, 2)
        values = torch.tensor([[[0.0], [2.0]], [[0.0], [2.0]]])
        view = {
            "logits": logits,
            "values": values,
            "output": logits.softmax(-1) @ values,
        }
        gate = torch.ones(1, 2, 1)
        fit, stats = fit_gqa(
            [view, view],
            torch.tensor([0]),
            torch.tensor([0]),
            [gate, gate],
            torch.eye(2),
            2,
            1e-4,
        )
        self.assertEqual(fit.shape, (1, 1, 1))
        self.assertTrue(torch.allclose(fit, torch.ones_like(fit), atol=1e-4))
        self.assertGreater(stats["gamma"], 0)


if __name__ == "__main__":
    unittest.main()
