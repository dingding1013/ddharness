import io
import unittest
from contextlib import redirect_stdout

from example import demo_attention, gradient_step, loss, predict, train


class ModelTests(unittest.TestCase):
    def test_initial_losses(self):
        self.assertEqual(loss(2, 6, 5), 16)
        self.assertAlmostEqual(loss(2, 6, 4.9), 14.44)
        self.assertAlmostEqual(loss(2, 6, 5.1), 17.64)

    def test_fit_then_predict(self):
        weight = train(2, 6, 5, 0.1)
        self.assertAlmostEqual(weight, 3)
        self.assertAlmostEqual(predict(7, weight), 21)

    def test_coarse_step(self):
        weight = train(2, 6, 5, 0.6)
        self.assertAlmostEqual(weight, 3, delta=1e-6)
        self.assertLess(loss(2, 6, weight), 4e-12)

    def test_search_from_below(self):
        weight = train(2, 6, 1, 0.6)
        self.assertAlmostEqual(weight, 3, delta=1e-6)

    def test_start_at_minimum(self):
        self.assertEqual(train(2, 6, 3, 0.6), 3)

    def test_rejected_steps_keep_current_weight(self):
        self.assertEqual(train(2, 6, 3.0000001, 0.000001), 3.0000001)

    def test_gradient_step(self):
        self.assertAlmostEqual(gradient_step(2, 6, 5, 0.1), 3.4)

    def test_attention_example(self):
        output = io.StringIO()
        with redirect_stdout(output):
            demo_attention()
        self.assertIn("[0.107, 0.787, 0.107]", output.getvalue())
        self.assertIn("8.296", output.getvalue())
