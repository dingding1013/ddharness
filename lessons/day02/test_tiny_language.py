import math
import unittest

from tiny_language import PROMPT, TEXTS, cross_entropy, examples, predict, softmax, train


class LanguageTests(unittest.TestCase):
    def test_target_is_next_token_in_same_sentence(self):
        pairs = list(examples(["甲 乙 丙 丁", "甲 戊"], window=2))
        self.assertEqual(pairs, [(("甲",), "乙"), (("甲", "乙"), "丙"),
                                 (("乙", "丙"), "丁"), (("甲",), "戊")])
        self.assertEqual(len(list(examples(TEXTS, 4))), 24)

    def test_loss_of_observed_distribution(self):
        target = {"水": 0.75, "茶": 0.25}
        self.assertAlmostEqual(cross_entropy(target, target), 0.562335, places=6)
        self.assertAlmostEqual(cross_entropy(target, {"水": 0.5, "茶": 0.5}), math.log(2))

    def test_gradient_matches_numerical_slope(self):
        scores = {"水": 0.2, "茶": -0.3}
        target = {"水": 0.75, "茶": 0.25}
        delta = 1e-5

        def loss(change):
            return cross_entropy(target, softmax({"水": scores["水"] + change, "茶": scores["茶"]}))

        slope = (loss(delta) - loss(-delta)) / (2 * delta)
        self.assertAlmostEqual(slope, softmax(scores)["水"] - target["水"])

    def test_training_improves_predictions(self):
        model, history = train(TEXTS, 1)
        row = history[("喝",)]
        self.assertLess(row[-1][1], row[0][1])
        probs = predict(model, PROMPT, 1)
        self.assertAlmostEqual(sum(probs.values()), 1.0)
        self.assertAlmostEqual(probs["水"], 0.75, delta=0.01)
        self.assertAlmostEqual(probs["茶"], 0.25, delta=0.01)

    def test_context_and_unseen_input(self):
        self.assertFalse(any(PROMPT in line for line in TEXTS))
        short, _ = train(TEXTS, 1)
        long, _ = train(TEXTS, 2)
        for model, prompt, size, word in [(short, PROMPT, 1, "水"), (long, PROMPT, 2, "茶"),
                                          (long, "小雨 早上 喝", 2, "水")]:
            probs = predict(model, prompt, size)
            self.assertEqual(max(probs, key=probs.get), word)
        self.assertEqual(predict(long, "小雨 晚上 喝", 2), {})

    def test_time_swap_changes_the_prediction(self):
        # 只互换小林两句话的时间，保持词表以及水、茶出现的次数不变。
        revised = list(TEXTS)
        revised[0] = "小林 下午 喝 水 。"
        revised[3] = "小林 早上 喝 茶 。"
        original, _ = train(TEXTS, 2)
        model, _ = train(revised, 2)
        before = predict(original, PROMPT, 2)
        probs = predict(model, PROMPT, 2)
        self.assertEqual(before.keys(), probs.keys())
        self.assertGreater(before["茶"], before["水"])
        self.assertGreater(probs["水"], probs["茶"])


if __name__ == "__main__":
    unittest.main()
