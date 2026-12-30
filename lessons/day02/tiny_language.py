"""Day 02 · 用六句话训练一个 n-gram 语言模型。只依赖 Python 标准库。"""

import argparse
from collections import Counter, defaultdict
import math
import random

# 为了手算，空格标记 Token 边界。每行是一句话，句号也是 Token。
TEXTS = (
    "小林 早上 喝 水 。",
    "小雨 早上 喝 水 。",
    "小安 早上 喝 水 。",
    "小林 下午 喝 茶 。",
    "小雨 下午 吃 苹果 。",
    "小安 下午 吃 面包 。",
)
PROMPT = "小雨 下午 喝"


def examples(texts, window):
    """自动把每句话的下一项当作目标，不跨越句子边界。"""
    for line in texts:
        tokens = line.split()
        for i in range(1, len(tokens)):
            context = tuple(tokens[max(0, i - window):i])
            yield context, tokens[i]


def softmax(scores):
    # 所有分数减去同一个数，概率不变，也能避免指数过大。
    largest = max(scores.values())
    values = {word: math.exp(score - largest) for word, score in scores.items()}
    total = sum(values.values())
    return {word: value / total for word, value in values.items()}


def cross_entropy(target, probabilities):
    return -sum(p * math.log(probabilities[word]) for word, p in target.items() if p)


def train(texts, window, steps=200, rate=1.0):
    """每段上下文对应一行可训练的分数。记录各行的学习过程。"""
    counts = defaultdict(Counter)
    for context, next_word in examples(texts, window):
        counts[context][next_word] += 1

    vocab = sorted({word for text in texts for word in text.split()})
    rng = random.Random(42)
    model = {}
    history = {}
    for context, row in counts.items():
        total = sum(row.values())
        target = {word: row[word] / total for word in vocab}
        scores = {word: rng.uniform(-0.05, 0.05) for word in vocab}
        history[context] = []
        for step in range(steps + 1):
            probs = softmax(scores)
            if step in (0, 1, 10, steps):
                loss = cross_entropy(target, probs)
                history[context].append((step, loss, probs))
            if step == steps:
                break
            # 对这一行的平均交叉熵求导。这里直接把分数当作权重。
            for word in vocab:
                gradient = probs[word] - target[word]
                scores[word] -= rate * gradient
        model[context] = scores
    return model, history


def predict(model, prompt, window):
    """只使用已经训练好的分数。没见过的上下文返回空结果。"""
    context = tuple(prompt.split()[-window:])
    if context not in model:
        return {}
    return softmax(model[context])


def main():
    parser = argparse.ArgumentParser(description="从短文学习预测下一个 Token")
    parser.add_argument("lesson", nargs="?", default="pairs",
                        choices=["pairs", "train", "compare"])
    parser.add_argument("--prompt", default=PROMPT, help="比较时用空格隔开 Token")
    args = parser.parse_args()

    if args.lesson == "pairs":
        print("原文", TEXTS[0])
        for context, target in examples(TEXTS[:1], window=4):
            print(" ".join(context), "→", target)
        print("六句话共生成", len(list(examples(TEXTS, window=4))), "个训练样本")
    elif args.lesson == "train":
        targets = [word for ctx, word in examples(TEXTS, 1) if ctx == ("喝",)]
        print("原文中紧跟在「喝」后面的 Token", targets)
        _, history = train(TEXTS, window=1)
        print("更新次数    水        茶        其他      平均损失")
        for step, loss, probs in history[("喝",)]:
            water, tea = probs["水"], probs["茶"]
            print(f"{step:6d}  {water:8.2%}  {tea:8.2%}  {1-water-tea:8.2%}  {loss:8.4f}")
    else:
        print("输入", args.prompt)
        for window in (1, 2):
            model, _ = train(TEXTS, window)
            probs = predict(model, args.prompt, window)
            context = " ".join(args.prompt.split()[-window:])
            if not probs:
                print(f"只看「{context}」时没有训练样本，无法预测")
                continue
            best = max(probs, key=probs.get)
            print(f"只看「{context}」→ {best}（{probs[best]:.2%}）")


if __name__ == "__main__":
    main()
