# Day 02 · 四个动手实验

[讲义](README.md) · [实验记录页](../../interview/day02.md)

先预测，再运行，最后解释差异。所有命令从以下目录执行。

```bash
cd /Volumes/T7/llm-harness
```

## A　换训练目标

目标从 6 改成 8，输入仍是 2。预先写下最佳权重、初始损失、训练后 x=7 的预测值。

```bash
mini-harness/.venv/bin/python lessons/day02/example.py --target 8
```

<details><summary>核对结果</summary>

最佳权重是 4，初始损失是 (10−8)² = 4，固定 w=4 时预测 28。检查输出里“搜索结束”和“一次梯度更新”两行，前者是多步结果，后者只走一步。

</details>

## B　把步长放大

```bash
mini-harness/.venv/bin/python lessons/day02/example.py --step 0.6
```

从 3.2 向左右各试 0.6，手算两个损失。再选一个能让程序更接近 3 的步长，说明理由。加练时自己写一条 unittest，用 assertAlmostEqual 验证练习 A 的权重。

<details><summary>核对思路</summary>

损失分别为 0.64 和 2.56，都比当前位置的 0.16 高。可以试 0.5，从 5 连续减四次就到 3。

</details>

## C　验证字符数与 token 数的关系

```bash
smollm2-lora/.venv/bin/python lessons/day02/local_tokens.py "Hello World" "Hello world" "你好" "中国" "世界"
```

记录每一行的长度、ID 和解码。比较大小写改变时 ID 是否变化，再比较三个中文词。找一句你熟悉的短语自己试一次。统计结果只适用于当前分词器和纯文本输入。

## D　只改一个词，观察概率变化

```bash
smollm2-lora/.venv/bin/python lessons/day02/local_tokens.py --predict "The capital of France is" "The capital of Japan is"
```

1. 找出两组 ID 中发生变化的位置。最后一个 token 是否相同？
2. 比较第一候选。为什么输入不同可以得到不同结果，即便模型权重保持不变？
3. 自己换一个国家再试。模型把正确城市排在第一位了吗？保留一次与你预期不同的结果。

<details><summary>核对思路</summary>

前两句第四个 ID 不同，最后一个相同。Transformer 会利用前文信息，因此最后一个位置的内部表示和候选分布都可能变化。脚本运行的是原始文本续写，第一候选也可能只是冠词、空格或一个词的片段。单步排名不能用于判定完整答案的质量。

</details>
