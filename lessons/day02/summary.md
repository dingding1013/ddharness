# Day 02 · 从一个权重到一次预测

[示例代码](example.py) · [数学笔记](../../涉及数学相关知识/README.md) · [讲义](README.md) · [练习](exercise.md) · [学习计划](../../学习计划.md)

**今天学到哪里了？** 已经用两种方法训练了一个参数，也手算了注意力权重和加权平均。已完成分词实验。下次从 [local_tokens.py 的第 47 行](local_tokens.py#L47) 继续，看模型拿到 Token ID 后怎样预测下一个 Token。

## 1. 训练改变了什么？

输入 `x = 2`，目标 `target = 6`，初始权重 `start = 5`。先固定公式 `predict(x, weight) = x × weight`，再用数据找合适的乘数。

| 阶段 | 输入 x | 权重 w | 预测值 | 目标 | 平方损失 |
|---|---:|---:|---:|---:|---:|
| 训练开始 | 2 | 5 | 10 | 6 | 16 |
| 试着减小权重 | 2 | 4.9 | 9.8 | 6 | 14.44 |
| 理想结果 | 2 | 3 | 6 | 6 | 0 |
| 换个输入做推理 | 7 | 3 | 21 | 未提供 | 不计算 |

`predict()` 一直在做乘法。**训练时调整的是 w，推理时固定 w，换一个输入。** 对这个特定模型，可以直接算出 `6 ÷ 2 = 3`，用它核对训练结果。

## 2. 两种办法怎样找到 3？

### 试探法 · `train()`

先比较候选损失和当前损失，只接受更小的值。固定步长 0.6 时，走到 3.2 就会卡住。

| 试探位置 | 2.6 | 3.2（当前） | 3.8 |
|---|---:|---:|---:|
| 损失 | 0.64 | 0.16 | 2.56 |

后来给算法加了三个改进。

1. 用 `direction` 记住上次有效的方向，用 `and` 短路跳过不需要的试探。
2. 用 `:=` 保存候选损失。更新权重成功后才更新 `current_loss`，下一轮直接复用。
3. 走不动时把步长减半，重置方向，用 `continue` 保留当前结果。损失为 0、下一步长小于 0.000001 或达到 1000 轮时停止。

改进后可以跨过原来卡住的位置。

```text
5 → 4.4 → 3.8 → 3.2 → 2.9 → 3.05 → 2.975 → … → 约 3
                   步长 0.3   0.15   0.075
```

### 梯度下降 · `gradient_step()` 和 `train_gradient()`

`gradient_step()` 只更新一次，`train_gradient()` 会反复更新。把横轴想成权重 w，纵轴想成损失 L。**损失是当前高度，导数是当前位置的切线斜率。** 高度为 0 和斜率为 0 是两个概念。在本例的最低点，两者恰好都为 0。

```text
平方损失   L(w)  = (xw − target)² = (2w − 6)²
对 w 求导  L′(w) = 2(xw − target)x = 8(w − 3)
```

求导时 x 和 target 固定。只有一个参数时，梯度就是这个导数。看[切线图](tangent.html)时留意图中用的是另一条曲线 y = x²。

**先算走多远，再判断往哪边走。** 对于正的学习率 `rate`，可以把更新拆开写。

```python
step = rate * abs(gradient)

if gradient > 0:
    weight = weight - step  # 正斜率，向左下坡
elif gradient < 0:
    weight = weight + step  # 负斜率，向右下坡
```

合起来就是 `weight -= rate * gradient`。减去负数相当于做加法。梯度为零时权重不动。程序在 `abs(gradient) < 0.000001` 时提前结束，最多运行 1000 轮。

| 当前 w | 梯度 | 学习率 | 移动距离 | 下一步 w |
|---:|---:|---:|---:|---:|
| −5 | −64 | 0.1 | 6.4 | −5 + 6.4 = 1.4 |
| 2 | −8 | 0.1 | 0.8 | 2 + 0.8 = 2.8 |
| 3 | 0 | 0.1 | 0 | 3 |
| 5 | 16 | 0.1 | 1.6 | 5 − 1.6 = 3.4 |

今天最重要的发现是**从左边接近 3，越加越少。从右边接近 3，越减越少。** 在这个例子中，梯度绝对值恰好是到 3 的距离的 8 倍。学习率取 0.1，每次走完剩余距离的 80%，还剩 20%。这个比例只适用于当前函数和学习率。

```text
从左边出发  −5 → 1.4 → 2.68 → 2.936 → … → 3
从右边出发   5 → 3.4 → 3.08 → 3.016 → … → 3
```

### 今天遇到的报错 · 为什么 0.6 会溢出？

`train()` 的 `step` 是距离，`train_gradient()` 的 `rate` 是乘在梯度上的系数。当前 [example.py](example.py) 的 `main()` 注释掉了 `train()` 调用，把 `args.step` 传给了 `train_gradient()`。单独演示一步的 `gradient_step()` 仍固定用 0.1。

- 学习率 0.1 时，第一步走 0.1 × 16 = 1.6，权重从 5 变到 3.4，损失从 16 降到 0.64。
- 学习率 0.6 时，第一步走 0.6 × 16 = 9.6，权重从 5 跳到 −4.6，再跳到 31.88。损失越变越大，最终 `error ** 2` 触发 `OverflowError`。这叫发散。

**复现时注意**，讲义里 `--step 0.6` 对应旧的试探法实验。现在从 Day 02 目录分别运行下面两条命令，就能给两种算法传入各自的参数。

```bash
cd /Volumes/T7/llm-harness/lessons/day02
../../mini-harness/.venv/bin/python example.py --step 0.1
../../mini-harness/.venv/bin/python -c "from example import train; print(train(2, 6, 5, 0.6))"
```

## 3. 注意力的后半段 · `demo_attention()`

这次直接给定 `scores` 和 `values`。先看每个位置占多少，再看每个位置贡献多少。

| 位置 | 分数 | e 的分数次方 | 权重（约） | 携带的值 | 加权贡献（约） |
|---|---:|---:|---:|---:|---:|
| 第一个 | 0 | 1 | 10.65% | 1 | 0.1065 |
| 第二个 | 2 | 7.389 | 78.70% | 10 | 7.8699 |
| 第三个 | 0 | 1 | 10.65% | 3 | 0.3195 |

- **指数函数**。`math.exp(score)` 计算 e 的 score 次方。e 约为 2.71828。负指数表示取倒数，例如 e⁻² = 1 ÷ e²，结果仍是正数。
- **Softmax**。每个指数值除以指数值总和，得到总和为 1 的权重。
- **向量点积**。`sum(w * v for w, v in zip(weights, values))` 把同一位置的两个数相乘，再把乘积相加。这里权重非负且总和为 1，所以结果也是加权平均，约为 **8.296**。

普通平均值约为 4.667。第二个位置占了近八成，所以加权结果更靠近 10。注意区分训练时学习的参数 `weight` 和这里根据分数算出的注意力占比 `weights`。

## 4. 今天用到的 Python 写法

| 写法 | 用途 |
|---|---|
| `x, start = 2.0, 5.0` | 一次给两个变量赋值 |
| `for _ in range(1000)` | 最多循环 1000 轮，不用循环序号 |
| `break` 与 `continue` | 退出循环，或跳过本轮剩余代码 |
| `(update_loss := loss(...)) < current_loss` | 先保存计算结果，再比较 |
| `abs(-8)` | 取绝对值，结果为 8 |
| `[round(w, 3) for w in weights]` | 生成便于显示的新列表，原权重不变 |
| `:g` 与 `:.4f` | 默认 6 位有效数字与固定 4 位小数。显示为 0.0000 的值仍可能大于 0 |
| `1e-6` | 科学计数法，表示 0.000001。这里的 e 表示 10 的幂 |

## 5. 分词 · 一个「你」怎么变成两个 ID？

[local_tokens.py](local_tokens.py) 中的 `show_tokens()` 读取 SmolLM2 的 `tokenizer.json`。分词只用词表和规则，不需要把模型权重加载到内存里。

```python
ids = tokenizer.encode("你", add_special_tokens=False).ids
print(ids)                    # [18645, 250]
print(tokenizer.decode(ids))  # 你
```

| 步骤 | 「你」在这一步的表示 | 发生了什么 |
|---|---|---|
| Unicode | `U+4F60` | 字符的编号，写成十进制是 20320。Python 字符串已经是 Unicode，无需手动调用 `ord()` |
| UTF-8 | `E4 BD A0` | 编码成 3 个字节，写成十进制是 228、189、160 |
| 字节映射 | `ä`、`½`、`ł` | 每个字节有一个可见符号作别名。160 映射到 `ł`，所以直接调用 `chr(160)` 得不到它 |
| BPE 合并 | `ä½`、`ł` | 按 `merges` 的优先级合并相邻单元。前两个能合并，剩下的一对没有对应规则 |
| 查词表 | `[18645, 250]` | 用 `vocab` 找到两个 Token 各自的编号 |

**合并减少的是 Token 的个数。** 编号只用来标识词表里的条目。解码时先反查词表，拼回字节，再按 UTF-8 还原文字。这里两个 Token 共同表示一个汉字，分别解码会看到 `�`，整组解码才能看到「你」。

### 本地分词对比

同一个字的 Unicode 编号固定，分成几个 Token 取决于分词器。以下是直接输入纯文本、不加聊天模板的实测结果。

| 输入 | 字符数 | SmolLM2 135M | Qwen3 4B |
|---|---:|---|---|
| 你 | 1 | 2 个，`[18645, 250]` | 1 个，`[56568]` |
| 我喜欢编程 | 5 | 14 个 | 2 个，`我喜欢` 和 `编程`，ID 为 `[109366, 110569]` |

[练习 C](exercise.md) 中，「你好」「中国」「世界」都是两个汉字，SmolLM2 分别得到 4、3、5 个 Token。`Hello World` 和 `Hello world` 都是 2 个 Token，第二个 ID 却从 2260 变成了 905。

- [local_tokens.py](local_tokens.py) 用 `tokenizers` 读取独立的 `tokenizer.json`，`encode()` 返回编码对象，要用 `.ids` 取编号列表。
- [qwen_tokens.py](qwen_tokens.py) 从本地 Ollama 的 GGUF 文件读取词表和合并规则。这个示例用 `transformers` 的 `Qwen2Tokenizer`，它的 `encode()` 直接返回编号列表。

```bash
cd /Volumes/T7/llm-harness
smollm2-lora/.venv/bin/python lessons/day02/local_tokens.py "你" "我喜欢编程"
smollm2-lora/.venv/bin/python lessons/day02/qwen_tokens.py "你" "我喜欢编程"
```

## 6. 下次从这里继续 · 预测下一个 Token

先看 [show_predictions()](local_tokens.py#L34)。第 43 行的分词已经学过，从第 47 行的 `model(...)` 开始，模型才用训练好的权重计算分数。

```python
logits = model(mx.array([ids]))           # 为每个位置算出词表里各个候选的分数
last = logits[0, -1, :].astype(mx.float32)  # 取第一条输入最后一个位置的全部分数
probabilities = mx.softmax(last)          # 将分数变成概率
```

**先想一个问题。** 两句话的最后一个 Token 都是 `314`，只把第四个 Token 从 France 换成 Japan，预测结果会怎样变化？

```text
The capital of France is    [504, 3575, 282, 4649, 314]
The capital of Japan is     [504, 3575, 282, 3085, 314]
```

```bash
cd /Volumes/T7/llm-harness
smollm2-lora/.venv/bin/python lessons/day02/local_tokens.py --predict
```

脚本默认用这两句话做一次预测，每句列出概率最高的 3 个候选。先看候选和概率，再学模型怎样利用前文。

- [x] 比较字符数、Token 数和 Token ID，用整组 ID 解码还原文字。
- [ ] 了解 Embedding 怎样把编号变成向量，Q、K、V 分别做什么，注意力分数从哪里来。
- [ ] 画出文本 → ID → 向量 → Transformer → Logits → Softmax → 下一个 token 的流程。
- [ ] 做练习 D，观察只改国家名称后，同一个 is 后面的候选词和概率怎样变化。
- [ ] 复述试探、反向传播和优化器各自的作用，完成[面试三问](interview.md)，把实验结果写进[个人笔记](../../interview/day02.md)。
