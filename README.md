# ddharness

用 30 个学习日，从 Python 异步编程开始，逐步写出一个能调用本地模型和工具的 Agent Harness。

[30 天学习计划](学习计划.md) · [练习代码](mini-harness/) · [数学笔记](涉及数学相关知识/README.md)

## 学习目标

第一个目标是让助手完成一件小事。

> 读取 a.txt，把内容翻译成中文。如果文件不存在，告诉我原因。

用户只提供文件名。模型提出读取请求，Python 程序检查路径、读取文件，再把结果交给模型翻译。用单元测试和运行记录验证每一步，练习说明任务在哪里成功、在哪里失败。

后续再加入上下文管理、检索增强生成（RAG）、MCP 工具接入和不同模型接口的适配。

## 学习进度

| 课程 | 状态 | 已完成的练习 |
|---|---|---|
| [Day 01 · Python 与异步调用](lessons/day01/summary.md) | 编程练习已完成 | 校验消息，模拟异步请求，用单元测试验证正常返回、超时和取消 |
| [Day 02 · 从训练到推理](lessons/day02/summary.md) | 进行中 | 用试探法和梯度下降学习一个权重，用 Softmax 和加权平均演示注意力计算，对比 SmolLM2 和 Qwen3 的分词结果 |

## Day 02 小结 · 同一个字会分成几个 Token？

「你」的 Unicode 编号是 `U+4F60`，用 UTF-8 编码占 3 个字节。分词器按自己的 BPE 规则合并相邻单元，再查词表得到 Token ID。两个本地模型对同一句话的分词结果可以不同。

| 纯文本输入 | [SmolLM2 135M](lessons/day02/local_tokens.py) | [Qwen3 4B](lessons/day02/qwen_tokens.py) |
|---|---|---|
| 你 | 2 个 Token，`[18645, 250]` | 1 个 Token，`[56568]` |
| 我喜欢编程 | 14 个 Token | 2 个 Token，分别是「我喜欢」和「编程」 |

分词只需要词表和规则。预测下一个 Token 时，模型会用训练好的权重计算每个候选的分数，再用 Softmax 转成概率。

**下一步**　从 [local_tokens.py 第 47 行](lessons/day02/local_tokens.py#L47) 继续 Day 02 的[练习 D](lessons/day02/exercise.md)。只改国家名称，观察下一个 Token 的候选和概率如何变化。
