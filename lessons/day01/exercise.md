# Day 01 · 动手练习

[返回讲义](README.md)　·　预计 70 分钟。下列命令默认已按讲义激活环境，工作目录为 mini-harness。

## A　让两次请求都成功，再让它们都超时（15 分钟）

先猜下面三次结果，再运行。这里只传入不同参数，保留原示例不动。

```bash
python - <<'PY'
import asyncio
from mock_client import Message, MockClient, ask

async def experiment():
    for limit in (0.01, 0.3, 1.5):
        for delay in (0.05, 1.0):
            try:
                await ask(MockClient(delay), Message("user", "你好"), limit)
            except TimeoutError:
                result = "超时"
            else:
                result = "成功"
            print(f"等待上限 {limit}，模型耗时 {delay}，结果 {result}")

asyncio.run(experiment())
PY
```

把六个结果填进个人笔记。若刚好在截止时间附近，调度开销可能影响结果。测试业务行为时尽量拉开成功和失败的时间差。

## B　给消息增加输入校验（20 分钟）

在 mini-harness 中新建 practice.py，导入 Message，自己实现函数 `validate(message: Message) -> None`。先写测试，再写实现。

| 输入 | 期望 |
|---|---|
| Message("user", "你好") | 验证通过 |
| Message("user", "   ") | ValueError |
| Message("user", 123) | TypeError |
| Message("system", "你好") | ValueError |

从 `isinstance` 和 `str.strip()` 开始。想一想，如果先调用 strip 再检查类型，第三组会抛出什么异常？

## C　亲手写两条异步测试（35 分钟）

在 mini-harness/tests 下新建 test_practice.py。用下面的骨架，把两个 self.fail 换成自己的断言。练习文件独立于参考实现。

```python
import unittest
from mock_client import Message, MockClient, ask


class PracticeTests(unittest.IsolatedAsyncioTestCase):
    async def test_reply(self):
        question = Message("user", "你好")
        self.fail("用 delay=0 调用 ask，断言返回角色和内容")

    async def test_deadline(self):
        question = Message("user", "你好")
        self.fail("用 delay=60、timeout=0 验证 TimeoutError")
```

```bash
python -m unittest discover -s tests -p 'test_practice.py' -v
```

先确认两个测试都失败。完成实现后重新运行，检查两条都通过，并确认没有等待 60 秒。可用 `with self.assertRaises(TimeoutError):` 包住实际等待语句。

**加练**　在单独实验里把 sleep(0) 那一行移除，预测回调和最后两次打印的顺序。若想并发请求，分别测量连续两次 await 和 asyncio.gather 的总时间，解释为什么不同。
