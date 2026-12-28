# 第 1 课 · 用 Python 写一次有超时限制的模型请求

[30 天计划](../../学习计划.md)　·　[动手练习](exercise.md)　·　[面试三问](interview.md)　·　[复盘](summary.md)

假设你在 Halo 里输入「你好」。模型可能在 50 毫秒后回复，也可能迟迟没有响应。今天只研究其中一段逻辑。

**调用方只愿意等 300 毫秒。模型没答完，谁负责叫停？哪一行代码最先知道这件事？**

本课用本地程序模拟网络等待，回复是一句写好的中文。无需联网、启动 Ollama 或配置密钥。把等待时间改成不同的数值，程序的行为就能重复验证。

## 先跑一遍（10 分钟）

项目已有 Python 3.12 独立环境。每次打开新终端先执行前两行。下文的命令均在 mini-harness 下运行。

```bash
cd /Volumes/T7/llm-harness/mini-harness
source .venv/bin/activate
python --version
python mock_client.py
```

```text
输入 {"role": "user", "content": "你好"}
模拟耗时 0.05 秒，等待上限 0.3 秒
  输出 {"role": "assistant", "content": "你好，我是模拟模型。"}
模拟耗时 1.0 秒，等待上限 0.3 秒
  chat 收到取消信号，停止等待
  调用方收到 TimeoutError
```

两个请求的输入相同。第一轮拿到了一个 Message，第二轮产生了异常。先把这个观察记下来，后面再看为什么最后两行显示不同的事件。

## 1　从一条 JSON 看懂 dataclass（25 分钟）

打开 [mock_client.py](../../mini-harness/mock_client.py)，先读 Message 定义。

```python
@dataclass
class Message:
    role: str
    content: str
```

对照你熟悉的 Go 写法，两个字段承担相同的工作。

```go
type Message struct {
    Role    string `json:"role"`
    Content string `json:"content"`
}
```

Python 的 @dataclass 会生成初始化、对象展示和按字段比较等方法。于是你能写 `Message("user", "你好")`，也能直接比较两个 Message。把下面的命令粘贴进终端，观察同一条消息的三种表示。

```bash
python - <<'PY'
import json
from dataclasses import asdict
from mock_client import Message

msg = Message("user", "你好")
print(msg)
print(asdict(msg))
print(json.dumps(asdict(msg), ensure_ascii=False))
print(Message("user", 123))
PY
```

| 终端输出 | 在程序里做什么 |
|---|---|
| `Message(role='user', content='你好')` | Python 对象，通过 msg.content 取值 |
| `{'role': 'user', 'content': '你好'}` | 字典，通过键取值 |
| `{"role": "user", "content": "你好"}` | JSON 文本，可用于构造 HTTP 请求体 |

第四行会成功构造一个 content 为数字的对象。类型注解方便编辑器和静态检查工具发现问题。想在运行时拒绝非法输入，就要写校验逻辑。今天的示例只检查角色，正文校验留给你练习。

## 2　从调用到等待，中间发生了什么（30 分钟）

看 [example.py](example.py)，先猜一下数字 2、3、4、5 的打印顺序。

```bash
python ../lessons/day01/example.py
```

1. `pending = reply()` 创建协程对象，先打印 2。
2. `call_soon(...)` 把打印 4 的回调放入事件循环待执行队列。
3. `await pending` 进入 reply，直接打印 3。
4. `await asyncio.sleep(0)` 主动挂起当前任务，已排队的回调得到执行机会，打印 4。
5. 恢复 reply 后打印 5，返回字符串，main 收到结果并打印 6。

**关键观察**　外层已经写了 await，3 仍然比 4 早。这是因为被等待的协程可以立刻执行，直到遇到实际挂起点才交还执行权。

| 熟悉的 Go 概念 | 本课里的 Python 写法 | 注意点 |
|---|---|---|
| struct | @dataclass | 字段注解不自动做运行时校验 |
| 普通函数调用 | 调用 async def 得到协程 | 还需要 await 或调度 |
| go f() | asyncio.create_task(f()) | Task 通常在同一个事件循环线程里协作运行 |
| context.WithTimeout | async with asyncio.timeout(...) | Go 常检查 ctx.Done()，这里通过取消异常传递信号 |
| time.Sleep | await asyncio.sleep(...) | Python 的 time.sleep 会占住事件循环线程 |

## 3　按调用顺序读模拟客户端（35 分钟）

返回 [mock_client.py](../../mini-harness/mock_client.py)。按 main → ask → chat 的顺序读，最后再看入口。

| 代码 | 它负责的事 |
|---|---|
| `asyncio.run(main())` | 建立事件循环，运行入口，结束后清理 |
| `MockClient(delay)` | 创建实例，self.delay 保存模拟耗时 |
| `answer = await ask(...)` | 等待成功结果，处理调用失败 |
| `async with asyncio.timeout(timeout)` | 给当前 Task 中这段操作设置等待上限 |
| `await client.chat(message)` | 用一个 Message 换取另一个 Message |
| `await asyncio.sleep(self.delay)` | 模拟等待外部 I/O，让事件循环可以处理其他事情 |

对照两次执行的时间线，时间为示意值。

```text
快速    0 ms ───── 50 ms 返回 Message                300 ms 期限已撤销
慢速    0 ms ────────────────────────────────────── 300 ms 触发取消
                                                        ↓
                                 chat 在等待处收到 CancelledError
                                                        ↓
                                 chat 执行清理，用 raise 继续抛出
                                                        ↓
                                 退出 timeout 作用域，转换成 TimeoutError
                                                        ↓
                                 main 捕获异常并显示超时
```

这里 main、ask、chat 通过直接 await 串起来，运行在同一个 Task 中。**调用方设定上限，事件循环到期发起取消，正在等待的协程先感知取消，调用方最终处理超时。** 如果另一个任务直接调用 task.cancel()，外部取消通常继续表现为 CancelledError。两种情况需要分开处理。

真实请求还多一层边界。本地停止等待后，远端是否仍在计算取决于连接与服务端的取消机制。今天的模拟只能验证本地行为。

## 4　自己动手（70 分钟）

先做 [三项练习](exercise.md)，再读 [参考测试](../../mini-harness/tests/test_mock_client.py)。从这里运行测试。

```bash
python -m unittest discover -s tests -v -b
```

初始版本应看到 4 个测试通过。参数 -b 会收起成功用例里的打印内容。每个测试都是独立实验，可以先只看 test_success 和 test_timeout。

## 5　交卷（15 分钟）

合上源码，用自己的话回答开头的问题。再打开 [面试三问](interview.md) 核对答案，把观察写入 [个人笔记](../../interview/day01.md)。完成条件见 [自查表](summary.md)。

明天用 [已有训练代码](../../learn-model/model.py) 手算一次损失变化，区分今天的客户端等待和模型内部的计算。
