# Day 01 · 从一条消息到一次异步调用

[讲义](README.md) · [动手练习](exercise.md) · [个人复盘](../../interview/day01.md) · [下一课 · 从训练到推理](../day02/README.md)

这节课可以用两条线复述。第一条是**消息怎么进程序，如何判断是否合法**。第二条是**发出请求后谁在等，等太久又由谁叫停**。

## 1　沿着一条命令读 Python

在 mini-harness 目录运行 [practice.py](../../mini-harness/practice.py)。

```bash
cd /Volumes/T7/llm-harness/mini-harness
.venv/bin/python practice.py --role user --content "Hello World"
```

| 读到的代码 | 应该联想到什么 |
|---|---|
| from dataclasses import dataclass | 从标准库模块中取出装饰器。模块查找会用到 sys.path |
| if __name__ == "__main__" | 直接运行脚本时进入这个分支，导入测试时跳过 |
| parser.add_argument("--content", ...) | 定义命令行选项，解析后通过 args.content 获取值 |
| Message(role=..., content=...) | 实例化数据类，@dataclass 按字段生成初始化等方法 |
| self.message = message | 当前实例保存了对消息对象的引用 |
| def check(self) -> bool | 声明返回类型。类型注解默认不做运行时校验 |

**昨天的报错**　`Message(..., description=parser.description)` 中，右边是解析器的帮助说明，左边是 Message 初始化方法必须接受的关键字。原来的 Message 只有两个字段，所以多传一个会报 unexpected keyword argument。补上可选字段后可以保存这段说明。若只需要 --help 显示说明，保留在 parser 上就够了。

**字符串和整数**　命令行传入 --content 123，默认得到字符串 "123"。在 Python 里直接写 Message("user", 123)，得到的是整数。先用 isinstance 检查类型，再调用 strip 判断去掉两端空白后是否为空。

## 2　一个对象，三种表示

```python
msg = Message("user", "你好")                  # 对象，用 msg.content 访问
data = asdict(msg)                            # 字典，用 data["content"] 访问
text = json.dumps(data, ensure_ascii=False)    # JSON 字符串，可以发送
```

这里假定已经从 dataclasses 导入 asdict，导入 json，并定义了 Message。把 msg 赋给另一个变量只是多了一个引用。删除一个变量名不会强制释放其他地方仍在使用的对象。

## 3　协程、任务和事件循环

| 写法 | 发生了什么 |
|---|---|
| async def A() | 定义协程函数 |
| a = A() | 创建协程对象，函数体还没有运行 |
| await a | 在当前 Task 中进入 a，遇到实际挂起点才交还执行权 |
| asyncio.create_task(A()) | 新建独立 Task，由当前事件循环调度 |
| asyncio.run(main()) | 在当前线程建立事件循环，运行主任务，结束后清理 |

**为什么先打印 3 再打印 4？** [example.py](example.py) 中 call_soon 把回调排入队列。await pending 直接进入 reply 打印 3。执行到 sleep(0) 主动挂起，回调才有机会打印 4。

**同一个线程也能并发。** 直接 await A() 再 await B()，B 要等 A 返回。若提前创建两个独立 Task，它们就能交替推进。假设两次 I/O 各等待 3 秒，顺序等待约 6 秒，并发等待约 3 秒。time.sleep 会阻塞循环线程，连超时回调也可能延迟。

## 4　为什么超时后看到了两种异常？

[模拟客户端](../../mini-harness/mock_client.py) 里 main → ask → chat → sleep 是一条调用链，由同一个 Task 执行。sleep 挂起时，main 也在等。

| 超时预算 | 模拟耗时 50 ms | 模拟耗时 1 s |
|---|---|---|
| 10 ms | 超时 | 超时 |
| 300 ms | 成功 | 超时 |
| 1.5 s | 成功 | 成功 |

这张表是参考结果，自己的预测和实验记录写在个人复盘页。

```text
300 ms 到期 → 事件循环运行超时回调 → 请求取消当前 Task
→ chat 等待处收到 CancelledError → 清理后 raise 继续传播
→ 退出 timeout 作用域 → 自己触发的取消转换为 TimeoutError
→ main 捕获 TimeoutError
```

如果是其他任务主动取消，通常会向外传播 CancelledError。网络请求也要分清本地和远端的状态，客户端停止等待并不能证明模型服务器已经停止计算。

## 5　为什么校验失败，测试却通过？

在 [test_practice.py](../../mini-harness/tests/test_practice.py) 中，预期写在断言里。

```python
with self.assertRaises(TypeError):
    checker.check()
```

实际抛出 TypeError 或其子类，断言通过。正常返回会得到 FAIL，意外抛出 ValueError 会得到 ERROR。普通方法用 TestCase，异步方法可用 IsolatedAsyncioTestCase。try 的 else 只在 try 正常执行到底时运行，即使 if 的条件为假也可能运行。

```bash
cd /Volumes/T7/llm-harness/mini-harness
.venv/bin/python -m unittest discover -s tests -v -b
```

**目前的学习进度**　项目已有 5 个校验测试和 4 个异步参考测试。还可以独立重写一条成功和一条超时测试，补上三组等待实验及面试复盘。下面保留原来的自查项，按自己的完成情况打勾。

## 自查表

完成时自己勾选。运行参考示例和独立完成练习分开记录。

- [ ] 能确认当前 Python 来自 mini-harness/.venv。
- [ ] 能用 Message、asdict 和 json.dumps 解释对象、字典、JSON 之间的关系。
- [ ] 能说清示例为什么先打印 3，随后才打印 4。
- [ ] 实验过三种等待上限，能解释慢请求中的两种异常。
- [ ] 独立写出正文校验、成功测试和超时测试。
- [ ] 能说出本地停止等待与远端停止推理之间的区别。
- [ ] 完成 [面试复盘](../../interview/day01.md)，再勾选 [学习计划](../../学习计划.md) 中的 Day 01。

**记住一个接口**　以后接真实模型时，先保留调用方的 Message 输入、结果和超时处理，替换模拟客户端的等待及固定返回逻辑。遇到工具调用或流式事件时再扩展返回结构。
