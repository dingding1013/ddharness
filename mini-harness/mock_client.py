"""Day 01：本地模拟模型请求。运行 python mock_client.py 可查看两种结果。"""

import asyncio
import json
from dataclasses import asdict, dataclass


@dataclass
class Message:
    role: str
    content: str


class MockClient:
    def __init__(self, delay: float) -> None:
        self.delay = delay  # 模拟模型耗时，单位为秒

    async def chat(self, message: Message) -> Message:
        if message.role != "user":
            raise ValueError("本课只接受 user 消息")
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            print("  chat 收到取消信号，停止等待")
            raise  # 保留取消语义，交给上层处理
        return Message(role="assistant", content="你好，我是模拟模型。")


async def ask(client: MockClient, message: Message, timeout: float) -> Message:
    # 调用方决定愿意等多久。这里的 chat 和 ask 在同一个 Task 中执行。
    async with asyncio.timeout(timeout):
        return await client.chat(message)

# 这是一个协程函数，用于演示如何在超时情况下调用模拟模型，并处理可能出现的 TimeoutError
async def main() -> None:
    message = Message(role="user", content="你好")
    print("输入", json.dumps(asdict(message), ensure_ascii=False))
    for delay in (0.05, 1.0):
        timeout = 0.3
        print(f"模拟耗时 {delay} 秒，等待上限 {timeout} 秒")
        try:
            answer = await ask(MockClient(delay), message, timeout)
        except TimeoutError:
            print("  调用方收到 TimeoutError")
        else:
            print("  输出", json.dumps(asdict(answer), ensure_ascii=False))


if __name__ == "__main__":
    # 运行主协程，演示在不同模拟耗时下的超时处理效果
    # asyncio.run() 是在当前线程中启动一个事件循环（Event Loop）。
    asyncio.run(main())
