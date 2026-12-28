import asyncio
import unittest

from mock_client import Message, MockClient, ask


class MockClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_success(self):
        question = Message("user", "你好")
        result = await ask(MockClient(delay=0), question, timeout=1)
        self.assertEqual(result, Message("assistant", "你好，我是模拟模型。"))

    async def test_timeout(self):
        # 预算为 0，事件循环在下一次调度时取消等待，不需要真的等 60 秒。
        with self.assertRaises(TimeoutError):
            await ask(MockClient(delay=60), Message("user", "你好"), timeout=0)

    async def test_external_cancel(self):
        # 外部取消和自身超时有不同语义。先确认任务已经进入 chat。
        started = asyncio.Event()

        class WaitingClient(MockClient):
            async def chat(self, message):
                started.set()
                return await super().chat(message)

        task = asyncio.create_task(
            ask(WaitingClient(delay=60), Message("user", "你好"), timeout=10)
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_invalid_role(self):
        with self.assertRaisesRegex(ValueError, "user"):
            await ask(MockClient(delay=0), Message("system", "你好"), timeout=1)


if __name__ == "__main__":
    unittest.main()
