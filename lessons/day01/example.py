"""观察创建协程、进入协程和让出执行权的先后顺序。"""

import asyncio


async def reply() -> str:
    print("3 进入 reply")
    await asyncio.sleep(0)  # 主动让出执行权，事件循环可以运行其他已就绪的任务
    print("5 恢复 reply")
    return "你好"


async def main() -> None:
    print("1 准备创建协程")
    pending = reply()
    print("2 已创建协程，函数体还没开始执行")
    asyncio.get_running_loop().call_soon(print, "4 事件循环运行已排队的回调")
    answer = await pending
    print("6 收到回复", answer)


if __name__ == "__main__":
    asyncio.run(main())
