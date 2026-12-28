import argparse
from dataclasses import dataclass


@dataclass
class Message:
    role: str
    content: str
    description: str = ""  # 可选字段，不传时默认为空字符串


class CheckMessage:
    def __init__(self, message: Message) -> None:
        self.message = message

    def check(self) -> bool:
        if self.message.role != "user":
            raise ValueError("本课只接受 user 消息")
        # 先确认是字符串，再调用字符串的 strip() 方法。
        if not isinstance(self.message.content, str):
            raise TypeError("消息内容必须是字符串")
        if not self.message.content.strip():
            raise ValueError("消息内容不能为空")
        return True


if __name__ == "__main__":
    # 1. 定义命令行参数。没有传入时，使用 default 指定的值。
    parser = argparse.ArgumentParser(description="检查消息的角色和内容")
    parser.add_argument("--role", default="user", help="消息角色，默认 user")
    parser.add_argument("--content", default="你好", help="消息内容，默认 你好")

    # 2. 解析终端输入，例如 python practice.py --role user --content "Hello World"
    args = parser.parse_args()

    # 3. 把解析到的参数传给 Message。
    message = Message(
        role=args.role,
        content=args.content,
        description=parser.description,  # 把解析器的帮助说明复制到消息中
    )
    print("收到的消息:", message)


    checker = CheckMessage(message)
    try:
        if checker.check():
            print("消息检查通过")
    except (TypeError, ValueError) as e:
        print("消息检查失败:", e)
        raise SystemExit(1)
    else:
        print("消息检查完成")
