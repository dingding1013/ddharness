"""在 mini-harness 目录运行 python -m unittest discover -s tests -p 'test_practice.py' -v"""

import unittest

from practice import CheckMessage, Message


# check() 是同步方法，所以继承 unittest.TestCase。
class PracticeTests(unittest.TestCase):
    def test_valid_message(self):
        message = Message(role="user", content="你好")
        checker = CheckMessage(message)

        # 正常消息应返回 True。
        self.assertTrue(checker.check())

    def test_invalid_role(self):
        message = Message(role="assistant", content="你好")
        checker = CheckMessage(message)

        # 预期 check() 抛出 ValueError。没有抛出异常时，测试就会失败。
        with self.assertRaises(ValueError):
            checker.check()

    def test_empty_content(self):
        checker = CheckMessage(Message("user", ""))

        with self.assertRaises(ValueError):
            checker.check()

    def test_whitespace_content(self):
        # 只有空格、制表符和换行符时，strip() 的结果也是空字符串。
        checker = CheckMessage(Message("user", "  \t\n"))

        with self.assertRaises(ValueError):
            checker.check()

    def test_non_string_content(self):
        # 故意传整数 123，验证类型检查发生在 strip() 之前。
        checker = CheckMessage(Message("user", 123))

        with self.assertRaises(TypeError):
            checker.check()


if __name__ == "__main__":
    unittest.main()
