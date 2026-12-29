"""用本地 Ollama 的 qwen3:4b 给普通文本分词，不加载权重，不添加聊天模板。"""

import argparse
import json
import struct
from pathlib import Path

from transformers import Qwen2Tokenizer

MODELS = Path(__file__).resolve().parents[2] / "models"


def show_tokens(tokenizer: Qwen2Tokenizer, text: str) -> None:
    # 1. 把整句话编码成一组 Token ID。
    ids = tokenizer.encode(text, add_special_tokens=False)
    print("原文", text)
    print("Token 数量", len(ids))
    print("Token ID", ids)

    # 2. 逐个查看。部分字符需要多个 token 才能拼好，单独解码可能显示 �。
    for token_id in ids:
        print(token_id, "→", repr(tokenizer.decode([token_id])))

    # 3. 把整组 ID 一起解码，恢复原文。
    print("整句解码", tokenizer.decode(ids))


def load_qwen_tokenizer() -> Qwen2Tokenizer:
    # Ollama 的清单记录了 qwen3:4b 对应哪个模型文件。
    manifest = MODELS / "manifests/registry.ollama.ai/library/qwen3/4b"
    layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    digest = next(layer["digest"] for layer in layers
                  if layer["mediaType"] == "application/vnd.ollama.image.model")
    metadata = read_metadata(MODELS / "blobs" / digest.replace(":", "-"))

    # 本地 Qwen3 在 GGUF 里指定使用 qwen2 预分词规则。
    if metadata["tokenizer.ggml.pre"] != "qwen2":
        raise ValueError("这个模型使用了不同的预分词规则")
    tokens = metadata["tokenizer.ggml.tokens"]
    vocab = {token: i for i, token in enumerate(tokens)}
    merges = [tuple(pair.split(" ")) for pair in metadata["tokenizer.ggml.merges"]]
    return Qwen2Tokenizer(vocab=vocab, merges=merges)


def read_metadata(path: Path) -> dict:
    """只读 GGUF v3 文件开头的元数据，遇到权重区之前就结束。"""
    with path.open("rb") as file:
        magic, version, _, count = struct.unpack("<4sIQQ", file.read(24))
        if magic != b"GGUF" or version != 3:
            raise ValueError("示例只支持小端 GGUF v3 文件")

        def number(size):
            return int.from_bytes(file.read(size), "little")

        def string():
            return file.read(number(8)).decode("utf-8")

        # GGUF 用数字标记数据类型。8 表示字符串，9 表示数组。
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        metadata = {}
        for _ in range(count):
            key = string()
            kind = number(4)
            if kind == 8:
                metadata[key] = string()
            elif kind == 9:
                item_type, length = number(4), number(8)
                if item_type == 8:
                    metadata[key] = [string() for _ in range(length)]
                else:
                    file.seek(length * sizes[item_type], 1)
            else:
                file.seek(sizes[kind], 1)
        return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="使用本地 Qwen3 分词")
    parser.add_argument("texts", nargs="*", help="要分词的句子")
    args = parser.parse_args()

    tokenizer = load_qwen_tokenizer()
    for text in args.texts or ["我喜欢编程"]:
        show_tokens(tokenizer, text)


if __name__ == "__main__":
    main()
