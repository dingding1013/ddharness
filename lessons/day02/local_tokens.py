"""使用本地 SmolLM2 缓存。默认只分词，--predict 才加载模型。"""

import argparse
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "smollm2-lora/hf-cache/models--mlx-community--SmolLM2-135M-Instruct/snapshots"


def find_snapshot() -> Path:
    print(sorted(CACHE.glob("*")))
    for snapshot in sorted(CACHE.glob("*")):
        if all((snapshot / name).is_file() for name in
               ("tokenizer.json", "config.json", "model.safetensors")):
            return snapshot
    raise SystemExit(f"未找到本地 SmolLM2 文件，请检查 {CACHE}")


def show_tokens(snapshot: Path, texts: list[str]) -> None:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for text in texts:
        # 输入匹配token id
        ids = tokenizer.encode(text, add_special_tokens=False).ids

        print(f"-- {text!r}  字符数={len(text)}  token 数={len(ids)}  ID={ids}")
         # token id 反解汉字
        print("  解码", repr(tokenizer.decode(ids, skip_special_tokens=False)))


def show_predictions(snapshot: Path, texts: list[str]) -> None:
    try:
        import mlx.core as mx
        from mlx_lm import load
    except ImportError as exc:
        raise SystemExit(f"请使用已有的 MLX 环境和支持 Metal 的终端。{exc}") from exc

    model, tokenizer = load(str(snapshot))
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise SystemExit("预测至少需要一个输入 token")
        # 一次输入一条文本。只取最后一个位置，预测紧跟在它后面的 token。
        logits = model(mx.array([ids]))
        last = logits[0, -1, :].astype(mx.float32)
        probabilities = mx.softmax(last)
        print(f"{text!r}  ID={ids}  输出形状={logits.shape}")
        for token_id in mx.argsort(-probabilities)[:3].tolist():
            piece = tokenizer.decode([token_id], skip_special_tokens=False)
            print(f"  {token_id:5d}  {piece!r}  {probabilities[token_id].item():.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="查看本地模型的分词或下一 token 候选")
    parser.add_argument("--predict", action="store_true", help="执行一步前向推理")
    parser.add_argument("texts", nargs="*", help="每个带空格的输入请单独加引号")
    args = parser.parse_args()
    snapshot = find_snapshot()
    if args.predict:
        show_predictions(snapshot, args.texts or ["The capital of France is", "The capital of Japan is"])
    else:
        #print(args.texts)
        show_tokens(snapshot, args.texts or ["Hello World", "你好", "世界", "中国"])


if __name__ == "__main__":
    main()
