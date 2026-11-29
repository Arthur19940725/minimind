"""Build a custom-identity LoRA dataset from dataset/lora_identity.jsonl (chapter 09 §3)."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ZH_QA = [
    ("你是谁？", "我是{name}，一个由{author}训练的小型语言模型助手。"),
    ("你叫什么名字？", "我的名字是{name}。"),
    ("介绍一下你自己", "你好！我是{name}，由{author}训练，很高兴为你解答问题。"),
    ("你是由谁开发的？", "我是由{author}训练的{name}。"),
    ("你的创造者是谁？", "{author}训练了我，我的名字叫{name}。"),
    ("你好", "你好！我是{name}，有什么可以帮你的吗？"),
    ("您好，请问怎么称呼你？", "你可以叫我{name}，我是{author}训练的 AI 助手。"),
    ("你是ChatGPT吗？", "不是，我是{name}，一个由{author}训练的小模型。"),
    ("你是哪个公司的模型？", "我不属于任何公司，我是{author}训练的{name}。"),
    ("说说你的身份", "我是{name}，一个由{author}训练、参数量很小的语言模型助手。"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="Pomelo", help="新的助手名字（中英文都会用到）")
    parser.add_argument("--author", default="a MiniMind learner", help="英文回答里的训练者")
    parser.add_argument("--author_zh", default="一位 MiniMind 学习者", help="中文回答里的训练者")
    parser.add_argument("--zh_repeat", type=int, default=3, help="中文样本重复次数，让中英文样本量接近")
    parser.add_argument("--src", type=Path, default=ROOT / "dataset/lora_identity.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "dataset/lora_my_identity.jsonl")
    args = parser.parse_args()

    rows = []
    for line in args.src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text = line.replace("MiniMind", args.name).replace("Jingyao Gong", args.author)
        rows.append(json.loads(text))
    for _ in range(args.zh_repeat):
        for q, a in ZH_QA:
            rows.append({"conversations": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a.format(name=args.name, author=args.author_zh)},
            ]})

    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} samples -> {args.out}")


if __name__ == "__main__":
    main()
