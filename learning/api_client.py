"""Call the local MiniMind OpenAI-compatible server (scripts/serve_openai_api.py) with the openai SDK (chapter 09 §4)."""
import argparse
import os

# Windows system proxies (read from the registry by httpx) would otherwise intercept localhost and return 502.
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
from openai import OpenAI  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*", default=["你是谁？"], help="要提问的问题，可以给多个")
    parser.add_argument("--base_url", default="http://127.0.0.1:8998/v1")
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--no_stream", action="store_true", help="关闭流式输出")
    args = parser.parse_args()

    client = OpenAI(api_key="none", base_url=args.base_url)
    for prompt in args.prompts:
        print(f"💬: {prompt}\n🧠: ", end="", flush=True)
        messages = [{"role": "user", "content": prompt}]
        if args.no_stream:
            # The server's ChatRequest defaults to stream=True, so non-streaming must be requested explicitly.
            resp = client.chat.completions.create(model="minimind", messages=messages, max_tokens=args.max_tokens, stream=False)
            print(resp.choices[0].message.content)
            continue
        stream = client.chat.completions.create(model="minimind", messages=messages, max_tokens=args.max_tokens, stream=True)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
