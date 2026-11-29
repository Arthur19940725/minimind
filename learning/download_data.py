"""Download MiniMind datasets / weights from ModelScope, optionally only the first N MB of a JSONL (chapter 09)."""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/{}"
WEIGHT_URL = "https://www.modelscope.cn/models/gongjy/minimind-3-pytorch/resolve/master/{}"
CHUNK = 1 << 20


def download(url, dest, max_bytes=0):
    request = urllib.request.Request(url, headers={"User-Agent": "minimind-learning"})
    if max_bytes:
        request.add_header("Range", f"bytes=0-{max_bytes - 1}")
    tmp = dest.with_name(dest.name + ".tmp")
    done = 0
    with urllib.request.urlopen(request, timeout=60) as resp, tmp.open("wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        while chunk := resp.read(CHUNK):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
    print()
    if total and done != total:
        raise RuntimeError(f"incomplete download: {done} of {total} bytes")
    if max_bytes and dest.suffix == ".jsonl":
        data = tmp.read_bytes()
        cut = data.rfind(b"\n") + 1  # drop the trailing partial line
        tmp.write_bytes(data[:cut])
    tmp.replace(dest)
    lines = sum(1 for _ in dest.open("rb")) if dest.suffix == ".jsonl" else None
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB{f', {lines} lines' if lines is not None else ''})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="数据集文件名（如 sft_t2t_mini.jsonl）或权重文件名（如 full_sft_768.pth）")
    parser.add_argument("--mb", type=int, default=0, help="只下载前 N MB（仅对 .jsonl 有意义），0 表示完整下载")
    parser.add_argument("--name", help="保存的文件名（只下载一个文件时可用），默认与源文件同名")
    args = parser.parse_args()
    if args.name and len(args.files) > 1:
        sys.exit("--name 只能配合单个文件使用")

    for name in args.files:
        is_weight = name.endswith(".pth")
        url = (WEIGHT_URL if is_weight else DATASET_URL).format(name)
        dest = ROOT / ("out" if is_weight else "dataset") / (args.name or name)
        dest.parent.mkdir(exist_ok=True)
        download(url, dest, 0 if is_weight else args.mb * CHUNK)


if __name__ == "__main__":
    main()
