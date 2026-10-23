"""在中文语料上重新训练 BPE 分词器。

复用 guppylm/prepare_data.py 的 train_tokenizer，保证特殊 token（<pad> /
<|im_start|> / <|im_end|>）与预处理设置和项目完全一致。
本脚本只读取 data/*.jsonl、写出分词器文件，不会改动训练数据。

用法：
    python tools/train_tokenizer_zh.py                       # 默认 4096 词表
    python tools/train_tokenizer_zh.py --vocab-size 8000     # 中文建议 8k-16k
    python tools/train_tokenizer_zh.py --data-dir data --output data/tokenizer.json

注意：
    - 换分词器后 token ID 映射会变，旧的 checkpoints/ 全部失效，必须从头训练模型。
    - 若词表大小与 GuppyConfig.vocab_size（默认 4096）不一致，需要同步修改
      guppylm/config.py 的 vocab_size，否则 embedding 形状不匹配。
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_texts(data_dir):
    texts = []
    for name in ("train.jsonl", "eval.jsonl"):
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        texts.append(json.loads(line)["text"])
    return texts


def main():
    parser = argparse.ArgumentParser(description="重新训练 GuppyLM 分词器")
    parser.add_argument("--data-dir", default="data",
                        help="包含 train.jsonl / eval.jsonl 的目录")
    parser.add_argument("--output", default=None,
                        help="输出路径，默认 <data-dir>/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=4096,
                        help="词表大小，中文建议 8000-16000")
    args = parser.parse_args()

    output = args.output or os.path.join(args.data_dir, "tokenizer.json")

    sys.path.insert(0, PROJECT_ROOT)
    from guppylm.prepare_data import train_tokenizer

    texts = load_texts(args.data_dir)
    if not texts:
        raise SystemExit(f"没找到数据，请检查 {args.data_dir}/train.jsonl 是否存在")

    print(f"读取 {len(texts)} 条文本，目标词表 {args.vocab_size} -> {output}")
    tok = train_tokenizer(texts, output, vocab_size=args.vocab_size)

    # 自检：编码 + 解码
    test = ("<|im_start|>user\n你好小鱼<|im_end|>\n"
            "<|im_start|>assistant\n你好。今天的水很舒服。<|im_end|>")
    ids = tok.encode(test).ids
    print(f"编码自检: {len(ids)} tokens")
    print(f"解码自检: {tok.decode(ids)}")
    print(f"完成，词表大小 = {tok.get_vocab_size()}")

    if tok.get_vocab_size() > 4096:
        print("提醒：词表 > 4096，需要把 guppylm/config.py 的 vocab_size 改成 "
              "该值（或更大），并从头训练模型。")


if __name__ == "__main__":
    main()
