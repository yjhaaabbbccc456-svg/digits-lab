"""从固定划分和预测记录更新离线演示的内嵌数据，HTML 本身保留可编辑的样式和算法。"""
import base64
import csv
import json
from pathlib import Path
import re

import numpy as np
from sklearn.datasets import load_digits

from experiment import OFFSET

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "docs/lab.html"
TAG = '<script id="dataset" type="application/json">'
MODELS = ("basic", "axial", "top3", "eight")


def read_rows(name):
    with (ROOT / f"results/{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def encode_data():
    images, labels = load_digits(return_X_y=True)
    split = read_rows("split")
    train = [int(r["id"]) for r in split if r["subset"] == "train"]
    test = [int(r["id"]) for r in split if r["subset"] == "test"]
    if len(test) != 360 or len(train) != 1437 or sorted(train + test) != list(range(len(images))):
        raise ValueError("划分表缺行或有重复编号")
    if any(int(r["digit"]) != labels[int(r["id"])] for r in split):
        raise ValueError("标签与原始数据不一致")
    totals = {m: [0] * len(OFFSET) for m in MODELS}
    for table, models in [("predictions", ("basic", "axial")),
                          ("extension_predictions", ("top3", "eight"))]:
        needed = {(i, d) for i in test for d in OFFSET}
        for row in read_rows(table):
            sid, d = int(row["id"]), row["direction"]
            if (sid, d) not in needed or int(row["true"]) != labels[sid]:
                raise ValueError(f"{table} 出现重复记录或样本不匹配")
            needed.remove((sid, d))
            for m in models:
                totals[m][list(OFFSET).index(d)] += int(row[m] == row["true"])
        if needed:
            raise ValueError(f"{table} 缺少记录")
    return dict(images=base64.b64encode(images.astype("uint8").tobytes()).decode("ascii"),
                labels=labels.tolist(), train=train, test=test,
                directions=list(OFFSET), offsets=[list(v) for v in OFFSET.values()], correct=totals)


def rebuild():
    template = PAGE.read_text(encoding="utf-8")
    payload = json.dumps(encode_data(), separators=(",", ":"))
    html, n = re.subn(f"({TAG}).*?(</script>)", lambda m: m[1] + payload + m[2],
                      template, flags=re.DOTALL)
    if n != 1:
        raise ValueError("需要且仅需一个 dataset 数据块")
    PAGE.write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    rebuild()
