"""
Builds the dictionary shipped with the accent model: the UniDic readings the
model gets wrong. It's only right for the model it's built from, so rebuild it
with every new `accent.safetensors`:

    uv run accent_dict.py --model accent.safetensors --output accent-dict.json.zip
"""

import argparse
import json
import zipfile
from collections import defaultdict
from multiprocessing import Pool

from e2k import AccentPredictor
from e2k_train.accent import AccentDataset


def init(path: str):
    global model
    model = AccentPredictor(path=path)


def predict(reading: str) -> int:
    return model(reading)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="an exported accent model")
    parser.add_argument("--lex", default="vendor/lex.csv")
    parser.add_argument("--output", default="vendor/accent-dict.json.zip")
    args = parser.parse_args()

    data = AccentDataset(args.lex).data
    with Pool(initializer=init, initargs=(args.model,)) as pool:
        preds = pool.map(predict, [reading for reading, _, _ in data], 500)
    # {accent: readings}, space separated
    wrong = defaultdict(list)
    for (reading, accent, _), pred in zip(data, preds):
        if pred != int(accent):
            wrong[int(accent)].append(reading)
    out = {str(accent): " ".join(sorted(wrong[accent])) for accent in sorted(wrong)}
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_LZMA) as z:
        z.writestr("accent-dict.json", json.dumps(out, ensure_ascii=False))
    print(f"{sum(map(len, wrong.values()))} of {len(data)} readings")


if __name__ == "__main__":
    main()
