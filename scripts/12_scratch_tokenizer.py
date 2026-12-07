"""Step 12: the tokenizer of the from-scratch transformer, and the model's settings for the paper.

1. Trains a SentencePiece unigram tokenizer (16,000 pieces) on the headlines of data/splits/train.csv
   only, so its vocabulary reflects 2016-17 alone. Saves it to models/scratch_tokenizer/ (not in git):
   spm.model, spm.vocab and tokenizer_info.json (settings, train.csv fingerprint, sentencepiece version,
   sha256 of spm.model).
2. Prints, for every split, the pieces per headline, the share of headlines longer than the model's 64 ids
   (they are truncated) and the share of [UNK] pieces.
3. Writes results/scratch_model_config.json: architecture, tokenizer and training settings, class weights
   and the parameter count, for the Method section.

The settings come from scratch_transformer.py (TOKENIZER, ARCHITECTURE, TRAINING), which also holds the
model and its training code. Training runs on a GPU in notebooks/scratch_transformer.ipynb, which needs
models/scratch_tokenizer/ uploaded to Google Drive.

Run from anywhere:  python scripts/12_scratch_tokenizer.py
"""
import json
import math
from datetime import datetime

import pandas as pd
import sentencepiece as spm
import torch

import scratch_transformer as st

SPLIT_NAMES = ["train", "val", "test_2016_2017", "test_2018", "test_2019", "test_2020", "test_2024_2026"]
CONFIG_PATH = st.ROOT / "results" / "scratch_model_config.json"


def main() -> None:
    train = st.read_split(st.SPLITS / "train.csv")
    print(f"Training the tokenizer on {len(train):,} headlines of train.csv ...")
    sp = st.train_tokenizer(train["headline"], st.TOKENIZER_DIR)
    sp_path = st.TOKENIZER_DIR / st.SP_FILE
    info = {**st.TOKENIZER, "trained_on": "train.csv", "train_headlines": len(train),
            "train_fingerprint": st.fingerprint(train), "seed": st.TRAINING["seed"],
            "sentencepiece": spm.__version__, "spm_model_sha256": st.file_sha256(sp_path),
            "created": datetime.now().isoformat(timespec="seconds")}
    (st.TOKENIZER_DIR / "tokenizer_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(f"Saved {st.TOKENIZER_DIR} ({sp.get_piece_size():,} pieces)\n")

    stats = {}
    for name in SPLIT_NAMES:
        headlines = train["headline"] if name == "train" else st.read_split(st.SPLITS / f"{name}.csv")["headline"]
        stats[name] = st.length_stats(sp, headlines)
    table = pd.DataFrame(stats).T
    print(f"Pieces per headline ([CLS] not counted); longer than {st.ARCHITECTURE['max_length'] - 1} pieces "
          "is truncated")
    print(table.to_string(formatters={"share_truncated": "{:.3%}".format, "share_unk_pieces": "{:.3%}".format}))

    labels = sorted(train["category"].unique())
    model = st.build_model(sp.get_piece_size(), len(labels))
    params = st.count_parameters(model)
    weights = st.class_weights(train["category"], labels)
    steps_per_epoch = math.ceil(len(train) / st.TRAINING["batch_size"])
    total_steps = steps_per_epoch * st.TRAINING["max_epochs"]

    config = {
        "model": st.MODEL_NAME,
        "description": "Transformer encoder classifier trained from scratch (random initialization, no "
                       "pretrained weights) on the headline alone; vocabulary from train.csv (2016-17) only.",
        "parameters": params,
        "labels": labels,
        "tokenizer": {**st.TOKENIZER, "trained_on": f"train.csv headlines ({len(train):,})",
                      "sentencepiece": spm.__version__,
                      "train_pieces_per_headline": {k: stats["train"][k] for k in
                                                    ("median_pieces", "mean_pieces", "p99_pieces",
                                                     "share_truncated")}},
        "architecture": {**st.ARCHITECTURE, "vocab_size": sp.get_piece_size(), "num_labels": len(labels),
                         "embeddings": "token embeddings + learned position embeddings, summed, then dropout",
                         "classifier_input": "final hidden state of [CLS], the first token",
                         "classifier": "one linear layer",
                         "padding": "masked out of attention"},
        "training": {**st.TRAINING, "optimizer": "AdamW",
                     "schedule": "linear warmup from 0, then linear decay to 0 at max_epochs",
                     "loss": "cross-entropy weighted by n_train / (n_categories x n_category)",
                     "model_selection": "epoch with the best macro-F1 on val.csv",
                     "train_set": "train.csv", "val_set": "val.csv", "train_headlines": len(train),
                     "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                     "warmup_steps": int(st.TRAINING["warmup_fraction"] * total_steps),
                     "class_weights": {label: round(float(w), 4) for label, w in zip(labels, weights)}},
        "torch": torch.__version__,
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{params['total']:,} parameters "
          f"({', '.join(f'{k} {v:,}' for k, v in params.items() if k != 'total')})")
    print(f"Saved {CONFIG_PATH}")


if __name__ == "__main__":
    main()
