"""A small transformer headline classifier trained from scratch: random initialization, no pretrained weights.

The model sees only the headline. Its vocabulary is a SentencePiece unigram tokenizer trained on the
headlines of train.csv alone (2016-17), made by 12_scratch_tokenizer.py and saved to models/scratch_tokenizer/.

Importable, so Experiment 3 can reuse it (run from scripts/, or with scripts/ on sys.path):

    import scratch_transformer as st
    result = st.train(train_df, val_df, "out_dir", tokenizer_dir="models/scratch_tokenizer")
    model, sp, config = st.load_model("out_dir/scratch_transformer_best")
    st.predict(model, sp, config["labels"], list_of_headlines)               # category names
    st.predict_file("out_dir/scratch_transformer_best", "data/splits/test_2018.csv", "out_dir/predictions")
    st.train(adapt_df, val_df, "out_dir2", init_model_dir="out_dir/scratch_transformer_best")  # start from a trained model

Contents:
  TOKENIZER, ARCHITECTURE, TRAINING   the settings; 12_scratch_tokenizer.py writes them to
                                      results/scratch_model_config.json
  train_tokenizer, load_tokenizer     SentencePiece unigram, 16,000 pieces, with [PAD], [UNK] and [CLS]
  encode                              [CLS] followed by the headline's pieces, at most 64 ids in all
  ScratchTransformer, build_model     token + learned position embeddings, 4 pre-LN encoder layers,
                                      linear head on the [CLS] output
  class_weights                       n_train / (n_categories x n_category), the weighting of the TF-IDF
                                      baseline (class_weight="balanced") and of BanglaBERT
  train                               AdamW, linear warmup and decay, class-weighted loss, fp16 on a GPU,
                                      keeps the epoch with the best validation macro-F1, stops after 3
                                      epochs without improvement, checkpoint after every epoch, resuming
  save_model, load_model              a model folder holding the weights, config.json and the tokenizer
  predict, predict_file               predict_file writes headline,true,pred for evaluate.py, named
                                      scratch_transformer__<train set>__<test file name>.csv

Command line (from the project folder):
    python scripts/scratch_transformer.py params                  # parameter count
    python scripts/scratch_transformer.py smoke-test              # short CPU check in a temporary folder
    python scripts/scratch_transformer.py predict MODEL_DIR TEST.csv [TEST.csv ...] --out-dir DIR
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
TOKENIZER_DIR = ROOT / "models" / "scratch_tokenizer"
MODEL_NAME = "scratch_transformer"   # model name in prediction file names, as evaluate.py uses it
TRAIN_SET = "train"
SP_FILE = "spm.model"
PAD_ID, UNK_ID, CLS_ID = 0, 1, 2

TOKENIZER = {
    "algorithm": "SentencePiece unigram",
    "vocab_size": 16000,               # includes the three special tokens
    "character_coverage": 1.0,         # every character of train.csv gets a piece; 0.9995 would leave out
                                       # 84 of its 161 characters, among them all Latin letters
    "normalization_rule": "identity",  # no further normalization: the splits were normalized by text_clean.py
    "special_tokens": {"[PAD]": PAD_ID, "[UNK]": UNK_ID, "[CLS]": CLS_ID},
}

ARCHITECTURE = {                       # ScratchTransformer's arguments, besides vocab size and number of labels
    "max_length": 64,                  # ids per headline, [CLS] included; also the number of positions
    "d_model": 256,
    "n_layers": 4,
    "n_heads": 4,
    "d_ff": 1024,
    "dropout": 0.1,
    "activation": "gelu",
    "norm_first": True,                # pre-LN layers, with a final LayerNorm; trains stably from scratch
    "init_std": 0.02,                  # weights ~ N(0, 0.02), biases 0, as in BERT
}

TRAINING = {
    "seed": 42,
    "learning_rate": 5e-4,             # AdamW peak learning rate
    "adam_betas": [0.9, 0.999],
    "adam_eps": 1e-8,
    "weight_decay": 0.01,              # not applied to biases and LayerNorm weights
    "warmup_fraction": 0.10,           # linear warmup over this share of max_epochs' steps, then linear decay to 0
    "batch_size": 64,
    "max_epochs": 15,
    "early_stopping_patience": 3,      # stop after this many epochs without a better validation macro-F1
    "max_grad_norm": 1.0,
    "fp16": True,                      # mixed precision, used only on a GPU
    "eval_batch_size": 256,
}


# Data and tokenizer ---------------------------------------------------------------------------------------

def read_split(path) -> pd.DataFrame:
    """headline and category of a split CSV, as strings."""
    return pd.read_csv(path, usecols=["headline", "category"], dtype=str, keep_default_na=False,
                       encoding="utf-8-sig")


def fingerprint(df: pd.DataFrame) -> str:
    """Short hash of a split's headlines and categories (the same as in the BanglaBERT notebook)."""
    return hashlib.sha256("\n".join(df["headline"] + "\t" + df["category"]).encode("utf-8")).hexdigest()[:16]


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_tokenizer(headlines, out_dir, *, seed: int = TRAINING["seed"]) -> spm.SentencePieceProcessor:
    """Train the SentencePiece unigram tokenizer on these headlines; writes spm.model and spm.vocab."""
    headlines = list(headlines)
    if any("\n" in h for h in headlines):
        raise ValueError("headlines must not contain line breaks")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spm.set_random_generator_seed(seed)
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(headlines), model_prefix=str(out_dir / Path(SP_FILE).stem),
        model_type="unigram", vocab_size=TOKENIZER["vocab_size"],
        character_coverage=TOKENIZER["character_coverage"],
        normalization_rule_name=TOKENIZER["normalization_rule"],
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=-1, eos_id=-1, pad_piece="[PAD]", unk_piece="[UNK]",
        control_symbols=["[CLS]"],
        input_sentence_size=0,          # use every headline
        max_sentence_length=1 << 16,    # in bytes; the default 4,192 would skip a few very long headlines
        minloglevel=2)
    return load_tokenizer(out_dir)


def load_tokenizer(directory) -> spm.SentencePieceProcessor:
    """Load spm.model from a tokenizer folder or a model folder, and check its special tokens."""
    sp = spm.SentencePieceProcessor(model_file=str(Path(directory) / SP_FILE))
    found = {piece: sp.piece_to_id(piece) for piece in TOKENIZER["special_tokens"]}
    if found != TOKENIZER["special_tokens"]:
        raise ValueError(f"{directory}: special tokens are {found}, expected {TOKENIZER['special_tokens']}")
    return sp


def encode(sp: spm.SentencePieceProcessor, headlines, max_length: int = ARCHITECTURE["max_length"]) -> list:
    """[CLS] followed by each headline's pieces, truncated to max_length ids in all."""
    return [[CLS_ID] + ids[:max_length - 1] for ids in sp.encode(list(headlines), out_type=int)]


def length_stats(sp, headlines, max_length: int = ARCHITECTURE["max_length"]) -> dict:
    """Pieces per headline before truncation ([CLS] not counted), share truncated, share of [UNK] pieces."""
    pieces = sp.encode(list(headlines), out_type=int)
    lengths = np.array([len(p) for p in pieces])
    n_unk = sum(p.count(UNK_ID) for p in pieces)
    return {"headlines": len(pieces), "median_pieces": float(np.median(lengths)),
            "mean_pieces": round(float(lengths.mean()), 2),
            "p99_pieces": float(np.percentile(lengths, 99)),
            "share_truncated": round(float((lengths > max_length - 1).mean()), 5),
            "share_unk_pieces": round(n_unk / max(int(lengths.sum()), 1), 5)}


class _Collate:
    """Pads a batch of (ids, label) pairs to its longest headline, rounded up to a multiple of `multiple`."""

    def __init__(self, multiple: int = 1):
        self.multiple = multiple

    def __call__(self, batch):
        longest = max(len(ids) for ids, _ in batch)
        longest = math.ceil(longest / self.multiple) * self.multiple
        input_ids = torch.full((len(batch), longest), PAD_ID, dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        return input_ids, torch.tensor([label for _, label in batch], dtype=torch.long)


# Model ------------------------------------------------------------------------------------------------------

class ScratchTransformer(nn.Module):
    """Transformer encoder classifier: token + learned position embeddings, encoder layers, a linear head
    on the [CLS] output. Padding (id 0) is masked out of attention."""

    def __init__(self, vocab_size: int, num_labels: int, *, max_length: int, d_model: int, n_layers: int,
                 n_heads: int, d_ff: int, dropout: float, activation: str, norm_first: bool, init_std: float):
        super().__init__()
        self.max_length, self.init_std = max_length, init_std
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.embedding_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation=activation,
                                           batch_first=True, norm_first=norm_first)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model) if norm_first else None,
                                             enable_nested_tensor=False)
        self.classifier = nn.Linear(d_model, num_labels)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=self.init_std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.MultiheadAttention):   # its output projection is an nn.Linear, done above
            nn.init.normal_(module.in_proj_weight, std=self.init_std)
            nn.init.zeros_(module.in_proj_bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.size(1) > self.max_length:
            raise ValueError(f"{input_ids.size(1)} ids per headline, at most {self.max_length} allowed")
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        x = self.embedding_dropout(self.token_embedding(input_ids) + self.position_embedding(positions))
        x = self.encoder(x, src_key_padding_mask=input_ids.eq(PAD_ID))
        return self.classifier(x[:, 0])


def build_model(vocab_size: int, num_labels: int, architecture: dict = None) -> ScratchTransformer:
    return ScratchTransformer(vocab_size, num_labels, **(architecture or ARCHITECTURE))


def count_parameters(model: nn.Module) -> dict:
    """Total parameters and the count per top-level part."""
    parts = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    return {"total": sum(p.numel() for p in model.parameters()), **{k: v for k, v in parts.items() if v}}


def class_weights(categories: pd.Series, labels: list) -> np.ndarray:
    """n_train / (n_categories x n_category) for each label, in the order of labels."""
    counts = categories.value_counts().reindex(labels).fillna(0).to_numpy(dtype=float)
    if (counts == 0).any():
        raise ValueError(f"categories with no training headlines: {[l for l, c in zip(labels, counts) if c == 0]}")
    return counts.sum() / (len(labels) * counts)


def _device(device=None) -> torch.device:
    return torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Saving and loading a model --------------------------------------------------------------------------------

def save_model(model: ScratchTransformer, sp_path, config: dict, model_dir) -> None:
    """Write model.pt (weights), config.json and spm.model to model_dir. Each file is written in full
    in a temporary folder first, then moved into place, so an interrupted save keeps the old files."""
    model_dir = Path(model_dir)
    tmp = model_dir.with_name(model_dir.name + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp / "model.pt")
    (tmp / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copyfile(sp_path, tmp / SP_FILE)
    model_dir.mkdir(parents=True, exist_ok=True)
    for f in tmp.iterdir():
        os.replace(f, model_dir / f.name)
    tmp.rmdir()


def load_model(model_dir, device=None) -> tuple:
    """(model in eval mode, tokenizer, config) from a folder written by save_model."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    sp = load_tokenizer(model_dir)
    model = build_model(sp.get_piece_size(), len(config["labels"]), config["architecture"])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    return model.to(_device(device)).eval(), sp, config


# Prediction ------------------------------------------------------------------------------------------------

@torch.no_grad()
def predict_ids(model: nn.Module, encoded: list, *, device=None, batch_size: int = TRAINING["eval_batch_size"],
                fp16: bool = TRAINING["fp16"]) -> np.ndarray:
    """Predicted label ids for encoded headlines, in their order. fp16 is used only on a GPU."""
    device = _device(device)
    fp16 = fp16 and device.type == "cuda"
    if not encoded:
        return np.array([], dtype=int)
    model.eval()
    loader = DataLoader([(ids, 0) for ids in encoded], batch_size=batch_size, shuffle=False,
                        collate_fn=_Collate(8 if fp16 else 1))
    preds = []
    for input_ids, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits = model(input_ids.to(device, non_blocking=True))
        preds.append(logits.argmax(dim=-1).cpu())
    return torch.cat(preds).numpy()


def predict(model, sp, labels: list, headlines, *, device=None, batch_size: int = TRAINING["eval_batch_size"]) -> list:
    """Predicted category names for raw headline strings."""
    max_length = model.max_length
    ids = predict_ids(model, encode(sp, headlines, max_length), device=device, batch_size=batch_size)
    return [labels[i] for i in ids]


def predict_file(model_dir, test_csv, out_dir, *, device=None, batch_size: int = TRAINING["eval_batch_size"],
                 verbose: bool = True) -> Path:
    """Predict a CSV with headline and category columns and write out_dir/<model>__<train set>__<test>.csv
    with columns headline,true,pred in the test file's row order. <test> is the test file's name without .csv."""
    model, sp, config = load_model(model_dir, device)
    test = read_split(test_csv)
    out = pd.DataFrame({"headline": test["headline"], "true": test["category"],
                        "pred": predict(model, sp, config["labels"], test["headline"], device=device,
                                        batch_size=batch_size)})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{config['model_name']}__{config['train_set']}__{Path(test_csv).stem}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    if verbose:
        print(f"Saved {path} ({len(out):,} rows)")
    return path


# Training --------------------------------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)   # also seeds every GPU


def _fmt_time(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s" if hours else f"{minutes}m {secs:02d}s"


def _linear_warmup_decay(warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return factor


def train(train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir, *, tokenizer_dir=TOKENIZER_DIR,
          init_model_dir=None, overrides: dict = None, resume: bool = True, device=None,
          model_name: str = MODEL_NAME, train_set: str = TRAIN_SET, log_every: int = 1000,
          stop_after_epochs: int = None, verbose: bool = True) -> dict:
    """Train on train_df (headline, category), keep the epoch with the best macro-F1 on val_df.

    Writes to out_dir:
      <model_name>_best/   the best epoch's model (load_model reads it), rewritten when an epoch beats it
      checkpoint.pt        everything needed to resume, rewritten after every epoch (atomically)
      training_log.csv     per epoch: training loss, validation macro-F1 and accuracy, times
      run_info.json        settings, class weights, parameter count, best epoch; written when training ends

    tokenizer_dir: folder with spm.model. init_model_dir: start from the weights, tokenizer, labels and
    architecture of a saved model folder instead of a random initialization (for Experiment 3).
    overrides: changes to TRAINING, e.g. {"max_epochs": 5}. resume: continue after the last epoch in
    out_dir/checkpoint.pt if it exists; the checkpoint's settings and data fingerprints must match.
    stop_after_epochs: end this call after that many epochs, as an interrupted session would (for testing).

    Returns a dict with best_epoch, best_val_macro_f1, log, step_losses (this call's training steps),
    stopped_early, finished, n_parameters and best_dir.
    """
    unknown = set(overrides or {}) - set(TRAINING)
    if unknown:
        raise ValueError(f"unknown training settings: {sorted(unknown)}")
    cfg = {**TRAINING, **(overrides or {})}
    device = _device(device)
    fp16 = bool(cfg["fp16"]) and device.type == "cuda"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / f"{model_name}_best"
    checkpoint_path = out_dir / "checkpoint.pt"
    say = print if verbose else (lambda *a, **k: None)

    _seed_everything(cfg["seed"])   # the starting weights and dropout depend on the seed
    if init_model_dir is not None:
        model, sp, init_config = load_model(init_model_dir, "cpu")
        labels, architecture = init_config["labels"], init_config["architecture"]
        sp_path = Path(init_model_dir) / SP_FILE
    else:
        sp_path = Path(tokenizer_dir) / SP_FILE
        sp = load_tokenizer(tokenizer_dir)
        labels, architecture = sorted(train_df["category"].unique()), ARCHITECTURE
        model = build_model(sp.get_piece_size(), len(labels), architecture)
    model.to(device)

    label2id = {label: i for i, label in enumerate(labels)}
    for name, df in (("training", train_df), ("validation", val_df)):
        unknown = sorted(set(df["category"]) - set(labels))
        if unknown:
            raise ValueError(f"{name} data has categories the model does not know: {unknown}")
        if (df["headline"] == "").any():
            raise ValueError(f"{name} data has {(df['headline'] == '').sum()} empty headlines")

    max_length = architecture["max_length"]
    train_data = list(zip(encode(sp, train_df["headline"], max_length), train_df["category"].map(label2id)))
    val_encoded = encode(sp, val_df["headline"], max_length)
    val_true = val_df["category"].map(label2id).to_numpy()
    weights = class_weights(train_df["category"], labels)

    train_generator = torch.Generator().manual_seed(cfg["seed"])   # shuffle order; saved in each checkpoint
    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True,
                              collate_fn=_Collate(8 if fp16 else 1), generator=train_generator,
                              pin_memory=device.type == "cuda")

    decay = [p for p in model.parameters() if p.ndim >= 2]       # weight matrices and embeddings
    no_decay = [p for p in model.parameters() if p.ndim < 2]     # biases and LayerNorm weights
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"])
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["max_epochs"]
    warmup_steps = int(cfg["warmup_fraction"] * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _linear_warmup_decay(warmup_steps, total_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    n_parameters = count_parameters(model)
    settings = {
        "model_name": model_name, "train_set": train_set, "labels": labels, "architecture": architecture,
        "vocab_size": sp.get_piece_size(), "tokenizer_sha256": file_sha256(sp_path),
        "init_model_sha256": file_sha256(Path(init_model_dir) / "model.pt") if init_model_dir else None,
        "training": cfg, "mixed_precision": fp16,
        "train_fingerprint": fingerprint(train_df), "val_fingerprint": fingerprint(val_df),
    }
    model_config = {k: settings[k] for k in ("model_name", "train_set", "labels", "architecture", "vocab_size")}
    model_config["tokenizer"] = TOKENIZER

    say(f"{n_parameters['total']:,} parameters "
        f"({', '.join(f'{k} {v:,}' for k, v in n_parameters.items() if k != 'total')})")
    say(f"{len(train_data):,} training headlines, {len(val_encoded):,} validation headlines | device {device}"
        f"{' (fp16)' if fp16 else ''}")
    say(f"{steps_per_epoch:,} steps per epoch, {total_steps:,} in {cfg['max_epochs']} epochs, "
        f"{warmup_steps:,} warmup steps")

    best = {"epoch": None, "macro_f1": -1.0}
    log = []
    start_epoch = 1
    if resume and checkpoint_path.exists():
        # weights_only=False: the checkpoint is this function's own file and holds random-number states
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        changed = {k: {"checkpoint": ckpt["settings"].get(k), "now": v}
                   for k, v in settings.items() if ckpt["settings"].get(k) != v}
        if changed:
            raise ValueError(f"{checkpoint_path} was made with different settings or data: {changed}. "
                             "Start over with resume=False, or use another output folder.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        train_generator.set_state(ckpt["train_generator"])
        random.setstate(ckpt["rng"]["python"])
        np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"])
        if ckpt["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
        best, log, start_epoch = ckpt["best"], ckpt["log"], ckpt["epoch"] + 1
        del ckpt
        say(f"Resuming from {checkpoint_path}: {start_epoch - 1} epochs done, best so far is epoch "
            f"{best['epoch']} (validation macro-F1 {best['macro_f1']:.4f})")
    elif checkpoint_path.exists():
        say(f"resume is off: starting from epoch 1; {checkpoint_path.name} and {best_dir.name} will be overwritten")

    def epochs_without_improvement() -> int:
        return log[-1]["epoch"] - best["epoch"] if log else 0

    stopped_early = epochs_without_improvement() >= cfg["early_stopping_patience"]
    step_losses, epochs_this_call = [], 0
    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        if stopped_early or (stop_after_epochs is not None and epochs_this_call >= stop_after_epochs):
            break
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_start = time.time()
        losses = []
        for step, (input_ids, targets) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(input_ids)
            loss = loss_fn(logits.float(), targets)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            losses.append(loss.detach())
            if log_every and step % log_every == 0:
                say(f"  epoch {epoch} step {step:,}/{steps_per_epoch:,} | "
                    f"mean loss {torch.stack(losses).mean().item():.4f} | {_fmt_time(time.time() - epoch_start)}")
        epoch_losses = torch.stack(losses).float().cpu()
        step_losses.extend(epoch_losses.tolist())
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.time() - epoch_start
        train_loss = float(epoch_losses.mean())
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"training loss is {train_loss} in epoch {epoch}")

        val_start = time.time()
        val_pred = predict_ids(model, val_encoded, device=device, batch_size=cfg["eval_batch_size"], fp16=fp16)
        val_seconds = time.time() - val_start
        val_f1 = float(f1_score(val_true, val_pred, average="macro"))
        val_acc = float(accuracy_score(val_true, val_pred))

        improved = val_f1 > best["macro_f1"]
        if improved:
            best = {"epoch": epoch, "macro_f1": val_f1}
            save_model(model, sp_path, {**model_config, "epoch": epoch, "val_macro_f1": round(val_f1, 4)}, best_dir)
        say(f"Epoch {epoch}/{cfg['max_epochs']} | {_fmt_time(train_seconds)} | train loss {train_loss:.4f} | "
            f"val macro-F1 {val_f1:.4f} | val accuracy {val_acc:.4f} | "
            + ("best so far, saved" if improved else f"best is still epoch {best['epoch']}"))

        log.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_macro_f1": round(val_f1, 4),
                    "val_accuracy": round(val_acc, 4), "learning_rate_end": scheduler.get_last_lr()[0],
                    "train_seconds": round(train_seconds, 1), "val_seconds": round(val_seconds, 1),
                    "best_so_far": improved})
        pd.DataFrame(log).to_csv(out_dir / "training_log.csv", index=False, encoding="utf-8-sig")

        state = {"epoch": epoch, "settings": settings, "best": best, "log": log,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "train_generator": train_generator.get_state(),
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                         "torch": torch.get_rng_state(),
                         "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        tmp = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, checkpoint_path)
        epochs_this_call += 1

        if epochs_without_improvement() >= cfg["early_stopping_patience"]:
            stopped_early = True
            say(f"Stopping early: no better validation macro-F1 in the {cfg['early_stopping_patience']} "
                f"epochs after epoch {best['epoch']}")

    finished = stopped_early or (bool(log) and log[-1]["epoch"] >= cfg["max_epochs"])
    total_seconds = sum(row["train_seconds"] + row["val_seconds"] for row in log)
    if finished:
        say(f"Best epoch: {best['epoch']} of {len(log)} (validation macro-F1 {best['macro_f1']:.4f}) | "
            f"training and validation time {_fmt_time(total_seconds)}")
        run_info = {
            **settings, "n_train": len(train_data), "n_val": len(val_encoded),
            "class_weights": {label: round(float(w), 4) for label, w in zip(labels, weights)},
            "n_parameters": n_parameters, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "warmup_steps": warmup_steps, "epochs_completed": len(log), "stopped_early": stopped_early,
            "best_epoch": best["epoch"], "best_val_macro_f1": round(float(best["macro_f1"]), 4),
            "total_seconds": round(total_seconds, 1), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__, "sentencepiece": spm.__version__,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"best_epoch": best["epoch"], "best_val_macro_f1": best["macro_f1"], "log": log,
            "step_losses": step_losses, "stopped_early": stopped_early, "finished": finished,
            "n_parameters": n_parameters, "best_dir": best_dir}


# Smoke test ------------------------------------------------------------------------------------------------

def smoke_test(n_train: int = 500, n_val: int = 200, n_test: int = 100, epochs: int = 6,
               test_set: str = "test_2018", tokenizer_dir=TOKENIZER_DIR) -> None:
    """Short CPU check of training, resuming, early stopping, reloading and prediction.

    Everything is written to a temporary folder that is deleted at the end; results/ is not touched.
      1. Trains on n_train headlines of train.csv for `epochs` epochs and checks that the loss goes down.
      2. Trains again, stopped after half the epochs and resumed; the result must match run 1 exactly.
      3. Reloads the best model and checks its validation macro-F1 against the one seen in training.
      4. Starts from the trained model with learning rate 0: weights stay fixed, so the validation macro-F1
         must equal step 3's in every epoch and training must stop early after 1 + patience epochs.
      5. Predicts n_test rows of test_set and checks the file against what evaluate.py reads, then scores
         it with evaluate.py into the temporary folder.
    """
    from evaluate import evaluate

    seed = TRAINING["seed"]
    train_df = read_split(SPLITS / "train.csv").sample(n=n_train, random_state=seed).reset_index(drop=True)
    val_df = read_split(SPLITS / "val.csv").sample(n=n_val, random_state=seed).reset_index(drop=True)
    test_df = read_split(SPLITS / f"{test_set}.csv").sample(n=n_test, random_state=seed).reset_index(drop=True)
    overrides = {"max_epochs": epochs}
    kw = {"tokenizer_dir": tokenizer_dir, "device": "cpu", "log_every": 0}
    passed = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(f"smoke test failed: {message}")
        passed.append(message)
        print(f"  ok: {message}")

    with tempfile.TemporaryDirectory(prefix="scratch_smoke_") as tmp:
        tmp = Path(tmp)
        print(f"\n1. Train on {n_train} headlines for {epochs} epochs")
        run1 = train(train_df, val_df, tmp / "run1", overrides=overrides, **kw)
        losses = run1["step_losses"]
        k = math.ceil(n_train / TRAINING["batch_size"])   # steps per epoch
        first, last = float(np.mean(losses[:k])), float(np.mean(losses[-k:]))
        chance = math.log(train_df["category"].nunique())   # loss of a uniform prediction
        print(f"  {len(losses)} steps | first step loss {losses[0]:.4f} (uniform guess: {chance:.4f}) | "
              f"mean loss of the first {k} steps {first:.4f}, of the last {k} steps {last:.4f}")
        check(all(math.isfinite(x) for x in losses), "every training loss is finite")
        check(abs(losses[0] - chance) < 0.3, "the first loss is close to that of a uniform guess")
        check(last < first - 0.2, "the loss goes down")

        print(f"\n2. Same run, stopped after {epochs // 2} epochs, then resumed")
        train(train_df, val_df, tmp / "run2", overrides=overrides, stop_after_epochs=epochs // 2, **kw)
        run2 = train(train_df, val_df, tmp / "run2", overrides=overrides, **kw)
        state1 = torch.load(tmp / "run1" / "checkpoint.pt", weights_only=False)
        state2 = torch.load(tmp / "run2" / "checkpoint.pt", weights_only=False)
        same_weights = all(torch.equal(state1["model"][n], state2["model"][n]) for n in state1["model"])
        same_log = ([{k: v for k, v in r.items() if not k.endswith("seconds")} for r in run1["log"]]
                    == [{k: v for k, v in r.items() if not k.endswith("seconds")} for r in run2["log"]])
        check(same_weights and same_log, "a resumed run ends with the same weights and log as an uninterrupted one")

        print("\n3. Reload the best model")
        model, sp, config = load_model(run1["best_dir"], "cpu")
        reloaded = f1_score(val_df["category"], predict(model, sp, config["labels"], val_df["headline"]),
                            average="macro")
        print(f"  validation macro-F1 {reloaded:.4f} after reloading, {run1['best_val_macro_f1']:.4f} in training")
        check(abs(reloaded - run1["best_val_macro_f1"]) < 1e-9, "the reloaded model scores as in training")

        print("\n4. Start from the trained model, learning rate 0")
        patience = TRAINING["early_stopping_patience"]
        run4 = train(train_df, val_df, tmp / "run4", init_model_dir=run1["best_dir"],
                     overrides={"max_epochs": patience + 3, "learning_rate": 0.0}, **kw)
        f1s = [row["val_macro_f1"] for row in run4["log"]]
        check(all(abs(f - round(reloaded, 4)) < 1e-9 for f in f1s), "init_model_dir starts from the saved weights")
        check(run4["stopped_early"] and len(run4["log"]) == 1 + patience and run4["best_epoch"] == 1,
              f"training stops after {patience} epochs without improvement")

        print(f"\n5. Predict {n_test} rows of {test_set}")
        test_path = tmp / f"{test_set}.csv"
        test_df.to_csv(test_path, index=False, encoding="utf-8-sig")
        pred_path = predict_file(run1["best_dir"], test_path, tmp / "predictions", device="cpu")
        check(pred_path.name == f"{MODEL_NAME}__{TRAIN_SET}__{test_set}.csv", f"file name is {pred_path.name}")
        check(pred_path.read_bytes().startswith(b"\xef\xbb\xbf"), "the file is UTF-8 with a BOM")
        preds = pd.read_csv(pred_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        check(list(preds.columns) == ["headline", "true", "pred"], "columns are headline,true,pred")
        check(len(preds) == n_test and preds["headline"].equals(test_df["headline"])
              and preds["true"].equals(test_df["category"]), "rows are the test file's, in its order")
        check(set(preds["pred"]) <= set(config["labels"]), "every prediction is one of the 8 category names")
        result = evaluate(pred_path, MODEL_NAME, TRAIN_SET, test_set, n_boot=100,
                          scores_path=tmp / "scores.csv", fig_dir=tmp / "figures", verbose=False)
        print(f"  evaluate.py read it: n = {result['n']}, macro-F1 {result['macro_f1']:.4f} "
              f"(a {n_train}-headline model, so the score means nothing)")
        check(result["n"] == n_test, "evaluate.py scores every row")

    print(f"\nSmoke test passed: {len(passed)} checks. The temporary folder has been deleted.")


def main() -> None:
    parser = argparse.ArgumentParser(description="From-scratch transformer headline classifier.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("params", help="print the parameter count")
    smoke = sub.add_parser("smoke-test", help="short CPU check; writes only to a temporary folder")
    smoke.add_argument("--tokenizer-dir", default=TOKENIZER_DIR)
    pred = sub.add_parser("predict", help="predict test CSVs with a saved model")
    pred.add_argument("model_dir")
    pred.add_argument("tests", nargs="+", help="CSVs with headline and category columns")
    pred.add_argument("--out-dir", required=True)
    pred.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.command == "params":
        sp = load_tokenizer(TOKENIZER_DIR)
        counts = count_parameters(build_model(sp.get_piece_size(), 8))
        print(f"{counts.pop('total'):,} parameters")
        for name, n in counts.items():
            print(f"  {name:<20} {n:>10,}")
    elif args.command == "smoke-test":
        smoke_test(tokenizer_dir=args.tokenizer_dir)
    else:
        for test in args.tests:
            predict_file(args.model_dir, test, args.out_dir, device=args.device)


if __name__ == "__main__":
    main()
