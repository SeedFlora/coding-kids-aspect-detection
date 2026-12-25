"""Portable fine-tuned Transformer comparator (B3a IndoBERT / B3b multilingual MiniLM).

Optional dependencies (`pip install -r requirements-transformers.txt`) and local
canonical review JSONL data are required to execute training.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import numpy as np

from .core import checked_split, dump_json, get_texts, load_config, load_data, metrics, micro_f1, select_thresholds
from .taxonomy import GROUP_LABELS, build_6group_targets, mlros_resample_indices


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_b3(
    data_path: Path,
    splits_dir: Path,
    out_dir: Path,
    config_path: Path,
    model_name: str,
    pooling: str,
    view: str,
    strategy: str,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    seed: int,
) -> list[dict]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    class TextDataset(Dataset):
        def __init__(self, texts: list[str], y: np.ndarray, tok):
            self.enc = tok(texts, truncation=True, max_length=max_length, padding=False)
            self.y = y.astype(np.float32)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, idx):
            return {
                "input_ids": self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx],
                "labels": self.y[idx],
            }

    class EncoderClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(self.encoder.config.hidden_size, len(GROUP_LABELS))

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            if pooling == "cls":
                pooled = out.last_hidden_state[:, 0]
            else:
                mask = attention_mask.unsqueeze(-1).type_as(out.last_hidden_state)
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            return self.head(self.drop(pooled))

    cfg = load_config(config_path)
    repo_root = Path(__file__).resolve().parents[2]
    rows, orig_labels, index, y21 = load_data(data_path, repo_root / cfg["labels_21_path"])
    y6 = build_6group_targets(orig_labels, y21)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def collate(batch):
        ml = max(len(x["input_ids"]) for x in batch)
        ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), ml), dtype=torch.long)
        ys = torch.tensor(np.stack([x["labels"] for x in batch]), dtype=torch.float32)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask, "labels": ys}

    results = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in sorted(splits_dir.glob("outer_*.json")):
        set_seed(seed)
        split = json.loads(sp.read_text(encoding="utf-8-sig"))
        fit, val, test = checked_split(split, rows, index)
        if strategy == "mlros":
            loc, _ = mlros_resample_indices(y6[fit], max_ratio=cfg.get("mlros_max_ratio", 0.5), seed=seed)
            fit_use = fit[loc]
        else:
            fit_use = fit

        fit_loader = DataLoader(TextDataset(get_texts(rows, fit_use, view), y6[fit_use], tokenizer), batch_size=batch_size, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(TextDataset(get_texts(rows, val, view), y6[val], tokenizer), batch_size=64, shuffle=False, collate_fn=collate)
        test_loader = DataLoader(TextDataset(get_texts(rows, test, view), y6[test], tokenizer), batch_size=64, shuffle=False, collate_fn=collate)

        model = EncoderClassifier().to(device)
        pos = y6[fit_use].sum(0).clip(min=1)
        neg = len(fit_use) - pos
        pos_weight = torch.tensor(neg / pos, dtype=torch.float32, device=device) if strategy == "weighted" else None
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, len(fit_loader) * epochs)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

        best_val = -1.0
        best_state = None
        best_thr = 0.5
        for _ in range(epochs):
            model.train()
            for batch in fit_loader:
                opt.zero_grad()
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                loss = loss_fn(logits, batch["labels"].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            model.eval()
            vp = []
            with torch.no_grad():
                for batch in val_loader:
                    vp.append(torch.sigmoid(model(batch["input_ids"].to(device), batch["attention_mask"].to(device))).cpu().numpy())
            v_prob = np.vstack(vp)
            g_thr, _, _ = select_thresholds(y6[val], v_prob, cfg)
            v_score = micro_f1(y6[val], v_prob >= g_thr)
            if v_score > best_val:
                best_val = v_score
                best_thr = g_thr
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        tp = []
        with torch.no_grad():
            for batch in test_loader:
                tp.append(torch.sigmoid(model(batch["input_ids"].to(device), batch["attention_mask"].to(device))).cpu().numpy())
        t_prob = np.vstack(tp)
        m = metrics(y6[test], (t_prob >= best_thr).astype(np.uint8), t_prob, GROUP_LABELS)
        results.append(
            {
                "provider": split["provider"],
                "n": m["n"],
                "micro_f1": m["micro_f1"],
                "macro_f1": m["macro_f1_supported"],
                "exact_match": m["exact_match"],
                "hamming_loss": m["hamming_loss"],
                "val_threshold": best_thr,
            }
        )
    dump_json(out_dir / "b3_results.json", results)
    return results


def main():
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Fine-tune IndoBERT or MiniLM across 6 LOPO folds.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=repo_root / "splits")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "local_outputs_b3")
    ap.add_argument("--config", type=Path, default=repo_root / "configs" / "p1_6group.json")
    ap.add_argument("--model-name", default="indobenchmark/indobert-base-p1")
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    ap.add_argument("--view", choices=["raw", "masked"], default="raw")
    ap.add_argument("--strategy", choices=["unweighted", "weighted", "mlros"], default="mlros")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    res = run_b3(
        args.data,
        args.splits_dir,
        args.out_dir,
        args.config,
        args.model_name,
        args.pooling,
        args.view,
        args.strategy,
        args.epochs,
        args.batch_size,
        args.lr,
        args.max_length,
        args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
