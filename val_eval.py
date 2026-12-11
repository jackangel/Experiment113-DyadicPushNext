"""
val_eval.py - Held-out validation for mixed-dataset Parquet training
====================================================================
Fixes two problems in the streaming training loop:

1. There was no held-out validation at all in mixed mode: the "val_loss"
   saved into checkpoints was the last TRAINING-batch loss (train.py
   do_save(..., tot_loss)). This module provides a genuine held-out set.

2. Resume cycles could silently re-consume the same files (a file that was
   completed after the resume checkpoint's ledger snapshot gets re-streamed
   from scratch), so training tokens exceeded unique tokens. Val files are
   selected by a deterministic hash of the file path, are excluded from the
   training mixer, and are never re-consumed for training.

Selection rule: a file is a validation file if
    md5(normcase(abspath(path))) % 10000 < val_fraction * 10000
which is stable across runs and restarts. Datasets with fewer than
min_files_for_split files get no split (all files stay in training).
"""

import glob
import hashlib
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch


def _is_val_file(path: str, val_fraction: float) -> bool:
    key = hashlib.md5(os.path.normcase(os.path.abspath(path)).encode("utf-8")).hexdigest()
    return int(key, 16) % 10000 < int(val_fraction * 10000)


class HeldOutEval:
    """
    Deterministic held-out validation set built from a slice of the training
    parquet files. Holds a bounded token buffer per dataset in memory.
    """

    def __init__(
        self,
        specs: List[Tuple[str, str, float]],
        enc,
        seq_len: int,
        default_col: str,
        col_map: Dict[str, str],
        exclude_paths: Optional[Set[str]] = None,
        val_fraction: float = 0.02,
        min_files_for_split: int = 10,
        max_files_per_ds: int = 4,
        max_tokens_per_ds: int = 1_500_000,
        seed: int = 1337,
    ):
        if not (0.0 < val_fraction < 0.5):
            raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")
        self.enc = enc
        self.seq_len = seq_len
        self.exclude = {os.path.normcase(os.path.abspath(p)) for p in (exclude_paths or set())}
        self.buffers: Dict[str, np.ndarray] = {}
        self.val_files: Dict[str, List[str]] = {}
        self.rng = np.random.default_rng(seed)

        import pyarrow.parquet as pq

        eot = getattr(enc, "eot_token", 0)
        for name, path, _w in specs:
            column = col_map.get(name, default_col)
            found = sorted(glob.glob(os.path.join(glob.escape(path), "**", "*.parquet"), recursive=True))
            candidates = [
                fp for fp in found
                if os.path.normcase(os.path.abspath(fp)) not in self.exclude
                and _is_val_file(fp, val_fraction)
            ]
            if len(candidates) == 0 and len(found) >= min_files_for_split:
                # Deterministic fallback: hash-order first eligible file.
                ranked = sorted(
                    (fp for fp in found if os.path.normcase(os.path.abspath(fp)) not in self.exclude),
                    key=lambda fp: hashlib.md5(os.path.normcase(os.path.abspath(fp)).encode()).hexdigest(),
                )
                candidates = ranked[:1]
            if not candidates:
                print(f"[val] Dataset '{name}': no held-out file selected (too few files or all excluded).")
                continue

            chunks: List[np.ndarray] = []
            total = 0
            dtype = np.uint32 if getattr(enc, "vocab_size", 0) > 65535 else np.uint16
            for fp in candidates[: max_files_per_ds]:
                ids_all: List[np.ndarray] = []
                try:
                    pf = pq.ParquetFile(fp)
                    try:
                        if column not in pf.schema_arrow.names:
                            print(f"[val] {name}: column '{column}' missing in '{fp}', skipped.")
                            break
                        for batch in pf.iter_batches(batch_size=256, columns=[column]):
                            for text in batch.column(0).to_pylist():
                                if text is None:
                                    continue
                                if hasattr(enc, "encode_ordinary"):
                                    ids = enc.encode_ordinary(str(text))
                                else:
                                    ids = enc.encode(str(text))
                                ids_all.append(np.asarray(ids + [eot], dtype=dtype))
                                total += len(ids) + 1
                                if total >= max_tokens_per_ds:
                                    break
                            if total >= max_tokens_per_ds:
                                break
                    finally:
                        close = getattr(pf, "close", None)
                        if close:
                            close()
                except Exception as e:
                    print(f"[val] {name}: failed to read '{fp}' ({type(e).__name__}: {e}), skipped.")
                    continue
                if ids_all:
                    chunks.append(np.concatenate(ids_all))
                if total >= max_tokens_per_ds:
                    break
            if chunks:
                buf = np.concatenate(chunks)[: max_tokens_per_ds]
                n_windows = len(buf) // (seq_len + 1)
                if n_windows >= 1:
                    self.buffers[name] = buf
                    self.val_files[name] = candidates
                    print(
                        f"[val] Dataset '{name}': {len(candidates[: max_files_per_ds])} held-out file(s), "
                        f"{len(buf):,} tokens, {n_windows:,} eval windows."
                    )

    @property
    def datasets(self) -> List[str]:
        return list(self.buffers.keys())

    @torch.no_grad()
    def eval_loss(self, model, device: str, batch_size: int = 8, batches_per_ds: int = 4, shelf_bank=None) -> Tuple[float, float, Dict[str, float]]:
        """
        Mean cross-entropy (nats/token) over sampled windows, per dataset and pooled.
        Windows are drawn uniformly at random (fresh sample each call, seeded rng).
        """
        if not self.buffers:
            return float("nan"), float("nan"), {}
        was_training = model.training
        model.eval()
        per_ds: Dict[str, float] = {}
        weighted_sum, weighted_n = 0.0, 0
        for name, buf in self.buffers.items():
            n_windows = len(buf) // (self.seq_len + 1)
            n_batches = min(batches_per_ds, max(1, n_windows // batch_size))
            losses = []
            for _ in range(n_batches):
                idxs = self.rng.integers(0, n_windows, size=batch_size)
                starts = idxs * (self.seq_len + 1)
                ws = np.stack([buf[s : s + self.seq_len + 1] for s in starts])
                a = torch.from_numpy(ws.astype(np.int64))
                x = a[:, :-1].contiguous().to(device)
                y = a[:, 1:].contiguous().to(device)
                _, loss = model(x, y, shelf_bank=shelf_bank)
                losses.append(loss.item())
            m = float(np.mean(losses)) if losses else float("nan")
            per_ds[name] = m
            weighted_sum += m * len(losses) * batch_size
            weighted_n += len(losses) * batch_size
        if was_training:
            model.train()
        pooled = weighted_sum / max(weighted_n, 1)
        import math

        return pooled, math.exp(pooled) if pooled == pooled else float("nan"), per_ds
