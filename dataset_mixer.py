"""
dataset_mixer.py - Streaming Multi-Dataset Parquet Mixer with Consumption Ledger
================================================================================
Adapted from BetterAttention folder.py for DyadicShelf LM (DyadicPush V2).

Features:
- Stream multi-dataset Parquet files without loading whole datasets into RAM.
- Temperature-adjusted weighted mixing: p_i ~ w_i^(1/T).
- Exact 4-stage ledger state machine: read -> consumed -> applied -> committed.
- Reconciles completed file logs with checkpoints across restarts.
- Auto-drops exhausted datasets and renormalizes sampling probabilities.
- Windows path-safe spec parsing (handles drive letters correctly).
"""

import glob
import json
import math
import os
import random
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

MIX_LOOKAHEAD = 8
LOG_VERSION = 1


def parse_dataset_specs(
    specs: List[str], temperature: float = 1.0, check_dirs: bool = True
) -> List[Tuple[str, str, float]]:
    """
    Parse NAME=PATH[:WEIGHT] specs -> [(name, path, weight)].
    The weight is split off with rsplit(':', 1) only if numeric, so Windows
    drive-letter paths (C:\\data\\x) parse correctly.
    """
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"--mix_temperature must be > 0 (got {temperature})")
    out, seen = [], set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"bad dataset spec '{spec}' (expected NAME=PATH[:WEIGHT])")
        name, rest = spec.split("=", 1)
        name, rest = name.strip(), rest.strip()
        if not name or not rest:
            raise ValueError(f"bad dataset spec '{spec}' (empty name or path)")
        path, weight = rest, 1.0
        if ":" in rest:
            head, tail = rest.rsplit(":", 1)
            try:
                w = float(tail)
            except ValueError:
                w = None
            if w is not None:
                path, weight = head, w
        if not path:
            raise ValueError(f"bad dataset spec '{spec}' (empty path)")
        if not (math.isfinite(weight) and weight > 0):
            raise ValueError(f"dataset '{name}': weight must be a finite number > 0 (got {weight})")
        if name in seen:
            raise ValueError(f"duplicate dataset name '{name}'")
        if check_dirs and not os.path.isdir(path):
            raise ValueError(f"dataset '{name}': directory not found: {path}")
        seen.add(name)
        out.append((name, path, weight))
    if not out:
        raise ValueError("no datasets given")
    return out


def parse_text_columns(arg: str) -> Tuple[str, Dict[str, str]]:
    """'col' -> (col, {}); 'a=c1,b=c2' -> ('text', {'a': 'c1', 'b': 'c2'})."""
    if not arg or "=" not in arg:
        return (arg.strip() if arg else "text") or "text", {}
    col_map = {}
    for item in arg.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"bad --text_column item '{item}' (expected name=col)")
        n, c = item.split("=", 1)
        col_map[n.strip()] = c.strip()
    return "text", col_map


def mix_probs(weights: List[float], temperature: float) -> np.ndarray:
    """Normalized sampling probabilities: w^(1/T) / sum."""
    p = np.array([w ** (1.0 / temperature) for w in weights], dtype=np.float64)
    return p / p.sum()


def file_key(path: str) -> Optional[Tuple[str, int, int]]:
    """Identity of a file version: (normalized abs path, size, mtime_ns); None if unreadable."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.normcase(os.path.abspath(path)), int(st.st_size), int(st.st_mtime_ns))


class Ledger:
    """
    Per-file state machine: read -> consumed -> applied -> committed.
    read      : first chunk of the file entered the mixer
    consumed  : last window of the file was emitted to a (not yet applied) micro-batch
    applied   : the optimizer step containing that window completed
    committed : a checkpoint holding that step (and the log) was written
    """

    def __init__(self, entries=()):
        self.completed: Dict[Tuple[str, int, int], dict] = {}
        for e in entries:
            self.completed[(e["path"], e["size"], e["mtime_ns"])] = dict(e)
        self.consumed: Dict[Tuple[str, int, int], dict] = {}
        self.applied: Dict[Tuple[str, int, int], dict] = {}
        self.read: Set[Tuple[str, int, int]] = set()
        self.failed: Set[Tuple[str, int, int]] = set()

    def is_done(self, key: Tuple[str, int, int]) -> bool:
        return key in self.completed

    def consume(self, key: Tuple[str, int, int], dataset: str, tokens: int):
        self.consumed[key] = {
            "path": key[0],
            "size": key[1],
            "mtime_ns": key[2],
            "dataset": dataset,
            "tokens": int(tokens),
        }

    def apply(self):
        for key in self.consumed:
            for store in (self.completed, self.applied):
                for old in [k for k in store if k[0] == key[0] and k != key]:
                    del store[old]
        self.applied.update(self.consumed)
        self.consumed.clear()

    def discard_unapplied(self) -> int:
        n = len(self.consumed)
        self.consumed.clear()
        return n

    def snapshot(self) -> List[dict]:
        return list(self.completed.values()) + list(self.applied.values())

    def commit(self):
        self.completed.update(self.applied)
        self.applied.clear()

    def done_count(self, dataset: str) -> int:
        return sum(1 for e in self.snapshot() if e["dataset"] == dataset)


def _valid_entry(e) -> bool:
    return (
        isinstance(e, dict)
        and isinstance(e.get("path"), str)
        and isinstance(e.get("size"), int)
        and isinstance(e.get("mtime_ns"), int)
        and isinstance(e.get("dataset"), str)
        and isinstance(e.get("tokens"), int)
    )


def load_completed_log(path: str) -> Optional[Tuple[int, List[dict]]]:
    """-> (committed_step, entries) or None (missing/corrupt; corrupt file is renamed *.corrupt)."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if (
            not isinstance(obj, dict)
            or obj.get("version") != LOG_VERSION
            or not isinstance(obj.get("committed_step"), int)
            or not isinstance(obj.get("files"), list)
            or not all(_valid_entry(e) for e in obj["files"])
        ):
            raise ValueError("schema mismatch")
        return obj["committed_step"], obj["files"]
    except (OSError, ValueError) as e:
        print(f"[!] Completed-files log '{path}' is unreadable ({e}); treating as empty.")
        try:
            os.replace(path, path + ".corrupt")
            print(f"    (moved to '{path}.corrupt')")
        except OSError:
            pass
        return None


def write_completed_log(path: str, entries: List[dict], step: int):
    """Atomic write (tmp + fsync + os.replace)."""
    obj = {
        "version": LOG_VERSION,
        "committed_step": int(step),
        "files": sorted((dict(e) for e in entries), key=lambda e: e["path"]),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_positions_log(path: str) -> Optional[Tuple[int, Dict[str, dict]]]:
    """
    Read the granular parquet file positions log.
    Returns (committed_step, positions_dict) or None if absent/corrupt.
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict) or "committed_step" not in obj or "positions" not in obj:
            raise ValueError("schema mismatch")
        return obj["committed_step"], obj["positions"]
    except Exception as e:
        print(f"[!] Parquet positions log '{path}' is unreadable ({e}); treating as empty.")
        return None


def write_positions_log(path: str, positions: Dict[str, dict], step: int):
    """Atomic write (tmp + fsync + os.replace) of parquet positions log."""
    obj = {
        "version": LOG_VERSION,
        "committed_step": int(step),
        "positions": {k: dict(v) for k, v in positions.items()},
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def reconcile_positions(args, ckpt: Optional[dict], pos_log_path: str) -> Dict[str, dict]:
    """
    Decide the parquet file positions at startup. Checkpoint is authoritative;
    the log mirrors it. Returns a dict {dataset_name: position_dict}.
    """
    if getattr(args, "reset_completed", False):
        return {}
    pos_log = load_positions_log(pos_log_path)
    if ckpt is None:
        return {}
    ck_step = int(ckpt.get("step", ckpt.get("global_step", 0)))
    ck_pos = ckpt.get("parquet_positions")
    if isinstance(ck_pos, dict):
        if pos_log is None or pos_log[0] != ck_step:
            write_positions_log(pos_log_path, ck_pos, ck_step)
        return dict(ck_pos)
    if pos_log is not None and pos_log[0] == ck_step:
        print(f"[*] Checkpoint has no embedded positions; using log '{pos_log_path}' (step {ck_step}).")
        return dict(pos_log[1])
    return {}


def reconcile_completed(args, ckpt: Optional[dict], log_path: str) -> List[dict]:
    """
    Decide the completed-files list at startup. Checkpoint is authoritative;
    the log mirrors it (and is repaired from it). Returns a list of entries.
    """
    if getattr(args, "reset_completed", False):
        print("[*] --reset_completed: ignoring completed-files list (rewritten at next save).")
        return []
    log = load_completed_log(log_path)
    if ckpt is None:
        if log is not None:
            print(
                f"[!] Stale completed-files log '{log_path}' ignored: no checkpoint to resume from "
                "(it will be overwritten at the first save)."
            )
        return []
    ck_step = int(ckpt.get("step", ckpt.get("global_step", 0)))
    ck_files = ckpt.get("completed_files")
    if isinstance(ck_files, list) and all(_valid_entry(e) for e in ck_files):
        ck_keys = {(e["path"], e["size"], e["mtime_ns"]) for e in ck_files}
        log_keys = {(e["path"], e["size"], e["mtime_ns"]) for e in log[1]} if log else None
        if log is None or log[0] != ck_step or log_keys != ck_keys:
            print(
                f"[!] Completed-files log disagrees with checkpoint (step {ck_step}); "
                f"repairing log from checkpoint ({len(ck_files)} files)."
            )
            write_completed_log(log_path, ck_files, ck_step)
        return list(ck_files)
    if log is not None and log[0] == ck_step:
        print(f"[*] Checkpoint has no embedded file list; using log '{log_path}' (step {ck_step}).")
        return list(log[1])
    if log is not None:
        print(f"[!] Log step {log[0]} != checkpoint step {ck_step} and checkpoint has no file list; log ignored.")
    return []


class _Chunk:
    __slots__ = ("dataset", "key", "arr", "last", "file_tokens", "pos")

    def __init__(self, dataset: str, key: Tuple[str, int, int], arr: np.ndarray, last: bool, file_tokens: int, pos: Tuple[int, int]):
        self.dataset = dataset
        self.key = key
        self.arr = arr
        self.last = last
        self.file_tokens = file_tokens
        self.pos = pos  # (row_index, token_index_in_row) at end of chunk


def iter_file_chunks(path: str, column: str, enc, chunk_len: int, start_row: int = 0, start_tok: int = 0):
    """
    Stream one parquet file -> (uint16/uint32 array, is_last, (next_row, next_tok)).
    Supports fast seeking to (start_row, start_tok) without decoding earlier rows.
    Chunks never span files; the final chunk is held back to be flagged last.
    Documents are separated by enc.eot_token.
    """
    import pyarrow.parquet as pq

    eot = getattr(enc, "eot_token", 0)
    dtype = np.uint32 if getattr(enc, "vocab_size", 0) > 65535 else np.uint16
    pf = pq.ParquetFile(path)
    try:
        names = pf.schema_arrow.names
        if column not in names:
            raise KeyError(f"column '{column}' not found (available: {names})")

        start_rg = 0
        cur_row = 0
        if start_row > 0:
            cum = 0
            for i in range(pf.num_row_groups):
                rg_rows = pf.metadata.row_group(i).num_rows
                if cum + rg_rows > start_row:
                    start_rg = i
                    cur_row = cum
                    break
                cum += rg_rows
            else:
                cur_row = cum

        buf_list = []
        row_spans = []  # [[row_idx, start_tok_in_row, num_tokens]]
        held = None

        if cur_row < pf.metadata.num_rows:
            batch_iter = pf.iter_batches(
                batch_size=500,
                row_groups=range(start_rg, pf.num_row_groups),
                columns=[column],
            )
            for batch in batch_iter:
                batch_len = len(batch)
                if cur_row + batch_len <= start_row:
                    cur_row += batch_len
                    continue
                slice_offset = 0
                if cur_row < start_row:
                    slice_offset = start_row - cur_row
                    cur_row = start_row

                pylist = batch.column(0).to_pylist()
                for idx in range(slice_offset, batch_len):
                    text = pylist[idx]
                    this_row = cur_row
                    cur_row += 1
                    if text is None:
                        continue
                    if hasattr(enc, "encode_ordinary"):
                        encoded = enc.encode_ordinary(str(text))
                    else:
                        encoded = enc.encode(str(text))
                    ids = np.asarray(encoded + [eot], dtype=dtype)
                    if this_row == start_row and start_tok > 0:
                        if start_tok < len(ids):
                            ids = ids[start_tok:]
                            row_spans.append([this_row, start_tok, len(ids)])
                            buf_list.append(ids)
                    else:
                        row_spans.append([this_row, 0, len(ids)])
                        buf_list.append(ids)

                    buf_total = sum(len(b) for b in buf_list)
                    while buf_total >= chunk_len:
                        full_buf = np.concatenate(buf_list)
                        arr = full_buf[:chunk_len].copy()
                        rem = full_buf[chunk_len:]
                        buf_list = [rem] if len(rem) > 0 else []
                        buf_total = len(rem)

                        needed = chunk_len
                        while row_spans and needed > 0:
                            r = row_spans[0]
                            if r[2] <= needed:
                                needed -= r[2]
                                row_spans.pop(0)
                            else:
                                r[1] += needed
                                r[2] -= needed
                                needed = 0

                        if row_spans:
                            next_pos = (row_spans[0][0], row_spans[0][1])
                        else:
                            next_pos = (cur_row, 0)

                        if held is not None:
                            yield held[0], False, held[1]
                        held = (arr, next_pos)

        if buf_list and sum(len(b) for b in buf_list) > 0:
            final_arr = np.concatenate(buf_list)
            next_pos = (cur_row, 0)
            if held is not None:
                yield held[0], False, held[1]
            held = (final_arr, next_pos)

        if held is not None:
            yield held[0], True, held[1]
    finally:
        close = getattr(pf, "close", None)
        if close:
            close()


class DatasetMixer:
    """
    Weighted multi-dataset chunk mixer with an exact consumption ledger.
    prob_i = w_i^(1/T) / sum_j w_j^(1/T) over datasets that still have data.
    """

    def __init__(
        self,
        specs: List[Tuple[str, str, float]],
        enc,
        seq_len: int,
        mix_chunk: int,
        temperature: float,
        default_col: str,
        col_map: Dict[str, str],
        ledger: Ledger,
        seed: int = 1337,
        lookahead: int = MIX_LOOKAHEAD,
        positions: Optional[Dict[str, dict]] = None,
    ):
        self.enc = enc
        self.seq_len = seq_len
        self.ledger = ledger
        self.chunk_len = max(1, mix_chunk // seq_len) * seq_len + 1
        self.temperature = temperature
        self.lookahead = lookahead
        self.rng = np.random.default_rng(seed)
        self.weights, self.queues, self.files, self.gens, self.cur = {}, {}, {}, {}, {}
        self.cols, self.files_total, self.files_skipped = {}, {}, {}
        self.tokens_sampled, self.chunks_sampled, self.batches_sampled = {}, {}, {}
        self.active, self.dropped = [], []
        self._cur = None
        self.positions: Dict[str, dict] = dict(positions) if positions else {}
        self._committed_positions: Dict[str, dict] = dict(self.positions)

        shuf = random.Random(seed)
        for name, path, w in specs:
            self.weights[name] = w
            self.cols[name] = col_map.get(name, default_col)
            self.tokens_sampled[name] = self.chunks_sampled[name] = self.batches_sampled[name] = 0
            found = sorted(glob.glob(os.path.join(glob.escape(path), "**", "*.parquet"), recursive=True))
            shuf.shuffle(found)
            todo, skipped = deque(), 0
            for fp in found:
                key = file_key(fp)
                if key is None:
                    print(f"[!] {name}: cannot stat '{fp}', skipped.")
                elif ledger.is_done(key):
                    skipped += 1
                else:
                    todo.append((fp, key))

            # If there is a saved resume position for this dataset, ensure that file is at the front of todo
            if name in self.positions:
                pos_info = self.positions[name]
                target_path = pos_info.get("path")
                if target_path:
                    norm_target = os.path.normcase(os.path.abspath(target_path))
                    found_idx = None
                    for idx, (fp, k) in enumerate(todo):
                        if os.path.normcase(os.path.abspath(fp)) == norm_target:
                            found_idx = idx
                            break
                    if found_idx is not None:
                        item = todo[found_idx]
                        del todo[found_idx]
                        todo.appendleft(item)
                        print(
                            f"[*] Dataset '{name}': resuming in-progress file '{os.path.basename(target_path)}' "
                            f"at row {pos_info.get('row', 0):,}, tok {pos_info.get('tok', 0):,}."
                        )
                    else:
                        # File was already completed or no longer in todo
                        del self.positions[name]

            self.files_total[name], self.files_skipped[name] = len(found), skipped
            if not todo:
                why = (
                    "no parquet files found"
                    if not found
                    else f"all {len(found)} files already completed"
                )
                print(f"[*] Dataset '{name}' dropped: {why}.")
                self.dropped.append(name)
                continue
            if skipped:
                print(f"[*] Dataset '{name}': skipping {skipped} completed file(s); {len(todo)} to train.")
            self.files[name], self.queues[name] = todo, deque()
            self.gens[name], self.cur[name] = None, None
            self.active.append(name)
        self.target = (
            dict(zip(self.active, mix_probs([self.weights[n] for n in self.active], temperature)))
            if self.active
            else {}
        )

    def _fill(self, ds: str):
        q = self.queues[ds]
        while len(q) < self.lookahead:
            if self.gens[ds] is None:
                if not self.files[ds]:
                    return
                path, key = self.files[ds].popleft()
                start_row, start_tok = 0, 0
                if ds in self.positions:
                    norm_pos_path = os.path.normcase(os.path.abspath(self.positions[ds].get("path", "")))
                    if norm_pos_path == os.path.normcase(os.path.abspath(path)):
                        start_row = int(self.positions[ds].get("row", 0))
                        start_tok = int(self.positions[ds].get("tok", 0))
                self.cur[ds] = {
                    "path": path,
                    "key": key,
                    "tokens": 0,
                    "any": False,
                    "start_row": start_row,
                    "start_tok": start_tok,
                }
                self.gens[ds] = iter_file_chunks(
                    path,
                    self.cols[ds],
                    self.enc,
                    self.chunk_len,
                    start_row=start_row,
                    start_tok=start_tok,
                )
            info = self.cur[ds]
            try:
                arr, last, pos = next(self.gens[ds])
            except StopIteration:
                self.gens[ds] = None
                if not info["any"]:
                    print(f"[!] {ds}: '{info['path']}' has no text; marked complete (0 tokens).")
                    self.ledger.consume(info["key"], ds, 0)
                continue
            except Exception as e:
                print(f"[!] {ds}: skipping '{info['path']}': {type(e).__name__}: {e}")
                self.ledger.failed.add(info["key"])
                self.gens[ds] = None
                continue
            if not info["any"]:
                self.ledger.read.add(info["key"])
            info["any"] = True
            info["tokens"] += len(arr)
            q.append(_Chunk(ds, info["key"], arr, last, info["tokens"] if last else 0, pos))
            if last:
                self.gens[ds] = None

    def _active_with_data(self) -> List[str]:
        for ds in list(self.active):
            self._fill(ds)
            if not self.queues[ds]:
                print(f"[*] Dataset '{ds}' exhausted; dropping it and renormalizing mixing probabilities.")
                self.active.remove(ds)
                self.dropped.append(ds)
        return self.active

    def _next_chunk(self) -> Optional[_Chunk]:
        names = self._active_with_data()
        if not names:
            return None
        probs = mix_probs([self.weights[n] for n in names], self.temperature)
        ds = names[int(self.rng.choice(len(names), p=probs))]
        ch = self.queues[ds].popleft()
        self.tokens_sampled[ds] += len(ch.arr)
        self.chunks_sampled[ds] += 1
        return ch

    def _finish(self, ch: _Chunk):
        self._cur = None
        if ch.last:
            self.ledger.consume(ch.key, ch.dataset, ch.file_tokens)
            if ch.dataset in self.positions:
                del self.positions[ch.dataset]
        else:
            self.positions[ch.dataset] = {
                "path": ch.key[0],
                "size": ch.key[1],
                "mtime_ns": ch.key[2],
                "row": ch.pos[0],
                "tok": ch.pos[1],
            }

    def commit_positions(self):
        """Mark current positions as committed (aligned with optimizer step)."""
        self._committed_positions = {k: dict(v) for k, v in self.positions.items()}

    def get_positions(self) -> Dict[str, dict]:
        """Return committed positions matching the last applied optimizer step."""
        return {k: dict(v) for k, v in self._committed_positions.items()}

    def next_window(self, seq_len: Optional[int] = None) -> Optional[Tuple[np.ndarray, str]]:
        """-> (array of seq_len+1 tokens, dataset) or None when all data is consumed."""
        L = self.seq_len if seq_len is None else int(seq_len)
        while True:
            if self._cur is not None:
                ch, off = self._cur
                if off + L + 1 <= len(ch.arr):
                    w = ch.arr[off : off + L + 1]
                    off += L
                    self._cur = (ch, off)
                    if off + L + 1 > len(ch.arr):
                        self._finish(ch)
                    return w, ch.dataset
                self._finish(ch)
            ch = self._next_chunk()
            if ch is None:
                return None
            self._cur = (ch, 0)

    def get_batch(self, batch_size: int, device: str, seq_len: Optional[int] = None) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """-> (x, y) int64 tensors of shape [B, seq_len], or None if exhausted."""
        ws = []
        for _ in range(batch_size):
            r = self.next_window(seq_len)
            if r is None:
                break
            ws.append(r[0])
            self.batches_sampled[r[1]] += 1
        if not ws:
            return None
        a = torch.from_numpy(np.stack(ws).astype(np.int64))
        return a[:, :-1].contiguous().to(device), a[:, 1:].contiguous().to(device)

    def stats_state(self) -> dict:
        return {
            "tokens_sampled": dict(self.tokens_sampled),
            "chunks_sampled": dict(self.chunks_sampled),
            "batches_sampled": dict(self.batches_sampled),
        }

    def load_stats(self, st: Optional[dict]):
        if not isinstance(st, dict):
            return
        for k in ("tokens_sampled", "chunks_sampled", "batches_sampled"):
            for n, v in (st.get(k) or {}).items():
                if n in getattr(self, k) and isinstance(v, int):
                    getattr(self, k)[n] += v


def print_mix_stats(mixer: DatasetMixer, ledger: Ledger, step: int):
    tot = max(1, sum(mixer.tokens_sampled.values()))
    print(f"\n[Mixer stats @ step {step}] (target = normalized w^(1/T) over datasets present at start)")
    print(f"  {'dataset':<14}{'files done':>12}{'tokens':>14}{'share%':>9}{'target%':>9}{'drift':>8}{'windows':>10}")
    for n in mixer.weights:
        share = 100.0 * mixer.tokens_sampled[n] / tot
        tgt = 100.0 * mixer.target.get(n, 0.0)
        print(
            f"  {n:<14}{ledger.done_count(n):>6}/{mixer.files_total[n]:<5}{mixer.tokens_sampled[n]:>14,}"
            f"{share:>9.1f}{tgt:>9.1f}{share - tgt:>+8.1f}{mixer.batches_sampled[n]:>10,}"
        )
    print(f"  failed files: {len(ledger.failed)} | active datasets: {', '.join(mixer.active) or '-'}")
    # Recycling guard: the mixer itself is single-pass, so sampled > unique can
    # only happen when resume cycles re-stream files whose completion postdates
    # the resume checkpoint's ledger snapshot (or after --reset_completed).
    uniq = sum(e.get("tokens", 0) for e in ledger.snapshot())
    if uniq > 0 and tot > uniq * 1.05:
        print(
            f"  [!] RECYCLING WARNING: {tot:,} tokens sampled vs {uniq:,} unique completed-token capacity "
            f"({tot / uniq:.2f}x). Tokens are being re-consumed across resume cycles; "
            f"effective epochs > 1 cause memorization. Consider a fresh run with a clean ledger "
            f"or more streaming data."
        )
    print()
