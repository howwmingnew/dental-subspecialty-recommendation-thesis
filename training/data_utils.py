"""Shared data utilities for (K+1)-way OOS training pipeline."""
import json
import random
import re
import statistics
from pathlib import Path
from typing import List, Dict, Tuple


def load_jsonl(filepath) -> List[Dict]:
    """Load a JSONL file into a list of dicts."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


_LABEL_REGEX = re.compile(r"科別[:：]\s*(.+)")


def extract_label(text: str) -> str:
    """Extract the label after '科別：' prefix; if absent, return the trimmed text."""
    m = _LABEL_REGEX.search(text)
    return m.group(1).strip() if m else text.strip()


def split_other_data(
    data: List[Dict], val_size: int = 26, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Deterministically split OTHER data into (train, val) using fixed seed."""
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    val_idx = set(indices[:val_size])
    train = [data[i] for i in indices[val_size:]]
    val = [data[i] for i in indices[:val_size]]
    return train, val


def length_stats(data: List[Dict], key: str = "input") -> Dict[str, float]:
    """Compute length statistics of a field across the dataset."""
    lens = [len(d[key]) for d in data]
    return {
        "n": len(lens),
        "mean": statistics.mean(lens),
        "std": statistics.stdev(lens) if len(lens) > 1 else 0.0,
        "min": min(lens),
        "max": max(lens),
    }
