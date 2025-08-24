import re, time, json, math, os
from typing import List, Dict, Any
import numpy as np

SAFE_STOPWORDS = set(['the','is','a','an','of','and','to','in','for','on','at','by','with'])

def tokenize_simple(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9$%.]+", text.lower())

def normalize_conf(score: float) -> float:
    # Clamp to [0,1]
    return float(max(0.0, min(1.0, score)))

def timer():
    start = time.time()
    def end():
        return time.time() - start
    return end

def harmonic_mean(a: float, b: float, eps: float=1e-9) -> float:
    return 2 * a * b / (a + b + eps)

def jaccard(a: set, b: set) -> float:
    if not a and not b: return 0.0
    return len(a & b) / max(1, len(a | b))
