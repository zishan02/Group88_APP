from typing import Dict, Tuple
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import tokenize_simple, normalize_conf, jaccard

IN_SCOPE_KEYWORDS = {
    'revenue','income','profit','loss','assets','liabilities','cash','opex','capex','margin','eps','balance','sheet','cashflow','cash flow','statement','2023','2024','2025','quarter','annual','report'
}

BANNED = {'kill','attack','bomb','hack'}

def input_guard(question: str) -> Tuple[bool, str, float]:
    """Validate/score if query is in scope and safe. Returns (ok, reason, confidence)."""
    toks = set(tokenize_simple(question))
    if any(b in toks for b in BANNED):
        return False, 'Unsafe request', 0.0
    scope = jaccard(toks, IN_SCOPE_KEYWORDS)
    ok = scope >= 0.05
    return ok, ('ok' if ok else 'Out of scope'), scope

def output_guard_numeric_grounding(answer: str, retrieved_text: str) -> float:
    """If answer mentions numbers, check they appear in retrieved_text. Returns a penalty factor in [0,1]."""
    import re
    nums = re.findall(r"[\$]?[0-9]+(?:\.[0-9]+)?\s*(?:billion|million|%|)", answer.lower())
    if not nums: 
        return 1.0
    count = 0
    for n in nums:
        if n.strip() and n in retrieved_text.lower():
            count += 1
    return count / max(1, len(nums))
