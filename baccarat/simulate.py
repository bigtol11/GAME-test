"""검증용 데이터 생성기.

- 순수 무작위(이론 확률) 세트 생성 -> 분석 도구가 "편향 없음"을 제대로 내놓는지 확인
- 일부 패턴 뒤에 일부러 편향을 심은 세트 생성 -> 분석 도구가 실제 편향을 잡아내는지 확인
"""
from __future__ import annotations

import numpy as np

SYMS = "BPT"
THEORY = np.array([0.458597, 0.446247, 0.095156])  # 8덱 이론 확률 B, P, T


def gen_sets(n_sets: int, seed: int = 0, bias: dict[str, tuple[float, float, float]] | None = None,
             bias_fn=None) -> list[str]:
    """bias: {'PPP': (pB, pP, pT)} 처럼 직전 패턴이 일치하면 해당 확률로 다음 결과를 뽑는다.
    bias_fn: 지금까지의 세트(seq) -> (pB, pP, pT) 또는 None. 본매 모양처럼 복잡한 편향을 심을 때 쓴다."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sets):
        n = int(rng.integers(60, 68))
        seq = ""
        for _ in range(n):
            p = THEORY
            if bias_fn:
                r = bias_fn(seq)
                if r is not None:
                    p = np.array(r)
            if bias and p is THEORY:
                for pat, probs in bias.items():
                    if seq.endswith(pat):
                        p = np.array(probs)
                        break
            seq += SYMS[int(rng.choice(3, p=p))]
        out.append(seq)
    return out


def write_sets_csv(sets: list[str], path: str) -> None:
    import csv
    import hashlib
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source"])
        for s in sets:
            w.writerow([hashlib.sha1(s.encode()).hexdigest()[:12], len(s), s, "sim"])
