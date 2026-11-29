"""바카라 결과 데이터 통계 분석.

핵심 질문
  Q1. 전체 P/B/T 비율이 이론값(8덱)과 다른가?
  Q2. 판 위치/연속성/직전 결과 의존성 등 '순수 무작위'에서 벗어난 구조가 있는가?
  Q3. 같은 패턴의 재현 정도가 무작위 시뮬레이션과 다른가(조작·변수 탐지)?
  Q4. 과거에서 찾은 패턴이 새 데이터에서도 재현되는가(학습/검증 분리, 다중비교 보정)?
  Q5. 패턴 기반 베팅을 과거에 적용했다면 손익은?
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

SYMS = "BPT"
IDX = {s: i for i, s in enumerate(SYMS)}
THEORY = np.array([0.458597, 0.446247, 0.095156])
BANKER_PAYOUT = 0.95  # 수수료 5% 공제


# ---------------------------------------------------------------- 로딩
def load_sets(path: str | Path, only_complete: bool = False) -> list[str]:
    """sets.csv 에서 세트 시퀀스를 읽는다. only_complete=True 면 complete 열이 0 인(도중에 끝난) 세트를 뺀다."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r["sequence"] for r in csv.DictReader(f)
                if r["sequence"] and not (only_complete and (r.get("complete") or "1").strip() == "0")]


def encode(seq: str) -> np.ndarray:
    return np.array([IDX[c] for c in seq], dtype=np.int8)


# ---------------------------------------------------------------- 도우미
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- Q1
def base_rates(sets: list[str]) -> dict:
    counts = np.zeros(3, dtype=int)
    for s in sets:
        for c in s:
            counts[IDX[c]] += 1
    n = int(counts.sum())
    chi, p = stats.chisquare(counts, THEORY * n)
    return {
        "n_hands": n,
        "n_sets": len(sets),
        "counts": dict(zip(SYMS, counts.tolist())),
        "rates": dict(zip(SYMS, (counts / n).round(4).tolist())),
        "theory": dict(zip(SYMS, THEORY.round(4).tolist())),
        "ci95": {s: tuple(round(x, 4) for x in wilson(int(counts[i]), n)) for i, s in enumerate(SYMS)},
        "chi2": float(chi),
        "p": float(p),
    }


# ---------------------------------------------------------------- Q2
def set_lengths(sets: list[str]) -> dict:
    ls = np.array([len(s) for s in sets])
    return {"min": int(ls.min()), "max": int(ls.max()), "mean": float(ls.mean()),
            "out_of_60_67": int(((ls < 60) | (ls > 67)).sum())}


def position_test(sets: list[str], bucket: int = 10) -> dict:
    nb = 70 // bucket
    table = np.zeros((nb, 3))
    for s in sets:
        for i, c in enumerate(s):
            table[min(i // bucket, nb - 1), IDX[c]] += 1
    table = table[table.sum(axis=1) > 0]
    chi, p, dof, _ = stats.chi2_contingency(table)
    return {"bucket": bucket, "chi2": float(chi), "p": float(p), "dof": int(dof),
            "rates_by_bucket": (table / table.sum(axis=1, keepdims=True)).round(3).tolist()}


def runs_test(sets: list[str]) -> dict:
    """P/B 만 남긴 시퀀스에서 연속(런) 수가 무작위 기대값과 다른가(세트별 합산)."""
    zs_num = 0.0
    var_sum = 0.0
    for s in sets:
        x = [c for c in s if c != "T"]
        n = len(x)
        n1 = x.count("B")
        n2 = n - n1
        if n1 == 0 or n2 == 0 or n < 10:
            continue
        runs = 1 + sum(1 for i in range(1, n) if x[i] != x[i - 1])
        mu = 2 * n1 * n2 / n + 1
        var = (mu - 1) * (mu - 2) / (n - 1)
        zs_num += runs - mu
        var_sum += var
    z = zs_num / math.sqrt(var_sum) if var_sum > 0 else 0.0
    return {"z": z, "p": float(2 * stats.norm.sf(abs(z)))}


def transition_test(sets: list[str]) -> dict:
    """직전 결과 -> 다음 결과 (3x3, 타이 포함)와 P/B만 본 2x2."""
    t3 = np.zeros((3, 3))
    t2 = np.zeros((2, 2))
    for s in sets:
        for a, b in zip(s, s[1:]):
            t3[IDX[a], IDX[b]] += 1
        x = [c for c in s if c != "T"]
        for a, b in zip(x, x[1:]):
            t2[IDX[a], IDX[b]] += 1
    chi3, p3, _, _ = stats.chi2_contingency(t3)
    chi2_, p2, _, _ = stats.chi2_contingency(t2)
    return {"p_3x3": float(p3), "p_2x2_PB_only": float(p2),
            "P(B|prevB,PBonly)": float(t2[0, 0] / t2[0].sum()),
            "P(B|prevP,PBonly)": float(t2[1, 0] / t2[1].sum())}


def tie_dispersion(sets: list[str]) -> dict:
    """세트별 타이 개수의 분산이 이항분포 기대보다 큰지(변수/조작 흔적)."""
    t = np.array([s.count("T") for s in sets], dtype=float)
    n = np.array([len(s) for s in sets], dtype=float)
    exp = n * THEORY[2]
    var = n * THEORY[2] * (1 - THEORY[2])
    chi = float(((t - exp) ** 2 / var).sum())
    p = float(stats.chi2.sf(chi, len(sets)))
    return {"chi2": chi, "dof": len(sets), "p_two_sided": float(2 * min(p, 1 - p))}


# ---------------------------------------------------------------- Q3 패턴 재현
def _windows(arrs: list[np.ndarray], k: int):
    """(패턴코드 배열, 다음결과 배열) 반환. 같은 세트 안에서만 만든다."""
    codes, nxt = [], []
    w = 3 ** np.arange(k)[::-1]
    for a in arrs:
        if len(a) <= k:
            continue
        win = np.lib.stride_tricks.sliding_window_view(a[:-1], k)
        codes.append(win.astype(np.int64) @ w)
        nxt.append(a[k:])
    if not codes:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int8)
    return np.concatenate(codes), np.concatenate(nxt)


def _collisions(codes: np.ndarray, k: int) -> float:
    c = np.bincount(codes, minlength=3 ** k).astype(np.float64)
    return float((c * (c - 1) / 2).sum())


def pattern_recurrence(sets: list[str], k: int = 5, sims: int = 200, seed: int = 0) -> dict:
    """같은 패턴이 겹치는 정도(충돌 수)를 무작위 시뮬레이션과 비교."""
    rng = np.random.default_rng(seed)
    arrs = [encode(s) for s in sets]
    obs = _collisions(_windows(arrs, k)[0], k)
    sim = np.empty(sims)
    for i in range(sims):
        fake = [rng.choice(3, size=len(a), p=THEORY).astype(np.int8) for a in arrs]
        sim[i] = _collisions(_windows(fake, k)[0], k)
    mu, sd = sim.mean(), sim.std(ddof=1)
    z = (obs - mu) / sd if sd > 0 else 0.0
    return {"k": k, "observed": obs, "sim_mean": float(mu), "sim_sd": float(sd),
            "z": float(z), "p_two_sided": float(2 * stats.norm.sf(abs(z)))}


# ---------------------------------------------------------------- Q4 패턴별 다음 결과
def next_table(sets: list[str], k: int) -> dict[int, np.ndarray]:
    codes, nxt = _windows([encode(s) for s in sets], k)
    tab: dict[int, np.ndarray] = {}
    for c, n in zip(codes.tolist(), nxt.tolist()):
        tab.setdefault(c, np.zeros(3, dtype=int))[n] += 1
    return tab


def code_to_pattern(c: int, k: int) -> str:
    out = []
    for _ in range(k):
        out.append(SYMS[c % 3])
        c //= 3
    return "".join(reversed(out))


def pattern_to_code(p: str) -> int:
    c = 0
    for ch in p:
        c = c * 3 + IDX[ch]
    return c


def significant_patterns(train: list[str], k: int, min_n: int = 30, alpha: float = 0.05) -> list[dict]:
    tab = next_table(train, k)
    rows = []
    for code, cnt in tab.items():
        n = int(cnt.sum())
        if n < min_n:
            continue
        chi, p = stats.chisquare(cnt, THEORY * n)
        rows.append({"pattern": code_to_pattern(code, k), "n": n, "counts": cnt.tolist(),
                     "rates": (cnt / n).round(3).tolist(), "p": float(p)})
    if not rows:
        return []
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    rows.sort(key=lambda r: r["p"])
    return [r for r in rows if r["p_holm"] < alpha], rows  # type: ignore[return-value]


def holdout_validation(sets: list[str], k: int, test_frac: float = 0.3, min_n: int = 30) -> dict:
    cut = int(len(sets) * (1 - test_frac))
    train, test = sets[:cut], sets[cut:]
    sig, allrows = significant_patterns(train, k, min_n)  # type: ignore[misc]
    tt = next_table(test, k)
    replicated = []
    for r in sig:
        cnt = tt.get(pattern_to_code(r["pattern"]))
        if cnt is None or cnt.sum() < 10:
            continue
        n = int(cnt.sum())
        _, p = stats.chisquare(cnt, THEORY * n)
        replicated.append({"pattern": r["pattern"], "train_rates": r["rates"], "test_n": n,
                           "test_rates": (cnt / n).round(3).tolist(), "test_p": float(p)})
    return {"k": k, "train_sets": len(train), "test_sets": len(test),
            "patterns_tested": len(allrows), "significant_in_train": len(sig),
            "replicated_p<0.05": sum(1 for r in replicated if r["test_p"] < 0.05),
            "details": replicated[:20]}


# ---------------------------------------------------------------- Q5 백테스트
def backtest(sets: list[str], k: int = 4, test_frac: float = 0.3, min_n: int = 30) -> dict:
    cut = int(len(sets) * (1 - test_frac))
    train, test = sets[:cut], sets[cut:]
    tab = next_table(train, k)
    decide: dict[int, str] = {}
    for code, cnt in tab.items():
        n = cnt.sum()
        if n < min_n:
            continue
        pB, pP = cnt[0] / n, cnt[1] / n
        ev_b, ev_p = pB * BANKER_PAYOUT - pP, pP - pB
        if max(ev_b, ev_p) > 0:
            decide[code] = "B" if ev_b >= ev_p else "P"
    codes, nxt = _windows([encode(s) for s in test], k)
    res, base = [], []
    for c, n in zip(codes.tolist(), nxt.tolist()):
        # 항상 뱅커 기준선
        base.append(BANKER_PAYOUT if n == 0 else (-1.0 if n == 1 else 0.0))
        side = decide.get(c)
        if side is None:
            continue
        if n == 2:
            res.append(0.0)
        elif (side == "B") == (n == 0):
            res.append(BANKER_PAYOUT if side == "B" else 1.0)
        else:
            res.append(-1.0)
    res_a, base_a = np.array(res), np.array(base)

    def summ(a):
        if len(a) == 0:
            return {"bets": 0}
        se = a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan")
        return {"bets": len(a), "net_units": float(a.sum()), "mean_per_bet": float(a.mean()),
                "se": float(se), "ci95": (float(a.mean() - 1.96 * se), float(a.mean() + 1.96 * se))}
    return {"k": k, "strategy_patterns": len(decide), "pattern_strategy": summ(res_a),
            "always_banker": summ(base_a)}


# ---------------------------------------------------------------- 실시간 예측(확률 표시용)
def predict(history: str, train_sets: list[str], ks=(3, 4, 5, 6), min_n: int = 30) -> list[dict]:
    """현재 세트의 진행 기록 -> 각 k별 '같은 패턴 뒤 다음 결과' 분포와 근거.

    표본이 부족하거나 이론값과 유의한 차이가 없으면 verdict 에 그대로 표시한다.
    """
    out = []
    for k in ks:
        if len(history) < k:
            continue
        pat = history[-k:]
        cnt = next_table(train_sets, k).get(pattern_to_code(pat), np.zeros(3, dtype=int))
        n = int(cnt.sum())
        if n < min_n:
            out.append({"k": k, "pattern": pat, "n": n, "probs": THEORY.round(4).tolist(),
                        "verdict": "표본 부족: 이론 확률을 표시"})
            continue
        _, p = stats.chisquare(cnt, THEORY * n)
        ci = [tuple(round(x, 3) for x in wilson(int(cnt[i]), n)) for i in range(3)]
        out.append({"k": k, "pattern": pat, "n": n, "probs": (cnt / n).round(4).tolist(), "ci95": ci,
                    "p_vs_theory": float(p),
                    "verdict": "이론과 유의한 차이 없음" if p >= 0.05 else
                               "이론과 차이(단, 다중비교 보정 전: 우연일 가능성 큼)"})
    return out


def match_prefix(history: str, train_sets: list[str], length: int | None = None) -> list[tuple[int, str]]:
    """세트 앞 length판이 현재 세트의 앞 length판과 완전히 같은 과거 세트 목록 [(번호, 세트)].

    length=None 이면 지금까지 진행한 전체 판(자동 모드)을 기준으로 한다.
    """
    L = len(history) if length is None else length
    if L <= 0 or len(history) < L:
        return []
    key = history[:L]
    return [(i, s) for i, s in enumerate(train_sets) if len(s) > L and s.startswith(key)]


def predict_prefix(history: str, train_sets: list[str], min_n: int = 30, start: int = 6,
                   length: int | None = None) -> dict:
    """세트 앞부분이 현재와 완전히 같은 과거 세트를 골라 그 다음 판(L+1번째) 분포를 계산.

    - start: 이 판 수 이전에는 관찰만 한다(기본 6).
    - length: 일치를 비교할 앞 판 수. 지정하면 앞 length판만, None이면 지금까지 전체.
      (length를 지정하면 history 길이가 length인 시점의 다음 판을 예측하는 것과 같다)
    - 매칭 세트가 여러 개면 합산, min_n 미만이면 이론 확률을 표시한다.
    """
    L = len(history) if length is None else length
    if len(history) < max(start, L):
        return {"mode": "prefix", "length": L, "verdict": f"관찰 중({max(start, L)}판부터 예측)"}
    cnt = np.zeros(3, dtype=int)
    hits = match_prefix(history, train_sets, L)
    for _, s_ in hits:
        cnt[IDX[s_[L]]] += 1
    matched = len(hits)
    out = {"mode": "prefix", "length": L, "matched_sets": matched, "counts": dict(zip(SYMS, cnt.tolist()))}
    if matched < min_n:
        out.update(probs=dict(zip(SYMS, THEORY.round(4).tolist())),
                   verdict=f"일치 세트 {matched}개 < {min_n}개: 표본 부족, 이론 확률 표시")
        return out
    _, p = stats.chisquare(cnt, THEORY * matched)
    out.update(probs=dict(zip(SYMS, (cnt / matched).round(4).tolist())),
               ci95={s_: tuple(round(x, 3) for x in wilson(int(cnt[i]), matched)) for i, s_ in enumerate(SYMS)},
               p_vs_theory=float(p),
               verdict="이론과 유의한 차이 없음" if p >= 0.05 else "이론과 차이(우연일 가능성 있음: 검증 필요)")
    return out


def prefix_vs_chance(sets: list[str], k: int = 6, sims: int = 200, seed: int = 0) -> dict:
    """세트 앞 k판이 같은 세트 쌍이 무작위 대비 얼마나 많은가(사전 정해진 순서/재사용 탐지).

    두 독립 세트의 앞 k판이 같을 확률은 (Σp²)^k 이므로 기대 쌍 수는 해석적으로 구한다.
    기대 쌍 수가 작으면(<30) 포아송 상측 확률(많이 겹치는 쪽)로, 크면 시뮬레이션 z로 판단한다.
    """
    from collections import Counter
    rng = np.random.default_rng(seed)

    def pairs(prefixes):
        return sum(v * (v - 1) // 2 for v in Counter(prefixes).values())
    n = len(sets)
    obs = int(pairs([s[:k] for s in sets]))
    lam = n * (n - 1) / 2 * float((THEORY ** 2).sum()) ** k
    out = {"k": k, "observed_pairs": obs, "expected_pairs": lam}
    if lam < 30:
        out.update(test="poisson(상측: 무작위보다 많이 겹치는가)", p_upper=float(stats.poisson.sf(obs - 1, lam)))
        out["p_two_sided"] = out["p_upper"]
        out["sim_mean"] = lam
        out["z"] = float("nan")
        return out
    sim = np.array([pairs(["".join(SYMS[i] for i in rng.choice(3, size=k, p=THEORY)) for _ in sets])
                    for _ in range(sims)], dtype=float)
    sd = sim.std(ddof=1)
    z = (obs - sim.mean()) / sd if sd > 0 else 0.0
    out.update(test="simulation z", sim_mean=float(sim.mean()), z=float(z),
               p_two_sided=float(2 * stats.norm.sf(abs(z))))
    return out


# ---------------------------------------------------------------- 리포트
def full_report(sets: list[str], ks=(3, 4, 5, 6, 7), sims: int = 100, prefix_lens=(6, 12), roads: bool = True) -> str:
    L: list[str] = []
    br = base_rates(sets)
    L += ["# 바카라 데이터 분석 리포트", "",
          f"- 세트 수: {br['n_sets']}, 총 판 수: {br['n_hands']}",
          f"- 세트 길이: {set_lengths(sets)}", "",
          "## Q1. 전체 비율 vs 이론값",
          f"- 관측: {br['rates']}  / 이론: {br['theory']}",
          f"- 95% 신뢰구간: {br['ci95']}",
          f"- 카이제곱 p = {br['p']:.4f}  ({'이론과 유의한 차이' if br['p'] < 0.05 else '유의한 차이 없음'})", ""]
    pt = position_test(sets)
    rt = runs_test(sets)
    tt = transition_test(sets)
    td = tie_dispersion(sets)
    L += ["## Q2. 무작위성 검정",
          f"- 판 위치별 분포 차이: p = {pt['p']:.4f}",
          f"- 연속(런) 검정: z = {rt['z']:.2f}, p = {rt['p']:.4f}",
          f"- 직전→다음 전이 검정: p(3x3) = {tt['p_3x3']:.4f}, p(P/B만) = {tt['p_2x2_PB_only']:.4f}",
          f"- 세트별 타이 개수 분산 검정: p = {td['p_two_sided']:.4f}", ""]
    L += ["## Q3. 같은 패턴 재현율 (무작위 시뮬레이션 대비)", "", "| k | 관측 충돌수 | 시뮬 평균 | z | p |", "|---|---|---|---|---|"]
    for k in ks:
        r = pattern_recurrence(sets, k, sims=sims)
        L.append(f"| {k} | {r['observed']:.0f} | {r['sim_mean']:.0f} | {r['z']:.2f} | {r['p_two_sided']:.4f} |")
    L += ["", "## Q3-b. 세트 앞부분 일치(같은 시작 패턴을 가진 세트 쌍) vs 무작위", ""]
    for k in prefix_lens:
        r = prefix_vs_chance(sets, k, sims=sims)
        zt = "" if r["z"] != r["z"] else f", z={r['z']:.2f}"
        L.append(f"- 앞 {k}판: 관측 {r['observed_pairs']}쌍, 무작위 기대 {r['expected_pairs']:.1f}쌍{zt}, "
                 f"p={r['p_two_sided']:.4f} ({r['test']})")
    L += ["", "## Q4. 학습/검증 분리: 학습 데이터의 유의 패턴이 새 데이터에서도 재현되는가", ""]
    for k in ks:
        h = holdout_validation(sets, k)
        L.append(f"- k={k}: 검정 패턴 {h['patterns_tested']}개 중 학습 유의(Holm) {h['significant_in_train']}개, "
                 f"검증에서 재현 {h['replicated_p<0.05']}개")
    L += ["", "## Q5. 패턴 기반 베팅 백테스트(검증 구간, 뱅커 수수료 5%)", "",
          "| k | 전략 베팅수 | 평균 손익/베팅 | 95% CI | 항상 뱅커 평균 |", "|---|---|---|---|---|"]
    for k in ks:
        b = backtest(sets, k)
        ps, ab = b["pattern_strategy"], b["always_banker"]
        if ps.get("bets", 0) > 1:
            L.append(f"| {k} | {ps['bets']} | {ps['mean_per_bet']:+.4f} | "
                     f"({ps['ci95'][0]:+.3f}, {ps['ci95'][1]:+.3f}) | {ab['mean_per_bet']:+.4f} |")
        else:
            L.append(f"| {k} | 0 | - | - | {ab.get('mean_per_bet', float('nan')):+.4f} |")
    L += ["", "> 해석 가이드: p<0.05 가 여러 개 보여도 검정 개수가 많으면 우연히 나옵니다. "
              "Q4(검증 재현)와 Q5(CI가 0을 넘는지)가 진짜 신호의 기준입니다."]
    if roads:
        from .roads import road_report_lines
        L += [""] + road_report_lines(sets)
    return "\n".join(L)


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.replace(" ", "").split(",") if x)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="sets.csv 분석 / 일치 세트 검색")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("report", help="분석 리포트 생성")
    r.add_argument("csv", nargs="?", default="data/sets.csv")
    r.add_argument("--out", default="data/report.md")
    r.add_argument("--sims", type=int, default=100)
    r.add_argument("--prefix-lens", default="6,12", help="세트 앞부분 일치 검정 판 수(쉼표). 예: 6,12,18")
    r.add_argument("--ks", default="3,4,5,6,7", help="직전 k판 패턴 길이(쉼표)")
    r.add_argument("--no-roads", action="store_true", help="본매 모양 검정과 베이즈 백테스트를 건너뜀(빠르게)")
    r.add_argument("--only-complete", action="store_true", help="도중에 끝난 미완결 세트(complete=0)는 제외하고 분석")

    m = sub.add_parser("match", help="현재 진행 기록과 앞부분이 일치하는 과거 세트 찾기·다음 판 확률")
    m.add_argument("history", help="현재 세트 진행 기록, 예: PBPTBTPPB")
    m.add_argument("--csv", default="data/sets.csv")
    m.add_argument("--length", type=int, default=None, help="일치를 비교할 앞 판 수(생략하면 지금까지 전체)")
    m.add_argument("--min-n", type=int, default=30, help="확률 표시에 필요한 최소 일치 세트 수")
    m.add_argument("--start", type=int, default=6, help="이 판 수부터 예측(그 전에는 관찰)")
    m.add_argument("--show", type=int, default=5, help="일치 세트 예시 출력 개수")

    a = ap.parse_args()
    if a.cmd == "match":
        sets = load_sets(a.csv)
        res = predict_prefix(a.history.upper(), sets, min_n=a.min_n, start=a.start, length=a.length)
        print(res)
        for i, s_ in match_prefix(a.history.upper(), sets, a.length)[: a.show]:
            print(f"  세트#{i}: {s_}")
    else:
        if a.cmd is None:  # 하위 호환: python -m baccarat.analyze data/sets.csv
            a = ap.parse_args(["report"] + __import__("sys").argv[1:])
        rep = full_report(load_sets(a.csv, only_complete=a.only_complete), ks=_ints(a.ks), sims=a.sims, prefix_lens=_ints(a.prefix_lens), roads=not a.no_roads)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(rep, encoding="utf-8")
        print(rep)
