"""본매(큰길) 모양 분석과, 웹 프로그램과 같은 베이즈 예측의 오프라인 백테스트.

본매는 6매의 결과 순서에서 계산한 배열이라 새 정보는 없다. 그래도 "연속 길이", "줄 길이" 같은 모양이
무작위(독립) 가정에서 벗어나는지는 따로 검정해 볼 가치가 있다(사람들이 흔히 쓰는 주장: 용, 퐁당 등).

귀무가설: 무(T)를 제외한 결과가 서로 독립이고 P/B 비율이 일정하다.
  - 연속 길이 L 뒤에 같은 쪽이 이어질 확률 = 그쪽의 비율 q (L과 무관)
  - 줄(연속 구간) 길이는 기하분포
  - 이웃한 줄의 길이는 서로 독립
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import stats

TH = {"B": 0.458597, "P": 0.446247, "T": 0.095156}   # 8덱 이론 확률
SYM = "BPT"
IDX = {c: i for i, c in enumerate(SYM)}
K = 6                                                   # 6매 문맥 최대 길이(웹 프로그램과 동일)


# ------------------------------------------------------------------ 기본 도구
def nontie(seq: str) -> list[str]:
    return [c for c in seq if c != "T"]


def runs_of(x: list[str]) -> list[list]:
    runs: list[list] = []
    for c in x:
        if runs and runs[-1][0] == c:
            runs[-1][1] += 1
        else:
            runs.append([c, 1])
    return runs


def big_road(seq: str) -> dict:
    """본매 배치(웹 프로그램과 같은 규칙). 반환: cells[(side,col,row,ties)], runs, side, len."""
    used: set[tuple[int, int]] = set()
    cells: list[dict] = []
    prev, col, row, head, run_len = None, 0, 0, 0, 0
    runs: list[int] = []
    for ch in seq:
        if ch == "T":
            if cells:
                cells[-1]["ties"] += 1
            continue
        if prev is None:
            col, row, head, run_len = 0, 0, 0, 1
            runs.append(1)
        elif ch == prev:
            run_len += 1
            runs[-1] += 1
            if row + 1 < 6 and (col, row + 1) not in used:
                row += 1
            else:
                col += 1
        else:
            head += 1
            col, row, run_len = head, 0, 1
            runs.append(1)
        used.add((col, row))
        cells.append({"side": ch, "col": col, "row": row, "ties": 0})
        prev = ch
    return {"cells": cells, "runs": runs, "side": prev, "len": run_len}


def side_probs(sets: list[str]) -> dict[str, float]:
    nb = sum(s.count("B") for s in sets)
    npl = sum(s.count("P") for s in sets)
    qb = nb / (nb + npl) if nb + npl else TH["B"] / (TH["B"] + TH["P"])
    return {"B": qb, "P": 1 - qb}


def _sf_two(z: float) -> float:
    return float(2 * stats.norm.sf(abs(z)))


# ------------------------------------------------------------------ 1) 연속 길이별 이어짐 비율
def continuation_by_run_length(sets: list[str], cap: int = 6) -> dict:
    """연속 길이 L(cap 이상은 묶음) 뒤에 같은 쪽이 이어진 비율을 기대값과 비교. 무는 제외."""
    q = side_probs(sets)
    obs: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0])   # (L, side) -> [이어짐, 표본]
    for s in sets:
        x = nontie(s)
        L = 0
        for j in range(len(x) - 1):
            L = L + 1 if (j > 0 and x[j] == x[j - 1]) else 1
            key = (min(L, cap), x[j])
            obs[key][1] += 1
            if x[j + 1] == x[j]:
                obs[key][0] += 1
    rows = []
    for L in range(1, cap + 1):
        n = cont = 0
        exp = var = 0.0
        for side in "BP":
            c, t = obs.get((L, side), [0, 0])
            n += t
            cont += c
            exp += t * q[side]
            var += t * q[side] * (1 - q[side])
        z = (cont - exp) / math.sqrt(var) if var > 0 else 0.0
        rows.append({"L": L, "label": f"{L}{'+' if L == cap else ''}", "n": n, "cont": cont,
                     "rate": cont / n if n else float("nan"), "expected_rate": exp / n if n else float("nan"),
                     "z": z, "p": _sf_two(z) if n else 1.0})
    from .analyze import holm
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    chi = sum(r["z"] ** 2 for r in rows)
    return {"rows": rows, "omnibus_chi2": chi, "omnibus_df": len(rows), "omnibus_p": float(stats.chi2.sf(chi, len(rows))), "q": q}


# ------------------------------------------------------------------ 2) 줄 길이 분포 vs 기하분포
def _runs_with_start(x: list[str]) -> list[tuple[str, int, int]]:
    """[(쪽, 길이, 시작 위치)]"""
    out, i = [], 0
    for side, ln in runs_of(x):
        out.append((side, ln, i))
        i += ln
    return out


def run_length_distribution_test(sets: list[str], cap: int = 5, buffer: int = 15) -> dict:
    """줄 길이 분포가 기하분포(독립 가정)와 맞는지.

    세트는 길이가 정해져 있어서 끝부분에서 시작한 줄은 길이를 끝까지 못 본다(길수록 덜 보임).
    그 편향을 없애려고 세트 끝 buffer 칸 안에서 시작한 줄은 제외한다(남는 줄은 길이가 온전히 관측됨).
    """
    q = side_probs(sets)
    counts = {s: np.zeros(cap) for s in "BP"}
    for s in sets:
        x = nontie(s)
        m = len(x)
        for side, ln, start in _runs_with_start(x):
            if start <= m - 1 - buffer:
                counts[side][min(ln, cap) - 1] += 1
    chi_total, df_total, detail = 0.0, 0, {}
    for side in "BP":
        n = counts[side].sum()
        if n < 20:
            continue
        qs = q[side]
        p = np.array([qs ** (k - 1) * (1 - qs) for k in range(1, cap)] + [qs ** (cap - 1)])
        chi, pv = stats.chisquare(counts[side], p * n)
        chi_total += chi
        df_total += cap - 1
        detail[side] = {"n_runs": int(n), "observed": counts[side].astype(int).tolist(), "expected": (p * n).round(1).tolist(), "p": float(pv)}
    return {"chi2": chi_total, "df": df_total, "p": float(stats.chi2.sf(chi_total, df_total)) if df_total else float("nan"), "by_side": detail}


# ------------------------------------------------------------------ 3) 이웃한 줄 길이의 독립성
def consecutive_run_independence(sets: list[str], cap: int = 4, buffer: int = 15) -> dict:
    """앞 줄 길이와 다음 줄 길이가 서로 독립인지(카이제곱 독립성 검정, 앞 줄의 쪽별로).
    앞 줄의 시작 위치로만 표본을 고르므로(세트 끝 buffer 칸 제외) 길이에 따른 선택 편향이 없다."""
    tables = {s: np.zeros((cap, cap)) for s in "BP"}
    for s in sets:
        x = nontie(s)
        m = len(x)
        rs = _runs_with_start(x)
        for i in range(len(rs) - 1):
            if rs[i][2] <= m - 1 - buffer:
                tables[rs[i][0]][min(rs[i][1], cap) - 1, min(rs[i + 1][1], cap) - 1] += 1
    chi_total, df_total, detail = 0.0, 0, {}
    for side, t in tables.items():
        t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
        if t.shape[0] < 2 or t.shape[1] < 2 or t.sum() < 50:
            continue
        chi, pv, dof, _ = stats.chi2_contingency(t)
        chi_total += chi
        df_total += dof
        detail[side] = {"n_pairs": int(t.sum()), "p": float(pv)}
    return {"chi2": chi_total, "df": df_total, "p": float(stats.chi2.sf(chi_total, df_total)) if df_total else float("nan"), "by_side": detail}


# ------------------------------------------------------------------ 4) 본매 모양 문맥별 검정
def shape_observations(sets: list[str]) -> dict[tuple, list[int]]:
    """(쪽, 연속 길이, 직전 줄 길이, 그 앞 줄 길이) -> [이어짐, 표본]  (무 제외, 길이는 5/4/4 이상으로 묶음)."""
    obs: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for s in sets:
        x = nontie(s)
        runs: list[int] = []
        for j in range(len(x) - 1):
            if j > 0 and x[j] == x[j - 1]:
                runs[-1] += 1
            else:
                runs.append(1)
            L = runs[-1]
            Lp = runs[-2] if len(runs) > 1 else 0
            Lpp = runs[-3] if len(runs) > 2 else 0
            key = (x[j], min(L, 5), min(Lp, 4), min(Lpp, 4))
            obs[key][1] += 1
            if x[j + 1] == x[j]:
                obs[key][0] += 1
    return obs


def shape_context_tests(sets: list[str], min_n: int = 50) -> dict:
    from .analyze import holm
    q = side_probs(sets)
    obs = shape_observations(sets)
    rows = []
    for key, (cont, n) in obs.items():
        if n < min_n:
            continue
        pv = float(stats.binomtest(cont, n, q[key[0]]).pvalue)
        rows.append({"side": key[0], "L": key[1], "Lp": key[2], "Lpp": key[3], "n": n, "cont": cont,
                     "rate": cont / n, "expected_rate": q[key[0]], "p": pv})
    if not rows:
        return {"tested": 0, "significant": [], "rows": []}
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    rows.sort(key=lambda r: r["p"])
    return {"tested": len(rows), "significant": [r for r in rows if r["p_holm"] < 0.05], "rows": rows}


def shape_holdout(sets: list[str], train_frac: float = 0.7, min_n: int = 50) -> dict:
    """학습 구간에서 유의했던 모양이 새 구간에서도 같은 방향으로 재현되는가."""
    cut = int(len(sets) * train_frac)
    train, test = sets[:cut], sets[cut:]
    tr = shape_context_tests(train, min_n)
    q = side_probs(train)
    tobs = shape_observations(test)
    detail, replicated = [], 0
    for r in tr["significant"]:
        key = (r["side"], r["L"], r["Lp"], r["Lpp"])
        cont, n = tobs.get(key, [0, 0])
        if n < 20:
            continue
        pv = float(stats.binomtest(cont, n, q[r["side"]]).pvalue)
        same_dir = (cont / n - q[r["side"]]) * (r["rate"] - q[r["side"]]) > 0
        ok = pv < 0.05 and same_dir
        replicated += ok
        detail.append({**{k: r[k] for k in ("side", "L", "Lp", "Lpp")}, "train_rate": r["rate"], "test_n": n, "test_rate": cont / n, "test_p": pv, "replicated": ok})
    return {"train_sets": len(train), "test_sets": len(test), "tested": tr["tested"],
            "significant_in_train": len(tr["significant"]), "replicated": int(replicated), "details": detail[:15]}



# ------------------------------------------------------------------ 파생길 (큰눈이 k=1, 작은길 k=2, 바퀴벌레길 k=3)
def entry_color(runs: list[int], extend: bool, k: int) -> str | None:
    """다음 본매 칸이 들어갈 때 파생길(k칸 앞 줄과 비교)에 찍히는 색: 'r'(규칙적) / 'b'(불규칙) / None(아직 없음).

    runs: 지금까지의 줄(연속 구간) 길이들. extend=True 면 현재 줄이 이어지는 칸, False 면 새 줄의 첫 칸.
      - 이어지는 칸(현재 줄의 r번째, c번째 줄): k줄 앞 줄 길이 Lk 가 r 이상이면 빨강, 정확히 r-1 이면 파랑, 그보다 짧으면 빨강
      - 새 줄의 첫 칸: 직전 줄과 그 k줄 앞 줄의 길이가 같으면 빨강, 다르면 파랑
    """
    if extend:
        c, r = len(runs), runs[-1] + 1
        if c - k < 1:
            return None
        lk = runs[c - k - 1]
        if lk >= r:
            return "r"
        return "b" if lk == r - 1 else "r"
    if len(runs) < k + 1:
        return None
    return "r" if runs[-1] == runs[-1 - k] else "b"


def derived_colors(x: list[str]) -> list[list[str]]:
    """무를 뺀 결과 x 에서 파생길 3개의 색 목록."""
    runs: list[int] = []
    cols: list[list[str]] = [[], [], []]
    for i, ch in enumerate(x):
        if i == 0:
            runs.append(1)
            continue
        extend = ch == x[i - 1]
        for k in (1, 2, 3):
            c = entry_color(runs, extend, k)
            if c:
                cols[k - 1].append(c)
        if extend:
            runs[-1] += 1
        else:
            runs.append(1)
    return cols


def derived_keys(runs: list[int], cols: list[list[str]]) -> tuple[str, str, str]:
    """지금 상태의 파생길 문맥: (이어지면 찍힐 색)(끊기면 찍힐 색)|직전 두 색"""
    out = []
    for k in (1, 2, 3):
        a = entry_color(runs, True, k) or "-"
        b = entry_color(runs, False, k) or "-"
        out.append(f"{a}{b}|{''.join(cols[k - 1][-2:])}")
    return (out[0], out[1], out[2])


def _scan_derived(seq: str):
    """6매(무 포함) 시퀀스에서 (파생길 문맥 키 3개, 다음 결과의 상대값 0=이어짐 1=끊김 2=무)."""
    runs: list[int] = []
    cols: list[list[str]] = [[], [], []]
    side = None
    for i, ch in enumerate(seq):
        if ch != "T":
            if side is None:
                runs.append(1)
            else:
                extend = ch == side
                for k in (1, 2, 3):
                    c = entry_color(runs, extend, k)
                    if c:
                        cols[k - 1].append(c)
                if extend:
                    runs[-1] += 1
                else:
                    runs.append(1)
            side = ch
        if side is None or i + 1 >= len(seq):
            continue
        nx = seq[i + 1]
        yield derived_keys(runs, cols), (2 if nx == "T" else (0 if nx == side else 1))

# ------------------------------------------------------------------ 4-b) 파생길 문맥별 검정
def derived_observations(sets: list[str]) -> dict[tuple, list[int]]:
    """(파생길 번호 0~2, 쪽, 문맥) -> [이어짐, 표본]  (무 제외). 문맥 = (이어지면 색)(끊기면 색)|직전 두 색"""
    obs: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for s in sets:
        x = nontie(s)
        runs: list[int] = []
        cols: list[list[str]] = [[], [], []]
        for i, ch in enumerate(x):
            if i == 0:
                runs.append(1)
            else:
                extend = ch == x[i - 1]
                for k in (1, 2, 3):
                    c = entry_color(runs, extend, k)
                    if c:
                        cols[k - 1].append(c)
                if extend:
                    runs[-1] += 1
                else:
                    runs.append(1)
            if i + 1 < len(x):
                keys = derived_keys(runs, cols)
                for j in range(3):
                    key = (j, x[i], keys[j])
                    obs[key][1] += 1
                    if x[i + 1] == x[i]:
                        obs[key][0] += 1
    return obs


def derived_context_tests(sets: list[str], min_n: int = 50) -> dict:
    from .analyze import holm
    q = side_probs(sets)
    rows = []
    for (j, side, key), (cont, n) in derived_observations(sets).items():
        if n < min_n:
            continue
        pv = float(stats.binomtest(cont, n, q[side]).pvalue)
        rows.append({"road": ["큰눈이", "작은길", "바퀴벌레길"][j], "j": j, "side": side, "key": key, "n": n, "cont": cont,
                     "rate": cont / n, "expected_rate": q[side], "p": pv})
    if not rows:
        return {"tested": 0, "significant": [], "rows": []}
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    rows.sort(key=lambda r: r["p"])
    return {"tested": len(rows), "significant": [r for r in rows if r["p_holm"] < 0.05], "rows": rows}


def derived_holdout(sets: list[str], train_frac: float = 0.7, min_n: int = 50) -> dict:
    cut = int(len(sets) * train_frac)
    train, test = sets[:cut], sets[cut:]
    tr = derived_context_tests(train, min_n)
    q = side_probs(train)
    tobs = derived_observations(test)
    replicated = 0
    for r in tr["significant"]:
        cont, n = tobs.get((r["j"], r["side"], r["key"]), [0, 0])
        if n < 20:
            continue
        pv = float(stats.binomtest(cont, n, q[r["side"]]).pvalue)
        if pv < 0.05 and (cont / n - q[r["side"]]) * (r["rate"] - q[r["side"]]) > 0:
            replicated += 1
    return {"tested": tr["tested"], "significant_in_train": len(tr["significant"]), "replicated": replicated}


# ------------------------------------------------------------------ 5) 웹 프로그램과 같은 베이즈 예측 (오프라인)
def shape_keys(L: int, Lp: int, Lpp: int) -> tuple[str, str, str]:
    a, b, c = min(L, 5), min(Lp, 4), min(Lpp, 4)
    return (f"{a}", f"{a},{b}", f"{a},{b},{c}")


def _scan_shapes(seq: str):
    """6매(무 포함) 시퀀스에서 (본매 문맥 키 3개, 다음 결과의 상대값 0=이어짐 1=끊김 2=무)를 낸다."""
    runs: list[int] = []
    side = None
    for i, ch in enumerate(seq):
        if ch != "T":
            if ch == side:
                runs[-1] += 1
            else:
                side = ch
                runs.append(1)
        if side is None or i + 1 >= len(seq):
            continue
        L = runs[-1]
        Lp = runs[-2] if len(runs) > 1 else 0
        Lpp = runs[-3] if len(runs) > 2 else 0
        nx = seq[i + 1]
        yield shape_keys(L, Lp, Lpp), (2 if nx == "T" else (0 if nx == side else 1))


class Tables:
    """문맥별 다음 결과 횟수. seq[k][패턴] = [B,P,T], shape[j][키] = [이어짐,끊김,무]."""

    def __init__(self) -> None:
        self.seq = [defaultdict(lambda: [0, 0, 0]) for _ in range(K + 1)]
        self.shape = [defaultdict(lambda: [0, 0, 0]) for _ in range(3)]
        self.derived = [defaultdict(lambda: [0, 0, 0]) for _ in range(3)]

    def add_set(self, s: str) -> None:
        for k in range(1, K + 1):
            for i in range(len(s) - k):
                self.seq[k][s[i:i + k]][IDX[s[i + k]]] += 1
        for keys, rel in _scan_shapes(s):
            for j in range(3):
                self.shape[j][keys[j]][rel] += 1
        for keys, rel in _scan_derived(s):
            for j in range(3):
                self.derived[j][keys[j]][rel] += 1


class OwnSet:
    """지금 세트의 이미 나온 부분을 한 판씩 자료에 더한다(웹 프로그램이 하는 것과 같음)."""

    def __init__(self) -> None:
        self.t = Tables()
        self.hist = ""
        self.runs: list[int] = []
        self.cols: list[list[str]] = [[], [], []]
        self.side: str | None = None

    def append(self, ch: str) -> None:
        t = len(self.hist)
        for k in range(1, K + 1):
            if t - k >= 0:
                self.t.seq[k][self.hist[t - k:t]][IDX[ch]] += 1
        if self.side is not None:
            L = self.runs[-1]
            Lp = self.runs[-2] if len(self.runs) > 1 else 0
            Lpp = self.runs[-3] if len(self.runs) > 2 else 0
            rel = 2 if ch == "T" else (0 if ch == self.side else 1)
            for j, key in enumerate(shape_keys(L, Lp, Lpp)):
                self.t.shape[j][key][rel] += 1
            for j, key in enumerate(derived_keys(self.runs, self.cols)):
                self.t.derived[j][key][rel] += 1
        if ch != "T":
            if self.side is None:
                self.runs.append(1)
            else:
                extend = ch == self.side
                for k in (1, 2, 3):
                    c = entry_color(self.runs, extend, k)
                    if c:
                        self.cols[k - 1].append(c)
                if extend:
                    self.runs[-1] += 1
                else:
                    self.runs.append(1)
            self.side = ch
        self.hist += ch


def combine_views(views: list[dict], w) -> dict:
    """관점들을 로그 확률로 합친다: p ∝ θ^(1 - Σw) · Π p_i^(w_i)   (Σw = 1 이면 가중 기하평균)
    w 는 숫자(모든 관점 같은 가중치) 또는 관점별 가중치 목록."""
    ws = [w] * len(views) if isinstance(w, (int, float)) else list(w)
    out, z = {}, 0.0
    for s in SYM:
        v = TH[s] ** (1 - sum(ws))
        for p, wi in zip(views, ws):
            v *= p[s] ** wi
        out[s] = v
        z += v
    return {s: out[s] / z for s in SYM}


def _rel_to_abs(q, side):
    return {"P": q[0] if side == "P" else q[1], "B": q[0] if side == "B" else q[1], "T": q[2]}


def predict_bayes(hist: str, glob: Tables, own: Tables | None, kappa: float = 60.0, derived: bool = True, w_view=None) -> dict[str, float]:
    """웹 프로그램의 predictBayes 와 같은 계산.
    관점 A(6매 단계 보정), B(본매 모양 단계 보정), C(파생길 3개를 각각 이론값에서 보정한 뒤 기하평균)를 합친다.
    w_view: 관점을 합칠 때 가중치(None 이면 기하평균).
    """
    def get(table, key):
        c = list(table.get(key, [0, 0, 0]))
        if own is not None:
            return c  # (own 은 아래에서 별도로 더한다)
        return c

    pA = dict(TH)
    for k in range(1, min(K, len(hist)) + 1):
        pat = hist[-k:]
        c = list(glob.seq[k].get(pat, [0, 0, 0]))
        if own is not None:
            o = own.seq[k].get(pat, [0, 0, 0])
            c = [c[i] + o[i] for i in range(3)]
        n = sum(c)
        pA = {s: (c[IDX[s]] + kappa * pA[s]) / (n + kappa) for s in SYM}
    x = nontie(hist)
    if not x:
        return pA
    runs = [r[1] for r in runs_of(x)]
    side = x[-1]
    other = "P" if side == "B" else "B"
    keys = shape_keys(runs[-1], runs[-2] if len(runs) > 1 else 0, runs[-3] if len(runs) > 2 else 0)
    q = [TH[side], TH[other], TH["T"]]
    for j in range(3):
        c = list(glob.shape[j].get(keys[j], [0, 0, 0]))
        if own is not None:
            o = own.shape[j].get(keys[j], [0, 0, 0])
            c = [c[i] + o[i] for i in range(3)]
        n = sum(c)
        q = [(c[i] + kappa * q[i]) / (n + kappa) for i in range(3)]
    views = [pA, _rel_to_abs(q, side)]
    if derived:
        cols = derived_colors(x)
        dkeys = derived_keys(runs, cols)
        pcs = []
        for j in range(3):
            c = list(glob.derived[j].get(dkeys[j], [0, 0, 0]))
            if own is not None:
                o = own.derived[j].get(dkeys[j], [0, 0, 0])
                c = [c[i] + o[i] for i in range(3)]
            n = sum(c)
            q0 = [TH[side], TH[other], TH["T"]]
            qj = [(c[i] + kappa * q0[i]) / (n + kappa) for i in range(3)]
            pcs.append(_rel_to_abs(qj, side))
        views.append(combine_views(pcs, 1 / 3))
    w = w_view if w_view is not None else 1 / len(views)
    if not isinstance(w, (int, float)) and len(w) != len(views):
        w = list(w)[:len(views)]
    return combine_views(views, w)


def backtest_bayes(sets: list[str], kappa: float = 60.0, train_frac: float = 0.7, start: int = 6, derived: bool = True, w_view=None) -> dict:
    """앞 train_frac 세트를 과거 데이터로 쓰고, 나머지 세트에서 판마다 예측 → 높은 쪽(P/B)과 실제 결과 비교."""
    cut = int(len(sets) * train_frac)
    train, test = sets[:cut], sets[cut:]
    glob = Tables()
    for s in train:
        glob.add_set(s)
    hit = miss = tie = 0
    base_hit = base_miss = 0
    for s in test:
        own = OwnSet()
        for t, ch in enumerate(s):
            if t >= start:
                p = predict_bayes(s[:t], glob, own.t, kappa, derived, w_view)
                lead = "P" if p["P"] >= p["B"] else "B"
                if ch == "T":
                    tie += 1
                elif ch == lead:
                    hit += 1
                else:
                    miss += 1
                if ch == "B":
                    base_hit += 1
                elif ch == "P":
                    base_miss += 1
            own.append(ch)
    n = hit + miss
    out = {"kappa": kappa, "derived": derived, "train_sets": len(train), "test_sets": len(test), "hit": hit, "miss": miss, "tie": tie,
           "rate": hit / n if n else float("nan")}
    if n:
        from .analyze import wilson
        out["ci95"] = wilson(hit, n)
        out["p_vs_50"] = float(stats.binomtest(hit, n, 0.5).pvalue)
    nb = base_hit + base_miss
    out["always_banker_rate"] = base_hit / nb if nb else float("nan")
    return out


# ------------------------------------------------------------------ 리포트
def road_report_lines(sets: list[str], kappas=(20.0, 60.0)) -> list[str]:
    L: list[str] = []
    cr = continuation_by_run_length(sets)
    L += ["## Q6. 본매(큰길) 모양별 검정 (무 제외, 귀무가설: 독립)", "",
          "### 연속 길이 뒤에 같은 쪽이 이어진 비율", "",
          "| 연속 길이 | 이어짐/표본 | 관측률 | 기대률 | z | p | Holm p |", "|---|---|---|---|---|---|---|"]
    for r in cr["rows"]:
        L.append(f"| {r['label']} | {r['cont']}/{r['n']} | {r['rate']*100:.1f}% | {r['expected_rate']*100:.1f}% | {r['z']:+.2f} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    L.append(f"\n- 종합(카이제곱 {cr['omnibus_chi2']:.1f}, 자유도 {cr['omnibus_df']}): p = {cr['omnibus_p']:.4f}")
    rl = run_length_distribution_test(sets)
    L.append(f"- 줄 길이 분포 vs 기하분포: p = {rl['p']:.4f} (카이제곱 {rl['chi2']:.1f}, 자유도 {rl['df']})")
    ci = consecutive_run_independence(sets)
    L.append(f"- 이웃한 줄 길이의 독립성: p = {ci['p']:.4f} (카이제곱 {ci['chi2']:.1f}, 자유도 {ci['df']})")
    sc = shape_context_tests(sets)
    L.append(f"- 본매 모양 문맥(쪽·연속·직전 줄·그 앞 줄): 검정 {sc['tested']}개 중 Holm 보정 후 유의 {len(sc['significant'])}개")
    for r in sc["rows"][:5]:
        L.append(f"  - {r['side']} 연속{r['L']} · 직전줄{r['Lp']} · 그앞줄{r['Lpp']}: 이어짐 {r['cont']}/{r['n']} = {r['rate']*100:.1f}% (기대 {r['expected_rate']*100:.1f}%), p={r['p']:.4f}, Holm p={r['p_holm']:.4f}")
    ho = shape_holdout(sets)
    L.append(f"- 학습/검증 분리: 학습 유의 {ho['significant_in_train']}개 중 검증에서 재현 {ho['replicated']}개")
    dc = derived_context_tests(sets)
    L.append(f"- 파생길(큰눈이·작은길·바퀴벌레길) 문맥: 검정 {dc['tested']}개 중 Holm 보정 후 유의 {len(dc['significant'])}개")
    for r in dc["rows"][:3]:
        L.append(f"  - {r['road']} {r['side']} [{r['key']}]: 이어짐 {r['cont']}/{r['n']} = {r['rate']*100:.1f}% (기대 {r['expected_rate']*100:.1f}%), p={r['p']:.4f}, Holm p={r['p_holm']:.4f}")
    dh = derived_holdout(sets)
    L.append(f"  - 학습/검증 분리: 학습 유의 {dh['significant_in_train']}개 중 검증에서 재현 {dh['replicated']}개")
    L += ["", "## Q7. 종합 예측(6매×본매×파생길 베이즈)의 오프라인 백테스트", "",
          "| κ | 파생길 | 예측 판 수(맞춤+틀림) | 적중률 | 95% 신뢰구간 | p(50% 대비) | 항상 뱅커 |", "|---|---|---|---|---|---|---|"]
    for k in kappas:
        for dflag in (False, True):
            b = backtest_bayes(sets, kappa=k, derived=dflag)
            n = b["hit"] + b["miss"]
            if n:
                L.append(f"| {k:g} | {'포함' if dflag else '제외'} | {n} | {b['rate']*100:.1f}% | ({b['ci95'][0]*100:.1f}%, {b['ci95'][1]*100:.1f}%) | {b['p_vs_50']:.3f} | {b['always_banker_rate']*100:.1f}% |")
    L.append("\n> 해석: 모든 검정 p가 크고 백테스트 적중률의 신뢰구간이 50%를 포함하면, 그 모양들로는 무작위와 구별되는 구조가 없다는 뜻입니다. "
             "p<0.05 가 몇 개 보여도 Holm 보정 후와 검증 구간 재현 여부가 진짜 신호의 기준입니다.")
    return L
