"""여러 참여자가 각자 모은 sets.csv 를 하나로 합친다.

- 형식 검사: sequence 가 B/P/T 로만 이루어져 있고 판 수가 범위 안인지
- 중복 제거: 같은 세트(시퀀스가 완전히 같음)는 한 번만 센다. 서로 다른 사람이 같은 테이블을
  동시에 보고 있었다면 같은 세트가 두 번 들어오는데, 이때 중복으로 걸러진다.
- 출처 보존: source 열(수집자|사이트)을 유지하고, 출처별 집계를 보여 준다.
- 미완결 세트: complete 열이 0 이면 도중에 끝난 세트(보통 55판 이상). 같은 세트의 더 긴 기록이 있으면
  짧은 쪽(앞부분만 있는 기록)은 이중으로 세지 않도록 제거한다.
"""
from __future__ import annotations

import csv
import hashlib
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SAME_GAP_MS = 60 * 60 * 1000   # 같은 테이블에서 기록 구간이 이 시간 이내로 겹치면 같은 게임의 이중 기록으로 본다


def _ms(v) -> int:
    v = (v or "").strip()
    if not v:
        return 0
    try:
        return int(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return 0


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z") if ms else ""


def _clean(v) -> str:
    return " ".join(str(v or "").replace(",", " ").replace(";", " ").replace("|", " ").split())[:60]


def same_game(a: dict, b: dict):
    """두 기록이 같은 게임으로 보이는가: True / False / None(시각을 몰라 판단 불가)."""
    if a["t"] and b["t"] and a["t"] != b["t"]:
        return False
    if not a["s"] or not b["s"]:
        return None
    return a["s"] - SAME_GAP_MS <= b["e"] and b["s"] <= a["e"] + SAME_GAP_MS


def _sightings_from_row(row: dict) -> list[dict]:
    s = _ms(row.get("start"))
    e = _ms(row.get("end")) or s
    out = []
    if s or (row.get("table") or "").strip():
        out.append({"s": s, "e": e, "t": _clean(row.get("table")), "j": int((row.get("joined") or 0) or 0)})
    for z in (row.get("extra") or "").split(";"):
        q = z.split("|")
        if len(q) >= 2 and _ms(q[0]):
            out.append({"s": _ms(q[0]), "e": _ms(q[1]) or _ms(q[0]), "t": _clean(q[2] if len(q) > 2 else ""),
                        "j": int(q[3]) if len(q) > 3 and q[3].strip().isdigit() else 0})
    return out


def _cluster(sights: list[dict]) -> list[dict]:
    """기록들을 '같은 게임' 단위로 묶는다. 시각을 모르는 기록은 첫 묶음에 합친다."""
    known = sorted((x for x in sights if x["s"]), key=lambda x: x["s"])
    groups: list[dict] = []
    for x in known:
        for g in groups:
            if same_game(g, x) is True:
                g["s"], g["e"] = min(g["s"], x["s"]), max(g["e"], x["e"])
                g["t"] = g["t"] or x["t"]
                g["j"] = min(g["j"], x["j"])
                break
        else:
            groups.append(dict(x))
    if not groups:
        names = [x["t"] for x in sights if x["t"]]
        return [{"s": 0, "e": 0, "t": names[0] if names else "", "j": 0}] if names else []
    return groups


def _read_rows(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def merge(inputs: list[str], out: str, min_len: int = 1, max_len: int = 10**9, keep_existing: bool = False) -> dict:
    out_p = Path(out)
    files: list[Path] = []
    if keep_existing and out_p.exists():
        files.append(out_p)
    for inp in inputs:
        p = Path(inp)
        found = sorted(p.glob("*.csv")) if p.is_dir() else [p]
        files += [f for f in found if f.resolve() != out_p.resolve()]
    seen: dict[str, str] = {}
    complete: dict[str, bool] = {}
    sight: dict[str, list[dict]] = {}
    stats: Counter = Counter()
    by_source: Counter = Counter()
    dup_by_source: Counter = Counter()
    for f in files:
        stats["files"] += 1
        for row in _read_rows(f):
            stats["rows"] += 1
            seq = (row.get("sequence") or "").strip().upper()
            if not seq or set(seq) - set("BPT"):
                stats["invalid"] += 1
                continue
            if not (min_len <= len(seq) <= max_len):
                stats["out_of_range"] += 1
                continue
            src = (row.get("source") or "").strip() or f.stem
            comp = (row.get("complete") or "1").strip() != "0"
            sight.setdefault(seq, []).extend(_sightings_from_row(row))
            if seq in seen:
                stats["duplicate"] += 1
                dup_by_source[src] += 1
                complete[seq] = complete[seq] or comp      # 한쪽이라도 완결로 확인했으면 완결
                continue
            seen[seq] = src
            complete[seq] = comp
            by_source[src] += 1
    # 같은 세트의 더 긴 기록이 있으면 앞부분만 있는 미완결 기록은 제거(이중 계산 방지)
    ordered = sorted(seen)
    # 같은 세트를 55판·60판처럼 여러 번 캡처/저장한 경우: 다른 기록의 앞부분과 정확히 같은(40판 이상) 기록은
    # 같은 세트로 보고 더 긴 쪽만 남긴다(완결 여부와 무관). 40판 이상이 우연히 앞부분까지 같을 확률은 사실상 0.
    for seq in [q for q in ordered if len(q) >= 40]:
        i = bisect_right(ordered, seq)
        if i < len(ordered) and ordered[i].startswith(seq):
            stats["superseded"] += 1
            by_source[seen[seq]] -= 1
            complete[ordered[i]] = complete[ordered[i]] or complete[seq]
            sight.setdefault(ordered[i], []).extend(sight.pop(seq, []))
            del seen[seq]
            del complete[seq]
    # 더 긴 기록의 중간·끝부분과 정확히 같은(40판 이상) 기록은 같은 세트에서 앞쪽 열이 잘려 읽힌 조각이므로 제거
    K = 40
    index: dict[str, list[str]] = {}
    for q in seen:
        for i in range(0, len(q) - K + 1):
            index.setdefault(q[i:i + K], []).append(q)
    for seq in [q for q in list(seen) if len(q) >= K]:
        host = next((o for o in index.get(seq[:K], []) if o != seq and len(o) > len(seq) and seq in o), None)
        if host is not None:
            stats["superseded"] += 1
            by_source[seen[seq]] -= 1
            sight.setdefault(host, []).extend(sight.pop(seq, []))
            del seen[seq]
            del complete[seq]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set_id", "n", "sequence", "source", "complete", "start", "end", "table", "joined", "extra"])
        for seq, src in seen.items():
            groups = _cluster(sight.get(seq, []))
            if len(groups) > 1:
                stats["multi_time_sets"] += 1      # 서로 다른 시각·테이블에서 같은 세트가 다시 나타남
            main = groups[0] if groups else {"s": 0, "e": 0, "t": "", "j": ""}
            extra = ";".join(f"{_iso(g['s'])}|{_iso(g['e'])}|{g['t']}|{g['j']}" for g in groups[1:])
            w.writerow([hashlib.sha1(seq.encode()).hexdigest()[:12], len(seq), seq, src, 1 if complete[seq] else 0,
                        _iso(main["s"]), _iso(main["e"]), main["t"], main["j"], extra])
    stats["unique"] = len(seen)
    stats["incomplete"] = sum(1 for v in complete.values() if not v)
    return {**stats, "by_source": dict(by_source), "duplicates_by_source": dict(dup_by_source)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="여러 sets.csv 합치기(중복 제거)")
    ap.add_argument("inputs", nargs="+", help="CSV 파일 또는 CSV 가 들어 있는 폴더")
    ap.add_argument("--out", default="data/sets_all.csv")
    ap.add_argument("--min-len", type=int, default=1, help="세트 최소 판 수(예: 55)")
    ap.add_argument("--max-len", type=int, default=10**9)
    ap.add_argument("--keep-existing", action="store_true", help="--out 파일에 이미 있는 세트도 유지")
    a = ap.parse_args()
    r = merge(a.inputs, a.out, a.min_len, a.max_len, a.keep_existing)
    print(f"읽은 파일 {r.get('files', 0)}개 · 행 {r.get('rows', 0)}개 → 고유 세트 {r['unique']}개 저장 ({a.out})")
    print(f"  중복 {r.get('duplicate', 0)} · 형식 오류 {r.get('invalid', 0)} · 판 수 범위 밖 {r.get('out_of_range', 0)} · 더 긴 기록으로 대체된 미완결 {r.get('superseded', 0)}")
    print(f"  완결 {r['unique'] - r.get('incomplete', 0)} · 미완결 {r.get('incomplete', 0)}")
    for src, n in sorted(r["by_source"].items(), key=lambda x: -x[1]):
        d = r["duplicates_by_source"].get(src, 0)
        print(f"  출처 {src}: {n}세트" + (f" (중복 {d})" if d else ""))
