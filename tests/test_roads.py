"""본매 모양 검정과 베이즈 백테스트 테스트."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baccarat import roads as R  # noqa: E402
from baccarat.analyze import full_report  # noqa: E402
from baccarat.simulate import gen_sets  # noqa: E402


def streak3_bias(seq):
    """같은 쪽이 정확히 3번 이어진 직후에는 77%로 계속 이어진다(무 10%)."""
    x = seq.replace("T", "")
    m = len(x)
    if m >= 3 and x[-1] == x[-2] == x[-3] and (m < 4 or x[-4] != x[-1]):
        return (0.13, 0.77, 0.10) if x[-1] == "P" else (0.77, 0.13, 0.10)
    return None


def test_big_road_layout_matches_web_app():
    r = R.big_road("PPPBBPTPB")
    assert [(c["side"], c["col"], c["row"], c["ties"]) for c in r["cells"]] == [
        ("P", 0, 0, 0), ("P", 0, 1, 0), ("P", 0, 2, 0), ("B", 1, 0, 0), ("B", 1, 1, 0), ("P", 2, 0, 1), ("P", 2, 1, 0), ("B", 3, 0, 0)]
    d = R.big_road("PPPPPPPPB")   # 용 꼬리
    assert [(c["col"], c["row"]) for c in d["cells"]] == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (1, 0)]


def test_fair_data_shows_no_structure():
    d = gen_sets(600, seed=102)
    assert R.continuation_by_run_length(d)["omnibus_p"] > 0.01
    assert R.run_length_distribution_test(d)["p"] > 0.01
    assert R.consecutive_run_independence(d)["p"] > 0.01
    assert R.shape_context_tests(d, min_n=40)["significant"] == []
    b = R.backtest_bayes(d, 60)
    assert b["ci95"][0] < 0.5 < b["ci95"][1]


def test_planted_streak_bias_is_detected_and_replicates():
    d = gen_sets(800, seed=7, bias_fn=streak3_bias)
    cr = R.continuation_by_run_length(d)
    row3 = cr["rows"][2]
    assert row3["rate"] > 0.7 and row3["p_holm"] < 1e-6      # 연속 3 뒤에 이어질 확률이 크게 높게 나옴
    assert cr["omnibus_p"] < 1e-6
    ho = R.shape_holdout(d, min_n=40)
    assert ho["significant_in_train"] >= 1 and ho["replicated"] >= 1
    b = R.backtest_bayes(d, 60)
    assert b["rate"] > 0.53 and b["p_vs_50"] < 0.01          # 편향이 있으면 예측이 실제로 50%보다 높아짐


def test_predict_bayes_is_a_distribution():
    glob = R.Tables()
    for s in gen_sets(50, seed=3):
        glob.add_set(s)
    own = R.OwnSet()
    for ch in "PBPPTBBPPBPB":
        own.append(ch)
    p = R.predict_bayes(own.hist, glob, own.t, 60)
    assert abs(sum(p.values()) - 1) < 1e-9 and all(v > 0 for v in p.values())
    # 과거 데이터도 지금 세트도 없으면 이론값 그대로
    p0 = R.predict_bayes("", R.Tables(), None, 60)
    assert abs(p0["B"] - R.TH["B"]) < 1e-12


def test_report_has_road_sections():
    rep = full_report(gen_sets(200, seed=5), ks=(3,), sims=10)
    assert "Q6. 본매(큰길) 모양별 검정" in rep and "Q7. 종합 예측" in rep and "파생길" in rep


def test_derived_roads_rules():
    # 줄 길이 [2,2,2,1,1,2] 인 PPBBPPBPBB 를 손으로 계산한 값
    cols = R.derived_colors(list("PPBBPPBPBB"))
    assert "".join(cols[0]) == "rrrrbrb"      # 큰눈이
    assert "".join(cols[1]) == "rrbbb"        # 작은길
    assert "".join(cols[2]) == "bbr"          # 바퀴벌레길
    # 시작 조건: 큰눈이는 2번째 줄 2번째 칸 또는 3번째 줄 첫 칸부터
    assert R.entry_color([2], True, 1) is None and R.entry_color([2, 1], True, 1) == "r"
    assert R.entry_color([2], False, 1) is None and R.entry_color([2, 2], False, 1) == "r"
    # 새 줄 첫 칸: 직전 줄과 그 k줄 앞 줄이 같으면 빨강, 다르면 파랑
    assert R.entry_color([3, 1, 3], False, 2) == "r" and R.entry_color([3, 1, 2], False, 2) == "b"


def test_prediction_with_and_without_derived_is_a_distribution_and_fair_stays_fair():
    d = gen_sets(300, seed=9)
    glob = R.Tables()
    for s in d:
        glob.add_set(s)
    for flag in (True, False):
        p = R.predict_bayes("PBPPTBBPPBPB", glob, None, 60, derived=flag)
        assert abs(sum(p.values()) - 1) < 1e-9
    a = R.backtest_bayes(d, 60, derived=True)
    assert a["ci95"][0] < 0.5 < a["ci95"][1]


def cockroach_bias(seq):
    """바퀴벌레길(3줄 앞과 비교)의 특정 상태에서만 75%로 이어진다."""
    x = R.nontie(seq)
    if len(x) < 6:
        return None
    runs = [r[1] for r in R.runs_of(x)]
    k = R.derived_keys(runs, R.derived_colors(x))[2]
    if k.startswith("rb|") and k.endswith("rr"):
        c = 0.905 * 0.75
        o = 0.905 - c
        return (c, o, 0.095) if x[-1] == "B" else (o, c, 0.095)
    return None


def test_derived_context_tests_fair_and_planted():
    fair = gen_sets(600, seed=102)
    assert R.derived_context_tests(fair, min_n=40)["significant"] == []
    d = gen_sets(900, seed=22, bias_fn=cockroach_bias)
    t = R.derived_context_tests(d, min_n=40)
    assert any(r["j"] == 2 and r["key"].startswith("rb|") and r["key"].endswith("rr") for r in t["significant"])
    assert R.derived_holdout(d, min_n=40)["replicated"] >= 1
