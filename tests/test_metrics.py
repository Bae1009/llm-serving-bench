from bench.client import RequestResult
from bench.report import summarize
from bench.workload import make_prompt


def test_derived_metrics():
    r = RequestResult(0, 4, 1000, 101, ttft_s=2.0, e2e_s=7.0, ok=True)
    assert r.decode_s == 5.0
    assert abs(r.tpot_s - 0.05) < 1e-9
    assert abs(r.prefill_share - 2 / 7) < 1e-9


def test_failed_request_has_no_ttft_metrics():
    r = RequestResult(0, 4, 1000, 0, ttft_s=None, e2e_s=1.0, ok=False, error="HTTP 500")
    assert r.decode_s is None and r.tpot_s is None and r.prefill_share is None


def test_summary_counts_failures():
    rows = [RequestResult(i, 2, 100, 10, 0.5, 1.0, True).to_row() for i in range(3)]
    rows.append(RequestResult(3, 2, 100, 0, None, 1.0, False, "timeout").to_row())
    s = summarize(rows, {2: 2.0}).iloc[0]
    assert s.requests == 4
    assert abs(s.success_rate - 0.75) < 1e-9
    assert abs(s.req_per_s - 1.5) < 1e-9


def test_prompt_length_scales():
    short, long = make_prompt(200, 1), make_prompt(2000, 1)
    assert len(long) > 5 * len(short)
    assert make_prompt(500, 1) != make_prompt(500, 2)
