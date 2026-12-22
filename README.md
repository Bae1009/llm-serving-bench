# llm-serving-bench

OpenAI 호환 LLM 서버(vLLM, SGLang 등)의 **동시 사용자 수에 따른 처리량·지연을 측정하고, 요청 시간을 "첫 토큰 전(prefill+대기)"과 "첫 토큰 후(decode)"로 나눠 병목을 찾는** 부하 시험 도구입니다.

> A small, dependency-light load tester for OpenAI-compatible LLM servers. It sweeps concurrency, records TTFT / TPOT / end-to-end latency per request, and splits each request into *time before the first token* vs *decode* to show where capacity is actually lost.

![compare](examples/compare.png)

*위 그림은 GPU 없이 하네스를 검증하기 위한 **모의 서버** 결과입니다(아래 "모의 서버" 참고). 실제 모델 성능이 아닙니다.*

---

## 왜 만들었나

LLM 서빙 구성을 정할 때 가장 흔한 질문은 "배치를 키우면 빨라지나?", "큰 인스턴스 1개와 작은 인스턴스 여러 개 중 무엇이 나은가?"입니다. 평균 처리량만 보면 이 질문에 답하기 어렵습니다.

실무에서 AI 가속기 서버로 LLM·VLM을 서빙하면서 확인한 것은, **입력이 긴 워크로드에서는 포화 시 요청 시간의 대부분이 첫 토큰 전에 쓰인다**는 점이었습니다. 이 경우 decode 배치 슬롯을 늘려도 개선 폭에 상한이 생깁니다. 이 도구는 그 판단을 재현 가능한 방식으로 내리기 위해 처음부터 다시 작성한 것입니다.

## 측정 항목

| 지표 | 정의 |
|---|---|
| TTFT | 요청 전송 → 첫 토큰 수신 (대기열 시간 포함) |
| E2E | 요청 전송 → 스트림 종료 |
| TPOT | (E2E − TTFT) / (출력 토큰 − 1) |
| prefill share | TTFT / E2E. 포화 시 이 값이 높으면 decode 쪽 증설 효과가 작음 |
| req/s, output tok/s | 성공 요청 기준, 해당 동시성 구간의 벽시계 시간으로 나눔 |
| success rate | 오류·타임아웃 포함 성공 비율 (실패도 숨기지 않고 집계) |

부하 모델은 **closed-loop**입니다. 동시성 C에서는 C명의 사용자가 각자 답을 받은 뒤 바로 다음 질문을 보냅니다. 채팅·RAG 트래픽과 가장 비슷하고 포화 지점이 잘 보입니다. 자세한 해석 방법은 [docs/methodology.md](docs/methodology.md)에 정리했습니다.

## 사용법

```bash
pip install -r requirements.txt

# vLLM 예시
vllm serve Qwen/Qwen3-8B --max-num-seqs 32

python -m bench.cli --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B \
    --concurrency 1 4 8 16 32 64 --input-tokens 2000 --output-tokens 256 \
    --duration 120 --label "TP1 bs32" --out results/tp1_bs32

# 두 구성 비교 (예: TP4 x1 vs TP1 x4)
python -m bench.compare results/tp4x1 results/tp1x4 --out results/compare.png
```

출력 (`--out` 폴더):
- `requests.csv`: 요청 단위 원자료
- `summary.csv` / `summary.md`: 동시성별 요약 (p50·p95)
- `summary.png`: 처리량·TTFT p95·prefill share 그래프
- `config.json`: 재현용 실행 조건

옵션:
- `--shared-prefix`: 모든 요청이 같은 긴 앞부분을 공유합니다. prefix caching이나 KV 캐시 재사용 효과를 볼 때 씁니다.
- 출력 길이를 고정하려고 `ignore_eos: true`를 보냅니다. 지원하지 않는 서버에서는 무시됩니다.

## 모의 서버 (GPU 없이 테스트)

`mock_server/`는 모델이 아니라 **연속 배칭 엔진의 시간 모양만 흉내 내는** 서버입니다. 배치 슬롯 수, prefill 속도(토큰/초), decode 한 스텝 시간을 인자로 받습니다.

```bash
python -m mock_server.server --port 8001 --max-num-seqs 4  --prefill-tps 3000
python -m mock_server.server --port 8002 --max-num-seqs 16 --prefill-tps 3000
```

`examples/`의 결과는 입력 1,500토큰·출력 64토큰 조건입니다.

| 동시 16명 | 슬롯 4 | 슬롯 16 |
|---|---|---|
| 출력 tok/s | 56.0 | 76.2 (+36%) |
| TTFT p95 | 16.1 s | 9.9 s |
| 첫 토큰 전 비중 (p50) | 80% | 74% |

슬롯을 4배로 늘려도 처리량은 36%만 올랐습니다. 요청 시간의 70~80%가 여전히 첫 토큰 전(prefill과 대기)에 쓰였기 때문입니다. 이 구간을 줄이려면 decode 배치보다 **prefill 처리량(청크 prefill, 인스턴스 분산, prefix/KV 캐시 재사용)**을 봐야 한다는 결론이 나옵니다.

## 실무에서의 적용 (요약)

이 방법으로 실제 서버에서 내린 판단들입니다. 고객사와 장비 제조사는 밝히지 않습니다.

- **VLM 구성 비교 (4B 비전-언어 모델):** 큰 인스턴스 1개(TP4)와 작은 인스턴스 4개(TP1×4)를 동시 1~100명 조건에서 비교했습니다. 20명 이상에서는 TP1×4가 최대 약 1.3배 높았고, 10명 이하에서는 TP4가 유리했습니다. 포화 시 요청 시간의 73~79%가 첫 토큰 전이라 배치 확대의 상한이 약 26%로 계산됐습니다.
- **27B 모델의 긴 입력:** 3만 토큰 입력의 TTFT 28.5초와 동시 4·8명의 최대 지연(113초·225초)을 prefill 처리량 약 1,050 tok/s로 설명했습니다.
- **배치 설정:** 배치 1 → 32 조정으로 처리량 28배.

## 테스트

```bash
python -m pytest -q
```

## 한계

- 토큰 수는 서버의 usage 응답을 우선 쓰고, 없으면 스트림 청크 수로 셉니다. 청크당 여러 토큰을 보내는 서버에서는 TPOT가 과대 추정될 수 있습니다.
- 입력 길이는 필러 문장 기준의 근사치입니다. 정확한 비교가 필요하면 모델 토크나이저로 보정하세요.
- 클라이언트 쪽 시간이므로 네트워크 지연이 포함됩니다. 서버와 같은 망에서 실행하세요.

## License

MIT
