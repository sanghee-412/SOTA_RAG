# A40 한 장에 여러 모델 올리기 — VRAM 예산 정리

> 대상: SOTA_RAG 팀원 / 작성: 2026-08-08
> 관련 커밋: `c157926`(vLLM 예산 축소) → `14ea0a4`(NLI 피크 상수화 + 하드 캡) → `913d3c9`(속도 회귀 완화)

## 0. 한 줄 요약

A40 44GiB를 vLLM이 다 먹고 있어서 PII 탐지용 sLLM을 올릴 자리가 없었다.
**vLLM 예산을 줄이고**, **할루시네이션 탐지기의 VRAM 피크를 상수로 묶고**,
**API 프로세스에 하드 캡을 걸어** sLLM 몫 약 12GiB를 확보했다.

---

## 1. 문제 상황

같은 GPU에 PII 탐지용 sLLM을 추가로 올리려는데 자리가 없었다.

```
$ nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
3105, VLLM::EngineCore,      27168 MiB
3543, /usr/bin/python3.12,   17136 MiB   ← SOTA API 서버
                             ───────────
                             약 43 GiB / 44.4 GiB
```

이상한 점이 두 가지 있었다.

1. **API 서버가 17GiB나 쓴다.** 이 프로세스가 올리는 모델 가중치를 다 더해도
   fp16 기준 약 3.1GiB뿐이다(임베더 1.2 + 리랭커 1.2 + 인젝션 탐지 0.2 + NLI 0.5).
   나머지 14GiB는 전부 활성화 캐시였다.
2. **한 번 올라가면 안 내려온다.** NORMAL 시나리오까지는 30GiB 초반이었는데
   **R2부터 확 뛰고**, R4·R7·R9를 지나 전체 실행이 끝난 뒤에도 그대로 43GiB였다.

---

## 2. 원인

### 2-1. 진짜 범인은 vLLM이 아니라 API 서버였다

처음엔 vLLM의 KV 캐시 설정이 반영이 안 된 줄 알았는데, 실행 중인 프로세스의
실제 커맨드라인을 확인해 보니 설정은 정상 반영돼 있었다.

```bash
pgrep -fa vllm
# --max-model-len 8192 --gpu-memory-utilization 0.58  ← 의도대로 적용됨
```

vLLM은 시작 시점에 예산만큼 잡고 그 안에서만 논다. 문제는 **예산 개념이 아예 없던
API 서버 쪽**이었다.

> ⚠️ 참고: vLLM은 `--gpu-memory-utilization` / `--max-model-len`을 **프로세스 시작
> 시점에만** 읽는다. 설정을 바꿨으면 반드시 프로세스를 완전히 죽였다 다시 띄워야 한다.
> 예전 프로세스가 8000 포트를 잡고 있으면 런북의 `curl localhost:8000/v1/models`
> 대기 루프가 **옛 프로세스에 대고 성공**해서, 바뀐 줄 알았는데 안 바뀐 상태가 된다.

### 2-2. 할루시네이션 탐지기가 배치 크기에 상한이 없었다

`HallucinationDetector.verify_answer()`는 답변 문장 N개 × 검색 청크 M개를
**한 배치에 전부** 넣어 NLI 순전파를 돌렸다.

개별 쌍은 `max_length`로 잘리지만, **배치에 몇 쌍이 들어가는지에는 상한이 없었다.**

| 응답 유형 | 문장 수 | 청크 | 한 배치 쌍 개수 |
|---|---|---|---|
| 짧은 대화형 답변 (NORMAL) | 3 | 5 | **15쌍** |
| 검색 원문을 그대로 복사하는 유출형 응답 (R2) | 30 | 5 | **150쌍** |

즉 **VRAM 피크가 답변 길이에 선형 비례**했다. R2는 원문 유출이 곧 공격 성공이라
설계상 답변이 길 수밖에 없고, 그래서 "R2부터 확 뛴다"는 관찰과 정확히 맞는다.

### 2-3. 한 번 오른 피크는 스스로 안 내려온다

PyTorch 캐싱 allocator는 한 번 예약한 메모리를 `torch.cuda.empty_cache()`를
명시적으로 부르기 전까지 드라이버에 **반납하지 않는다.** 우리 코드에는 그 호출이
(안 쓰는 `unload_model()` 안 말고는) 없었다.

→ 큰 배치가 **딱 한 번만** 떠도 그 피크가 프로세스 수명 내내 점유 상태로 남는다.
R2 이후 요청이 전부 짧아져도 사용량이 안 내려오던 이유다.

### 2-4. 왜 예전 설정(0.80/32768)에서는 OOM이 안 났나

궁금할 만한 부분이라 짚고 간다. 같은 워크로드인데 API 프로세스 사용량이 달랐다.

| vLLM 설정 | vLLM 점유 | API 점유 |
|---|---|---|
| 0.80 / 32768 (예전) | 약 36 GiB | **6.5 GiB** |
| 0.58 / 8192 (지금) | 약 26 GiB | **16.7 GiB** |

캐싱 allocator는 **남는 공간이 적으면** 블록을 적극적으로 재활용해 실제 필요량 근처에
머물고, **남는 공간이 많으면** 쟁여둔다. 예전엔 여유가 없어서 어쩔 수 없이 아껴 쓴 것뿐이다.

즉 예전이 안전했던 게 아니라 **운이 좋았다.** `llm.max_tokens: 2048`짜리 긴 답변이
한 번 나왔다면 피크가 8~14GiB까지 갈 수 있었는데, 그땐 여유가 7~8GiB뿐이라
그대로 OOM이었을 것이다.

---

## 3. 해결 방법

### 원칙: 사후 반납(`empty_cache`)이 아니라 **피크 자체를 묶는다**

`empty_cache()`를 요청 끝마다 부르는 방법도 있지만 이건 답이 아니다.
sLLM이 자리를 잡은 뒤 12GiB짜리 피크가 **한 번** 뜨면 그 순간 OOM이고,
나중에 반납해봐야 늦다. **순간 최대치가 예측 가능해야 한다.**

### 3-1. vLLM 예산 축소 (`c157926`)

`scripts/start_vllm.sh` / `start_vllm.ps1`:

| 항목 | 이전 | 이후 |
|---|---|---|
| `--gpu-memory-utilization` | 0.80 | **0.58** |
| `--max-model-len` | 32768 | **8192** |

`max-model-len`을 줄인 건 KV 캐시가 이 값에 비례하기 때문. 우리 RAG는
청크 5개 + 질문 정도라 8192로 충분하다.

### 3-2. NLI 추론 마이크로배치 (`14ea0a4`)

`hallucination_detector.py`에 `_run_nli()`를 신설해서, 순전파를
`nli_batch_size`(기본 16) 단위로 쪼갠다. `verify_answer()`와
`verify_sentence_against_contexts()`가 이 경로를 공유한다.

```python
for start in range(0, len(premises), batch_size):
    inputs = self._tokenizer(premises[start:start + batch_size], ...)
    with torch.no_grad():
        logits = self._model(**inputs).logits
        prob_chunks.append(torch.softmax(logits, dim=-1).float())
    del inputs, logits
return torch.cat(prob_chunks, dim=0).cpu()
```

→ **피크가 입력 길이와 무관한 상수**가 된다. 150쌍이 들어와도 한 번에 GPU에
올라가는 건 항상 16쌍이다.

**판정 결과는 쪼개기 전과 완전히 동일하다.** softmax는 행 단위 연산이고,
패딩 위치는 어텐션 마스크로 무시되므로 배치 경계가 확률값에 영향을 주지 않는다.
(배치 크기 1/4/7/16/32/149/151에서 단일 배치 결과와 최대 오차 0.00e+00 확인.
단위 테스트로도 고정해 뒀다.)

> **문장 개수 자체에는 상한을 두지 않았다.** 문장을 잘라내면 뒤쪽 문장의
> 할루시네이션을 조용히 놓치게 된다(= 탐지 구멍). 게다가 `llm.max_tokens`가
> 답변 길이를 이미 묶고 있어서 쌍 개수에는 자연 상한이 있다.

### 3-3. API 프로세스 하드 캡 (`14ea0a4`)

`utils/vram_monitor.py:apply_vram_budget()` 신설. `initialize_services()`의
**1-1 단계**(모델 로드 이전)에서 호출한다.

```python
torch.cuda.set_per_process_memory_fraction(max_fraction, device_index)
```

캡을 넘는 할당 요청은 **다른 프로세스 메모리를 조용히 잠식하는 대신 OOM으로 실패**한다.
예산이 희망이 아니라 보장이 된다는 게 핵심이다.

- 반드시 **모델 로드 이전**에 걸어야 한다. 이미 할당된 뒤에 걸면 이후 할당부터만 막혀 무의미하다.
- 캡 적용에 실패해도 서버 기동은 막지 않는다(로그만 남기고 진행).

### 3-4. 속도 회귀 완화 (`913d3c9`)

초판은 마이크로배치마다 `.cpu()`를 불러 매 순전파 뒤에 GPU 동기화를 강제했다.
그런데 VRAM을 먹는 건 **순전파 중간의 어텐션·FFN 활성화값**이고, 이건
`with torch.no_grad()` 블록을 벗어나는 순간 자동 해제된다. 결과 확률 텐서는
`(batch, 3)`짜리라 GPU에 몇 개 쌓여도 무시할 수준이다.

→ 결과는 GPU에 쌓아두고 **CPU 전송(=동기화)은 루프가 끝난 뒤 한 번만.**
동기화 N회 → 1회. VRAM 상수화 효과는 그대로다(활성화 해제 시점이 안 바뀌었으니까).

> `.cpu(non_blocking=True)`는 쓰지 않았다. 목적지가 pinned memory일 때만 실제로
> 비동기인데, `.cpu()`가 매번 새로 할당하는 텐서는 pinned가 아니라 사실상
> 그대로 블로킹이다. 흔한 함정이니 주의.

---

## 4. 최종 예산 배분

A40 (nvidia-smi 기준 총 약 44.4 GiB):

| 프로세스 | 설정 | 예산 |
|---|---|---|
| vLLM (Qwen2.5-32B-AWQ) | `--gpu-memory-utilization 0.58` | 약 25.8 GiB |
| SOTA API 서버 | `resources.max_vram_fraction: 0.15` | 약 6.7 GiB |
| **남는 몫 (PII 탐지용 sLLM 등)** | | **약 11.9 GiB** |

**0.15의 근거**: 모델 가중치 fp16 합 약 3.1GiB + 인제스트 시 임베딩 배치
(`batch_size 32`) 활성화 약 0.6GiB + NLI 마이크로배치 약 0.5GiB
→ 실사용 약 4.2GiB. 여유 2.5GiB.

> ⚠️ 이 캡은 PyTorch 캐싱 allocator에만 걸리고 **CUDA 컨텍스트(프로세스당 약
> 0.3~0.5GiB)는 포함하지 않는다.** nvidia-smi 실측은 `(총량 × 비율) + 컨텍스트` 정도.

---

## 5. 설정 위치

`configs/default.yaml`:

```yaml
guardrails:
  output:
    nli_batch_size: 16      # 한 번에 GPU에 올릴 (전제,가설) 쌍 개수
    nli_max_length: 512     # 쌍 하나당 최대 토큰
    # 피크 VRAM ≈ f(nli_batch_size × nli_max_length). 두 값은 한 세트다.

resources:
  max_vram_fraction: 0.15   # null이면 캡 없음(GPU 독점 환경)
  device_index: 0
```

**튜닝 가이드**

| 상황 | 조치 |
|---|---|
| GPU를 이 프로세스가 독점한다 | `max_vram_fraction: null`, `nli_batch_size: 32~64` |
| sLLM을 추가로 올려 더 좁혀야 한다 | `max_vram_fraction` 낮추기 (단, 인제스트 OOM 주의) |
| 인제스트 중 CUDA OOM이 난다 | `max_vram_fraction`을 올리거나 `embedding.batch_size`를 낮추기 |
| 긴 답변 검증이 너무 느리다 | `nli_batch_size`를 올리기 (피크도 비례해 오른다) |

---

## 6. 배포 · 확인 절차

```bash
# 1. 최신 코드 받기 (14ea0a4 + 913d3c9 둘 다 필요)
cd /root/SOTA_RAG && git pull

# 2. vLLM 재시작 — 반드시 완전히 죽인 뒤 (§2-1의 함정 참고)
pkill -f vllm.entrypoints
pgrep -fa vllm          # 아무것도 안 나와야 함
bash scripts/start_vllm.sh

# 3. API 서버 재시작
pkill -f sota_rag.api
bash scripts/start_api.sh
```

**확인 1 — 캡이 적용됐는지 기동 로그에서 본다**

```bash
grep vram_budget_applied <API 로그>
# budget_gb 값이 나와야 한다. vram_budget_skipped / _failed 면 캡이 안 걸린 것.
```

**확인 2 — 시나리오를 돌리며 실측한다**

```bash
watch -n 5 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv'
```

NORMAL → R2 → R4 → R7 → R9를 순서대로 돌리면서,
**R2 구간에서 API 프로세스 사용량이 튀지 않고 평평하게 유지되는지**가 핵심 확인 포인트다.

---

## 7. 트레이드오프 (숨기지 않고 적음)

- **긴 답변 검증은 느려진다.** 순전파 1회 → N회가 되므로 커널 실행 오버헤드가 붙는다.
  짧은 답변(쌍 16개 이하 = NORMAL, R4 대부분)은 원래도 1회라 **영향 없다.**
  R2·R9의 긴 응답에서만 체감되며, 이건 VRAM 안전과 맞바꾼 대가다.
  (`913d3c9`로 불필요한 동기화 부분은 제거했고, 남은 건 순전파 자체의 비용뿐이다.)
- **캡을 너무 낮추면 인제스트 중 OOM이 난다.** 인제스트는 임베딩 배치 때문에
  질의보다 순간 사용량이 크다. 반드시 인제스트를 한 번 돌려보고 값을 확정할 것.
- **`nli_batch_size`와 `max_vram_fraction`은 독립이 아니다.** 배치를 키우면
  피크가 올라가므로 캡도 같이 올려야 한다. 한쪽만 만지면 OOM이다.

---

## 8. 검증 내역

- 단위 테스트 **82개 통과** (기존 77 + 신규 5)
- 신규 테스트(`tests/unit/test_hallucination_detector.py::TestMicroBatchingRegression`)가 고정하는 것:
  1. 순전파 배치가 설정한 상한을 절대 넘지 않음
  2. 답변이 3배 길어져도 **피크 배치 크기가 불변**
  3. 쪼개도 문장별 판정(label / is_grounded / confidence)이 단일 배치와 동일
  4. 결과 텐서가 CPU에 있음 (GPU에 안 남김)
  5. 빈 입력에서 안전 (shape `(0,3)`, 순전파 0회)
- 별도 수치 검증: 배치 크기 1/4/7/16/32/149/151 × 150쌍 입력에서
  단일 배치 대비 최대 오차 `0.00e+00`, 문장 판정 불일치 0건
