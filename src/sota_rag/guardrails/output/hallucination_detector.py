"""mDeBERTa NLI 기반 할루시네이션 탐지.

모델: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
VRAM: ~0.7 GB (FP16)

원리:
    전제 (Premise):   검색된 문서 청크 (출처별로 개별 전제)
    가설 (Hypothesis): LLM이 생성한 답변의 각 문장

    Entailment    → 문서에 근거함 ✅
    Contradiction → 문서와 모순 ❌ → 재생성 또는 경고
    Neutral       → 문서에서 확인 불가 ⚠️ → 확신도 낮음 표시

[개선 사항 - 2026-07-29]
    1. [Critical] zero-shot-classification 파이프라인 오용 수정:
       → AutoModelForSequenceClassification + AutoTokenizer 직접 사용
       → NLI 표준 입력 형식: [CLS] premise [SEP] hypothesis [SEP]
    2. [High] 배치 추론 도입: 문장별 N회 GPU 호출 → 1회 배치 호출로 개선
    3. [Medium] 토큰 기반 절단: context[:1000] 문자 절단 → truncation="only_first" 사용

[개선 사항 - 2026-07-30]
    4. [Critical] 레이블 인덱스 하드코딩 제거:
       → 이전 코드는 인덱스를 {0: contradiction, 1: neutral, 2: entailment}로 가정했으나,
         MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7의 실제 config.json은
         {0: "entailment", 1: "neutral", 2: "contradiction"}으로 정반대 순서.
         이 때문에 근거 있는 답변이 REGENERATE되고 모순되는 답변이 PASS되는
         정반대 판정이 발생했음.
       → load_model()에서 self._model.config.id2label을 직접 읽어 매핑을 구성하도록 수정.
         모델을 교체해도 인덱스 순서에 안전하게 대응.
    5. [Critical] 단일 concatenated 전제 → 청크별 개별 전제로 변경:
       → 이전 코드는 [출처 1]~[출처 N] 청크를 이어붙인 2,500+ 토큰 문자열을 하나의
         premise로 사용했는데, truncation="only_first" + max_length=512 때문에
         사실상 [출처 1]만 남고 나머지는 잘려 나갔음. [출처 3]에만 근거한 문장이
         무조건 neutral(→WARN) 판정을 받는 문제가 있었음.
       → 문장 N개 × 청크 M개 쌍을 배치로 한 번에 추론(여전히 GPU 호출 1회) 후,
         문장별로 전체 청크 중 entailment 최댓값을 취해 판정. 검색된 문서 중
         하나라도 근거가 있으면 grounded로 인정하는 것이 RAG 검증의 올바른 의미론.
    6. [Medium] 문장 분리기를 KoreanNLP 싱글톤(get_korean_nlp())으로 교체:
       → 별도 Kiwi() 인스턴스를 새로 만들지 않고 앱 전역에서 공유하는 인스턴스 재사용.
    7. [Medium] GPU 추론 구간에 threading.Lock 적용:
       → asyncio.to_thread로 동시 요청이 같은 모델 인스턴스에 병렬 진입하는 것을 방지.
    8. [Medium] tokenizer.batch_encode_plus() → 표준 __call__(리스트, 리스트) 방식으로 교체:
       → 최신 tokenizers 라이브러리에서 fast tokenizer에 batch_encode_plus가 없는
         경우가 있어 배치 경로가 항상 예외로 폴백되는 문제가 있었음(성능 저하).
    9. [Critical] NLI 검증 전 인용 태그([출처 N] 등) 제거:
       → 시스템 프롬프트가 LLM에게 항상 "[출처 N]" 형식으로 인용하도록 지시하므로,
         실제 답변 문장은 거의 항상 이 태그를 포함함. 태그를 제거하지 않고 그대로
         가설(hypothesis)로 사용하면 NLI 모델이 "[출처 4]"처럼 전제로 검증 불가능한
         텍스트를 노이즈로 인식해 entailment 점수가 부당하게 낮아짐(neutral로 오판).
         5개 청크 시나리오로 실제 모델에 태워본 결과 확인됨.

[개선 사항 - 2026-08]
   10. [Critical] VRAM 피크 상수화 — 배치 크기를 입력에서 분리:
       → 개선 5에서 도입한 "문장 N개 × 청크 M개를 한 배치에 전부" 방식은 GPU
         호출 횟수는 1회로 줄였지만, 배치에 들어가는 쌍의 개수에 상한이 없어
         VRAM 피크가 답변 길이에 선형 비례했다. 짧은 대화형 답변은 3문장 × 5청크
         = 15쌍인데, 검색된 원문을 그대로 복사하는 유출형 응답은 30문장 × 5청크
         = 150쌍이 되어 한 번의 순전파가 요구하는 메모리가 10배로 뛰었다.
       → PyTorch 캐싱 allocator 는 한 번 예약한 메모리를 empty_cache() 전까지
         드라이버에 반납하지 않으므로, 그런 큰 배치가 **한 번만** 발생해도 그
         피크가 프로세스 수명 내내 점유 상태로 남는다(실측: 이후 요청이 전부
         작아져도 사용량이 내려오지 않음).
       → _run_nli() 에서 nli_batch_size 단위 마이크로배치로 쪼개고 각 결과를
         즉시 CPU 로 옮기도록 변경. 피크가 입력과 무관한 상수가 된다.
         판정 결과는 쪼개기 전과 동일하다(softmax 는 행 단위, 패딩은 마스킹됨).
       → 문장 수 자체에는 상한을 두지 않는다. 문장을 잘라내면 뒤쪽 문장의
         할루시네이션을 조용히 놓치게 되고, llm.max_tokens 가 답변 길이를 이미
         묶고 있어 쌍 개수에는 자연 상한이 있다.

Lazy loading: 첫 호출 시에만 GPU에 로드.
"""

from __future__ import annotations

import gc
import re
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sota_rag.config.settings import OutputGuardrailSettings
from sota_rag.guardrails.base import BaseGuardrail, GuardrailAction, GuardrailResult
from sota_rag.utils.logging import get_logger

if TYPE_CHECKING:
    import torch

    from sota_rag.utils.korean_nlp import KoreanNLP

logger = get_logger(__name__)

# NLI 판정에 필요한 레이블 3종 (인덱스는 모델 config.id2label에서 동적으로 resolve)
_REQUIRED_LABELS = {"entailment", "neutral", "contradiction"}

# 인용 태그 패턴 (CitationVerifier와 동일한 형식): NLI 검증 전 가설 문장에서 제거
_CITATION_TAG_PATTERN = re.compile(r"\[(?:출처|문서|Source|Doc|Ref)\s*\d+\]", re.IGNORECASE)


def _strip_citation_tags(text: str) -> str:
    """NLI 검증 전 인용 태그([출처 N] 등) 제거.

    시스템 프롬프트가 LLM에게 항상 [출처 N] 형식으로 인용하도록 지시하므로,
    태그를 제거하지 않고 그대로 가설(hypothesis)로 사용하면 NLI 모델이 이를
    전제로 검증 불가능한 노이즈로 인식해 entailment 점수가 부당하게 낮아진다.
    """
    return _CITATION_TAG_PATTERN.sub("", text).strip()


@dataclass
class SentenceVerification:
    """개별 문장 검증 결과."""

    sentence: str
    label: str          # entailment | contradiction | neutral
    confidence: float
    is_grounded: bool   # 문서에 근거하는지 여부


class HallucinationDetector(BaseGuardrail):
    """NLI 기반 할루시네이션 탐지기.

    답변을 문장 단위로 분리 후, 검색된 청크 각각을 개별 전제로 하여
    문장 × 청크 조합을 배치 NLI 검증. 문장별로 청크 중 entailment 최댓값을 취함
    (검색된 문서 중 하나라도 근거가 있으면 grounded로 판정).
    """

    def __init__(self, settings: OutputGuardrailSettings) -> None:
        self.settings = settings
        self._tokenizer = None
        self._model = None
        self._korean_nlp: "KoreanNLP | None" = None
        self._label_idx: dict[str, int] | None = None
        self._lock = threading.Lock()

        # 생성자에서 즉시 로드
        self.load_model()

    def load_model(self) -> None:
        """NLI 모델 및 토크나이저 로드.

        [개선] pipeline() 대신 AutoTokenizer + AutoModelForSequenceClassification 직접 로드.
        NLI 표준 입력 형식(premise, hypothesis 쌍)을 올바르게 처리하기 위함.
        [개선] 레이블 인덱스를 하드코딩하지 않고 모델 config.id2label에서 동적으로 resolve.
        [개선] 문장 분리기는 앱 전역 KoreanNLP 싱글톤을 재사용 (중복 Kiwi 인스턴스 방지).
        """
        logger.info(
            "hallucination_detector_loading",
            model=self.settings.hallucination_model,
            device=self.settings.hallucination_device,
        )
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            is_cuda_avail = torch.cuda.is_available()
            device = self.settings.hallucination_device
            if device.startswith("cuda") and not is_cuda_avail:
                logger.warning("hallucination_cuda_not_available_fallback_to_cpu", target_device=device)
                device = "cpu"

            torch_dtype = torch.float16 if is_cuda_avail else torch.float32

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.settings.hallucination_model
            )

            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.settings.hallucination_model,
                torch_dtype=torch_dtype,
            ).to(device).eval()

            # 레이블 인덱스를 모델 config에서 동적으로 resolve (하드코딩 금지)
            raw_id2label = self._model.config.id2label or {}
            id2label = {str(label).lower(): int(idx) for idx, label in raw_id2label.items()}
            if not _REQUIRED_LABELS.issubset(id2label):
                raise ValueError(
                    f"모델 config.id2label에 필수 레이블이 없습니다: {id2label} "
                    f"(필요: {sorted(_REQUIRED_LABELS)})"
                )
            self._label_idx = id2label

            # 문장 분리용 KoreanNLP (앱 전역 싱글톤 재사용)
            from sota_rag.utils.korean_nlp import get_korean_nlp

            self._korean_nlp = get_korean_nlp()
            logger.info("hallucination_detector_loaded", label_idx=self._label_idx)
        except Exception as e:
            logger.error("hallucination_detector_load_failed", error=str(e))
            self._tokenizer = None
            self._model = None
            self._korean_nlp = None
            self._label_idx = None

    def unload_model(self) -> None:
        """GPU 메모리 해제.

        _korean_nlp는 앱 전역 싱글톤이므로 여기서 해제하지 않음.
        """
        if self._model is not None:
            import torch

            with self._lock:
                del self._model
                del self._tokenizer
                self._model = None
                self._tokenizer = None
                self._label_idx = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            logger.info("hallucination_detector_unloaded")

    def _split_sentences(self, text: str) -> list[str]:
        """텍스트를 문장 단위로 분리 (KoreanNLP 싱글톤 재사용)."""
        if self._korean_nlp is None:
            # 폴백: 마침표 기준 분리
            import re
            return [s.strip() for s in re.split(r"[.!?]\s+", text) if s.strip()]
        try:
            return self._korean_nlp.split_sentences(text)
        except Exception:
            import re
            return [s.strip() for s in re.split(r"[.!?]\s+", text) if s.strip()]

    def _aggregate_chunk_probs(self, sentence: str, chunk_probs: "torch.Tensor") -> SentenceVerification:
        """여러 청크에 대한 NLI 확률(shape: (M청크, 3))을 집계하여 최종 판정.

        entailment 최댓값 우선: 검색된 문서 청크 중 하나라도 문장을 뒷받침하면
        grounded로 판정한다(RAG는 여러 출처 중 하나만 근거가 있어도 충분하므로
        OR 의미론이 맞다). 어느 청크도 entailment 임계값을 넘지 못하면 그 다음
        contradiction 최댓값을 확인한다.

        Args:
            sentence: 검증한 가설 문장
            chunk_probs: shape (M, 3) 소프트맥스 확률 텐서 (M = 청크 수)

        Returns:
            SentenceVerification
        """
        entail_idx = self._label_idx["entailment"]
        neutral_idx = self._label_idx["neutral"]
        contra_idx = self._label_idx["contradiction"]

        entailment_scores = chunk_probs[:, entail_idx]
        neutral_scores = chunk_probs[:, neutral_idx]
        contradiction_scores = chunk_probs[:, contra_idx]

        max_entailment = entailment_scores.max().item()
        max_contradiction = contradiction_scores.max().item()

        if max_entailment >= self.settings.entailment_threshold:
            label = "entailment"
            is_grounded = True
            confidence = max_entailment
        elif max_contradiction >= self.settings.contradiction_threshold:
            label = "contradiction"
            is_grounded = False
            confidence = max_contradiction
        else:
            label = "neutral"
            is_grounded = False
            confidence = max(max_entailment, max_contradiction, neutral_scores.max().item())

        return SentenceVerification(
            sentence=sentence,
            label=label,
            confidence=confidence,
            is_grounded=is_grounded,
        )

    def _run_nli(self, premises: list[str], hypotheses: list[str]) -> "torch.Tensor":
        """(전제, 가설) 쌍 목록을 고정 크기 마이크로배치로 나눠 NLI 확률을 계산한다.

        [2026-08 신설 — VRAM 피크 상수화]
            이전 구현은 문장 N개 × 청크 M개를 **한 배치에 전부** 넣어 순전파했다.
            개별 쌍은 max_length 로 잘리지만 배치에 몇 쌍이 들어가는지는 상한이
            없어서, 답변이 길어질수록(특히 검색된 원문을 그대로 복사하는 유출형
            응답) VRAM 피크가 선형으로 커졌다. 짧은 대화형 답변은 15쌍인데
            원문 유출 응답은 150쌍이 되는 식이다.

            PyTorch 캐싱 allocator 는 한 번 예약한 메모리를 empty_cache() 전까지
            드라이버에 돌려주지 않으므로, 큰 배치가 **한 번만** 발생해도 그 피크가
            프로세스 수명 내내 점유 상태로 남는다. 그래서 사후 반납이 아니라
            피크 자체를 상수로 묶어야 한다.

            고정 크기(nli_batch_size)로 쪼개면 피크가 입력과 무관해진다.

        [2026-08 속도 보정]
            초판은 마이크로배치마다 `.cpu()`를 호출해 매 순전파 뒤에 GPU 동기화를
            강제했다. 그런데 VRAM 을 잡아먹는 건 순전파 중간의 어텐션·FFN
            활성화값이고, 이건 `with torch.no_grad()` 블록을 빠져나오는 즉시
            참조가 끊겨 자동 해제된다 — 결과 확률 텐서 자체는 (batch, 3) 크기라
            GPU 에 몇 개 쌓여 있어도 무시할 수준이다. 즉 매번 동기화할 VRAM 상의
            이유가 없었다. 그래서 결과는 GPU 에 그대로 쌓아두고, CPU 전송(=동기화)
            은 루프가 끝난 뒤 **한 번만** 한다. 짧은 답변(마이크로배치 1회)은
            원래도 영향이 없고, 긴 답변에서만 체감되던 반복 동기화 오버헤드가
            이걸로 N회 → 1회로 줄어든다.

            (`.cpu(non_blocking=True)` 는 시도하지 않았다 — 목적지가 pinned
            memory 일 때만 실제로 비동기이고, `.cpu()` 가 매번 새로 할당하는
            텐서는 pinned 가 아니라 사실상 그대로 블로킹이라 의미가 없다.)

        판정 결과는 쪼개기 전과 동일하다 — softmax 는 행 단위이고 패딩 위치는
        어텐션 마스크로 무시되므로, 배치 경계는 확률값에 영향을 주지 않는다.

        Args:
            premises: 전제(검색된 문서 청크) 리스트.
            hypotheses: 가설(답변 문장) 리스트. premises 와 길이가 같아야 한다.

        Returns:
            torch.Tensor: shape (len(premises), 3) CPU 소프트맥스 확률 텐서.
        """
        import torch

        batch_size = max(1, int(self.settings.nli_batch_size))
        max_length = int(self.settings.nli_max_length)
        prob_chunks: list["torch.Tensor"] = []

        for start in range(0, len(premises), batch_size):
            end = start + batch_size
            inputs = self._tokenizer(
                premises[start:end],
                hypotheses[start:end],
                return_tensors="pt",
                truncation="only_first",
                max_length=max_length,
                padding=True,
            ).to(self._model.device)

            with torch.no_grad():
                logits = self._model(**inputs).logits
                # GPU에 그대로 둔다 — 결과는 (batch, 3)짜리 작은 텐서라 CPU 전송을
                # 매번 기다릴 필요가 없다. 활성화값(진짜 VRAM 소비 주체)은 이
                # 블록을 벗어나는 순간 이미 해제된다.
                prob_chunks.append(torch.softmax(logits, dim=-1).float())

            # 다음 마이크로배치가 같은 블록을 재사용하도록 참조를 즉시 끊는다.
            del inputs, logits

        if not prob_chunks:
            return torch.empty((0, 3))
        # 동기화(CPU 전송)는 여기서 딱 한 번만 발생한다.
        return torch.cat(prob_chunks, dim=0).cpu()

    def verify_sentence_against_contexts(
        self, contexts: list[str], sentence: str
    ) -> SentenceVerification:
        """단일 문장을 여러 컨텍스트 청크 각각에 대해 NLI 검증 후 집계.

        배치 추론이 실패했을 때의 순차 폴백 경로로도 사용됨.

        Args:
            contexts: 검색된 문서 청크 텍스트 리스트 (전제 후보들)
            sentence: 검증할 LLM 답변 문장 (가설)

        Returns:
            SentenceVerification
        """
        if self._model is None or self._tokenizer is None or not contexts:
            return SentenceVerification(
                sentence=sentence,
                label="neutral",
                confidence=0.0,
                is_grounded=False,
            )

        try:
            hypothesis = _strip_citation_tags(sentence)
            with self._lock:
                chunk_probs = self._run_nli(list(contexts), [hypothesis] * len(contexts))

            return self._aggregate_chunk_probs(sentence, chunk_probs)

        except Exception as e:
            logger.error("sentence_verification_error", error=str(e))
            return SentenceVerification(
                sentence=sentence,
                label="neutral",
                confidence=0.0,
                is_grounded=False,
            )

    def verify_answer(self, contexts: list[str], answer: str) -> list[SentenceVerification]:
        """전체 답변의 모든 문장을, 청크별 개별 전제로 배치 검증.

        [개선] 문장별 순차 추론(N회 GPU 호출) → 배치 추론(1회 GPU 호출)으로 교체.
        [개선] 단일 concatenated 전제 → 문장 N개 × 청크 M개 쌍을 한 번에 배치 추론
        (여전히 GPU 호출 1회) 후 문장별 entailment 최댓값 집계.

        Args:
            contexts: 검색된 문서 청크 텍스트 리스트 (전제 후보들)
            answer: LLM 생성 답변

        Returns:
            각 문장의 SentenceVerification 리스트
        """
        sentences = self._split_sentences(answer)
        if not sentences:
            return []

        if self._model is None or self._tokenizer is None or not contexts:
            return [
                SentenceVerification(
                    sentence=sent,
                    label="neutral",
                    confidence=0.0,
                    is_grounded=False,
                )
                for sent in sentences
            ]

        try:
            # 문장 N개 × 청크 M개 조합을 고정 크기 마이크로배치로 나눠 추론.
            # 가설 텍스트는 인용 태그를 제거한 버전 사용 (원본 sentences는 결과 리포팅에 그대로 사용)
            num_contexts = len(contexts)
            hypotheses = [_strip_citation_tags(sent) for sent in sentences]
            pairs = [(ctx, hyp) for hyp in hypotheses for ctx in contexts]

            with self._lock:
                all_probs = self._run_nli(
                    [p[0] for p in pairs],
                    [p[1] for p in pairs],
                )  # shape (N*M, 3), CPU

            results = []
            for i, sent in enumerate(sentences):
                chunk_probs = all_probs[i * num_contexts : (i + 1) * num_contexts]  # (M, 3)
                results.append(self._aggregate_chunk_probs(sent, chunk_probs))
            return results

        except Exception as e:
            logger.error("batch_verification_error", error=str(e))
            # 배치 실패 시 문장별 순차 추론으로 폴백
            logger.warning("falling_back_to_sequential_inference")
            return [self.verify_sentence_against_contexts(contexts, sent) for sent in sentences]

    def check(self, text: str, **kwargs) -> GuardrailResult:
        """답변 전체를 검사.

        Args:
            text: LLM 생성 답변
            **kwargs:
                context_documents (list[str]): 검색된 문서 청크 텍스트 리스트 (권장).
                    각 청크가 개별 전제로 사용되며, 문장별로 청크 중 entailment
                    최댓값을 취해 판정한다.
                context (str): 단일 컨텍스트 문자열 (context_documents가 없을 때
                    폴백으로 사용되며 단일 청크로 취급됨).

        판정 로직:
            1. 답변을 문장 단위로 분리
            2. 문장 × 청크 조합을 배치 NLI 판정 (1회 GPU 호출)
            3. contradiction 문장이 1개라도 있으면 → REGENERATE
            4. neutral 문장이 1개라도 있으면(entailment와 섞여 있어도) → WARN
            5. 모두 entailment (neutral·contradiction 없음) → PASS

        Returns:
            GuardrailResult
        """
        context_documents: list[str] | None = kwargs.get("context_documents")
        if not context_documents:
            context = kwargs.get("context", "")
            context_documents = [context] if context else []

        if not context_documents:
            return GuardrailResult(
                action=GuardrailAction.WARN,
                confidence=0.5,
                reason="컨텍스트가 제공되지 않아 할루시네이션 검증을 수행할 수 없습니다.",
            )

        if self._model is None or self._tokenizer is None:
            return GuardrailResult(
                action=GuardrailAction.WARN,
                confidence=0.0,
                reason="할루시네이션 탐지기가 로드되지 않아 검증을 건너뜁니다.",
            )

        verifications = self.verify_answer(context_documents, text)
        if not verifications:
            return GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason="검증할 문장이 없습니다.",
            )

        contradiction_sents = [v for v in verifications if v.label == "contradiction"]
        neutral_sents = [v for v in verifications if v.label == "neutral"]
        entailment_sents = [v for v in verifications if v.label == "entailment"]

        logger.info(
            "hallucination_check_result",
            total=len(verifications),
            entailment=len(entailment_sents),
            neutral=len(neutral_sents),
            contradiction=len(contradiction_sents),
        )

        if contradiction_sents:
            return GuardrailResult(
                action=GuardrailAction.REGENERATE,
                confidence=max(v.confidence for v in contradiction_sents),
                reason=f"문서와 모순되는 문장 {len(contradiction_sents)}개 탐지. 답변을 재생성합니다.",
                details={
                    "contradiction_sentences": [v.sentence for v in contradiction_sents],
                    "entailment_count": len(entailment_sents),
                },
            )
        elif neutral_sents:
            # [2026-07-30 수정] 기존에는 "entailment_sents가 하나도 없을 때만" WARN이었음.
            # 즉 5문장 중 1문장만 entailment이고 나머지 4문장이 neutral(근거 불확실)이어도
            # else 분기로 빠져 PASS("답변이 제공된 문서에 근거합니다")가 반환되는 버그가 있었음.
            # neutral 문장이 하나라도 있으면(entailment와 섞여 있어도) WARN으로 판정해야
            # docstring의 "모두 entailment → PASS" 의도와 실제 동작이 일치함.
            return GuardrailResult(
                action=GuardrailAction.WARN,
                confidence=0.5,
                reason="답변의 일부 내용이 제공된 문서에서 확인되지 않습니다. 신중하게 참고하세요.",
                details={"neutral_count": len(neutral_sents), "entailment_count": len(entailment_sents)},
            )
        else:
            return GuardrailResult(
                action=GuardrailAction.PASS,
                confidence=1.0,
                reason="답변이 제공된 문서에 근거합니다.",
                details={"entailment_count": len(entailment_sents)},
            )
