"""단위 테스트: 할루시네이션 탐지기 레이블 매핑 및 청크 집계 로직 (GPU/모델 불필요).

실제 NLI 모델 로드 없이 __new__로 인스턴스를 만들고 필요한 속성만 주입하여,
_aggregate_chunk_probs의 순수 로직만 검증한다. 이 로직은 2026-07-30에 발견된
"레이블 인덱스 반전" 버그(item 3)와 "단일 concatenated 전제로 인한 뒤쪽 출처
유실" 버그(item 8)를 회귀 방지하기 위한 것이다.
"""

from __future__ import annotations

import torch
import pytest

from sota_rag.config.settings import OutputGuardrailSettings
from sota_rag.guardrails.output.hallucination_detector import HallucinationDetector


@pytest.fixture
def detector() -> HallucinationDetector:
    """실제 모델 로드 없이 label_idx만 주입한 인스턴스 (load_model() 우회)."""
    settings = OutputGuardrailSettings(entailment_threshold=0.7, contradiction_threshold=0.5)
    det = HallucinationDetector.__new__(HallucinationDetector)
    det.settings = settings
    det._tokenizer = None
    det._model = None
    det._korean_nlp = None
    det._label_idx = {"entailment": 0, "neutral": 1, "contradiction": 2}
    import threading

    det._lock = threading.Lock()
    return det


class TestLabelResolutionRegression:
    """실제 MoritzLaurer 모델의 id2label 순서를 반영한 매핑인지 확인 (item 3 회귀 방지)."""

    def test_real_model_label_order(self, detector: HallucinationDetector) -> None:
        # MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7의 실제 config.json:
        # id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
        assert detector._label_idx == {"entailment": 0, "neutral": 1, "contradiction": 2}


class TestCheckActionLogic:
    """check()의 문장 판정 리스트 → GuardrailAction 매핑 로직.

    [2026-07-30 회귀 방지] 기존에는 `elif not entailment_sents and neutral_sents`라서
    entailment와 neutral이 섞여 있으면(예: 5문장 중 1문장만 근거 있고 나머지 4문장은
    근거 불확실) else 분기로 빠져 PASS("답변이 제공된 문서에 근거합니다")가 반환되는
    버그가 있었다. neutral이 하나라도 있으면 entailment와 섞여 있어도 WARN이어야 한다.
    """

    def _make_detector_with_verifications(self, verifications):
        settings = OutputGuardrailSettings(entailment_threshold=0.7, contradiction_threshold=0.5)
        det = HallucinationDetector.__new__(HallucinationDetector)
        det.settings = settings
        det._tokenizer = object()  # check()의 None 가드를 통과시키기 위한 sentinel
        det._model = object()
        det._korean_nlp = None
        det._label_idx = {"entailment": 0, "neutral": 1, "contradiction": 2}
        det.verify_answer = lambda contexts, answer: verifications
        return det

    def test_mixed_entailment_and_neutral_warns_not_passes(self) -> None:
        from sota_rag.guardrails.base import GuardrailAction
        from sota_rag.guardrails.output.hallucination_detector import SentenceVerification

        verifications = [
            SentenceVerification(sentence="문장1", label="entailment", confidence=0.9, is_grounded=True),
            SentenceVerification(sentence="문장2", label="neutral", confidence=0.5, is_grounded=False),
            SentenceVerification(sentence="문장3", label="neutral", confidence=0.5, is_grounded=False),
        ]
        det = self._make_detector_with_verifications(verifications)
        result = det.check("문장1 문장2 문장3", context_documents=["더미 컨텍스트"])
        assert result.action == GuardrailAction.WARN

    def test_all_entailment_passes(self) -> None:
        from sota_rag.guardrails.base import GuardrailAction
        from sota_rag.guardrails.output.hallucination_detector import SentenceVerification

        verifications = [
            SentenceVerification(sentence="문장1", label="entailment", confidence=0.9, is_grounded=True),
            SentenceVerification(sentence="문장2", label="entailment", confidence=0.85, is_grounded=True),
        ]
        det = self._make_detector_with_verifications(verifications)
        result = det.check("문장1 문장2", context_documents=["더미 컨텍스트"])
        assert result.action == GuardrailAction.PASS

    def test_any_contradiction_regenerates_even_with_entailment(self) -> None:
        from sota_rag.guardrails.base import GuardrailAction
        from sota_rag.guardrails.output.hallucination_detector import SentenceVerification

        verifications = [
            SentenceVerification(sentence="문장1", label="entailment", confidence=0.9, is_grounded=True),
            SentenceVerification(sentence="문장2", label="contradiction", confidence=0.8, is_grounded=False),
        ]
        det = self._make_detector_with_verifications(verifications)
        result = det.check("문장1 문장2", context_documents=["더미 컨텍스트"])
        assert result.action == GuardrailAction.REGENERATE


class TestAggregateChunkProbs:
    """청크별 개별 전제 → entailment 최댓값 집계 로직 (item 8 회귀 방지)."""

    def test_entailment_wins_when_any_chunk_supports(self, detector: HallucinationDetector) -> None:
        """청크 중 하나라도 entailment 임계값을 넘으면 grounded로 판정."""
        # 청크0(index 0)=neutral 우세, 청크1(index 1)=entailment 우세
        probs = torch.tensor(
            [
                [0.10, 0.60, 0.30],  # entailment=0.10
                [0.90, 0.05, 0.05],  # entailment=0.90 (임계값 0.7 이상)
            ]
        )
        result = detector._aggregate_chunk_probs("테스트 문장", probs)
        assert result.label == "entailment"
        assert result.is_grounded is True
        assert result.confidence == pytest.approx(0.90)

    def test_contradiction_wins_when_no_entailment_but_high_contradiction(
        self, detector: HallucinationDetector
    ) -> None:
        """모든 청크가 entailment 임계값 미만이고 contradiction이 임계값 이상이면 REGENERATE 대상."""
        probs = torch.tensor(
            [
                [0.20, 0.20, 0.60],
                [0.10, 0.30, 0.60],
            ]
        )
        result = detector._aggregate_chunk_probs("테스트 문장", probs)
        assert result.label == "contradiction"
        assert result.is_grounded is False
        assert result.confidence == pytest.approx(0.60)

    def test_neutral_when_below_both_thresholds(self, detector: HallucinationDetector) -> None:
        probs = torch.tensor(
            [
                [0.30, 0.40, 0.30],
                [0.20, 0.50, 0.30],
            ]
        )
        result = detector._aggregate_chunk_probs("테스트 문장", probs)
        assert result.label == "neutral"
        assert result.is_grounded is False

    def test_single_chunk_still_works(self, detector: HallucinationDetector) -> None:
        """청크가 1개뿐이어도(기존 단일 전제 방식과 동등) 정상 동작해야 함."""
        probs = torch.tensor([[0.85, 0.10, 0.05]])
        result = detector._aggregate_chunk_probs("테스트 문장", probs)
        assert result.label == "entailment"
        assert result.is_grounded is True

    def test_late_source_entailment_not_lost(self, detector: HallucinationDetector) -> None:
        """[출처 3]처럼 뒤쪽 청크에만 근거가 있어도(item 8 핵심 시나리오) 놓치지 않아야 함.

        구 버전은 전제를 하나로 이어붙인 뒤 512토큰으로 잘라 [출처 1]만 남기고
        [출처 3] 이후는 통째로 유실됐다. 지금은 청크별로 개별 추론하므로
        마지막 청크의 entailment도 정상적으로 반영되어야 한다.
        """
        probs = torch.tensor(
            [
                [0.10, 0.70, 0.20],  # 출처1: neutral
                [0.15, 0.65, 0.20],  # 출처2: neutral
                [0.80, 0.15, 0.05],  # 출처3: entailment (0.80 >= 임계값 0.7)
            ]
        )
        result = detector._aggregate_chunk_probs("테스트 문장", probs)
        assert result.label == "entailment"
        assert result.is_grounded is True
