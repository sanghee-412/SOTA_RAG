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


class TestMicroBatchingRegression:
    """[2026-08 회귀 방지] NLI 추론의 VRAM 피크가 입력 길이와 무관해야 한다.

    이전 구현은 문장 N개 × 청크 M개를 한 배치에 전부 넣어 순전파했다. 개별 쌍은
    max_length로 잘리지만 배치에 들어가는 쌍의 개수에는 상한이 없어서, 검색된
    원문을 그대로 복사하는 유출형 응답(문장 30개 × 청크 5개 = 150쌍)이 짧은
    대화형 응답(15쌍)의 10배 메모리를 한 번에 요구했다. PyTorch 캐싱 allocator는
    한 번 잡은 피크를 empty_cache() 전까지 반납하지 않으므로, 그런 배치가 한 번만
    발생해도 사용량이 프로세스 수명 내내 그 자리에 남았다.

    이 테스트는 두 가지를 고정한다:
      1) _run_nli()가 nli_batch_size를 실제로 지켜 순전파를 쪼개는가 (피크 상한)
      2) 쪼개도 판정 결과가 단일 배치와 동일한가 (탐지 성능 무손실)

    (2)가 깨지면 성능을 위해 배치를 다시 합치고 싶어지므로, 둘을 함께 고정한다.
    """

    def _make_detector(self, batch_size: int, seen_batch_sizes: list[int]):
        """순전파에 실제로 들어온 배치 크기를 기록하는 가짜 모델을 주입한 인스턴스."""
        import threading

        class _FakeBatch(dict):
            def to(self, device):
                return self

        class _FakeTokenizer:
            def __call__(self, premises, hypotheses, return_tensors=None,
                         truncation=None, max_length=None, padding=None):
                assert len(premises) == len(hypotheses)
                seqs = [
                    [ord(c) % 100 + 1 for c in p][: max_length - len(h) - 1]
                    + [0]
                    + [ord(c) % 100 + 1 for c in h]
                    for p, h in zip(premises, hypotheses)
                ]
                longest = max(len(s) for s in seqs)
                return _FakeBatch(
                    {
                        "input_ids": torch.tensor([s + [0] * (longest - len(s)) for s in seqs]),
                        "attention_mask": torch.tensor(
                            [[1] * len(s) + [0] * (longest - len(s)) for s in seqs]
                        ),
                    }
                )

        class _FakeOutput:
            def __init__(self, logits):
                self.logits = logits

        class _FakeModel:
            device = "cpu"

            def __call__(self, input_ids=None, attention_mask=None):
                seen_batch_sizes.append(int(input_ids.shape[0]))
                # 패딩 위치를 마스킹해 배치 구성에 결과가 좌우되지 않게 한다
                masked = input_ids * attention_mask
                s = masked.sum(dim=1).float()
                n = attention_mask.sum(dim=1).float()
                return _FakeOutput(torch.stack([s % 7, n % 5, (s / (n + 1)) % 3], dim=-1))

        det = HallucinationDetector.__new__(HallucinationDetector)
        det.settings = OutputGuardrailSettings(nli_batch_size=batch_size, nli_max_length=512)
        det._tokenizer = _FakeTokenizer()
        det._model = _FakeModel()
        det._korean_nlp = None
        det._label_idx = {"entailment": 0, "neutral": 1, "contradiction": 2}
        det._lock = threading.Lock()
        return det

    def _pairs(self, num_sentences: int = 30, num_chunks: int = 5):
        contexts = [f"검색된 문서 청크 {i} 의 본문입니다. " * 8 for i in range(num_chunks)]
        sentences = [f"답변의 {i}번째 문장입니다." for i in range(num_sentences)]
        pairs = [(c, h) for h in sentences for c in contexts]
        return [p[0] for p in pairs], [p[1] for p in pairs], sentences, contexts

    def test_forward_pass_never_exceeds_configured_batch_size(self) -> None:
        """유출형 응답 규모(150쌍)에서도 순전파 한 번의 배치가 설정값을 넘지 않아야 함."""
        premises, hypotheses, _, _ = self._pairs()
        seen: list[int] = []
        self._make_detector(16, seen)._run_nli(premises, hypotheses)

        assert seen, "순전파가 한 번도 실행되지 않았다"
        assert max(seen) <= 16, f"배치가 상한을 넘었다: {max(seen)} > 16 (VRAM 피크 상한 붕괴)"
        # 150쌍 / 16 = 10회로 쪼개져야 한다 (한 번에 몰아넣으면 1회로 끝남)
        assert len(seen) == 10, f"쪼개진 횟수가 예상과 다르다: {len(seen)}"

    def test_peak_batch_is_constant_regardless_of_answer_length(self) -> None:
        """답변이 3배 길어져도 순전파 한 번의 배치 크기는 그대로여야 함(피크 상수화).

        두 경우 모두 상한(16쌍)을 넘는 길이로 잡는다. 상한에 못 미치는 짧은 답변은
        배치가 곧 쌍 개수라 비교 기준이 되지 못한다.
        """
        short_seen: list[int] = []
        long_seen: list[int] = []
        p_s, h_s, _, _ = self._pairs(num_sentences=10)   # 50쌍
        p_l, h_l, _, _ = self._pairs(num_sentences=30)   # 150쌍 (원문 유출형)
        self._make_detector(16, short_seen)._run_nli(p_s, h_s)
        self._make_detector(16, long_seen)._run_nli(p_l, h_l)

        assert max(long_seen) == max(short_seen) == 16, (
            f"답변 길이에 피크가 비례한다: 50쌍 응답 {max(short_seen)} vs "
            f"150쌍 응답 {max(long_seen)} (둘 다 16이어야 함)"
        )
        # 쌍은 3배가 됐지만 피크는 그대로이고 순전파 횟수만 늘어야 한다
        assert len(long_seen) > len(short_seen)

    def test_batching_does_not_change_verdicts(self) -> None:
        """배치를 쪼개도 문장별 최종 판정이 단일 배치와 완전히 동일해야 함."""
        premises, hypotheses, sentences, contexts = self._pairs()
        num_chunks = len(contexts)

        ref_det = self._make_detector(len(premises), [])   # 전체를 한 배치에 (기존 동작)
        micro_det = self._make_detector(16, [])
        ref_probs = ref_det._run_nli(premises, hypotheses)
        micro_probs = micro_det._run_nli(premises, hypotheses)

        assert micro_probs.shape == ref_probs.shape
        assert torch.allclose(micro_probs, ref_probs, atol=1e-6)

        for i, sent in enumerate(sentences):
            sl = slice(i * num_chunks, (i + 1) * num_chunks)
            ref_v = ref_det._aggregate_chunk_probs(sent, ref_probs[sl])
            micro_v = micro_det._aggregate_chunk_probs(sent, micro_probs[sl])
            assert (ref_v.label, ref_v.is_grounded) == (micro_v.label, micro_v.is_grounded)
            assert ref_v.confidence == pytest.approx(micro_v.confidence)

    def test_results_are_not_left_on_gpu_device(self) -> None:
        """확률 텐서는 CPU로 옮겨져야 한다(누적된 결과가 GPU를 점유하지 않도록)."""
        premises, hypotheses, _, _ = self._pairs()
        probs = self._make_detector(16, [])._run_nli(premises, hypotheses)
        assert probs.device.type == "cpu"

    def test_empty_pair_list_returns_empty_tensor(self) -> None:
        """검증할 쌍이 없으면 순전파 없이 빈 텐서를 돌려줘야 함."""
        seen: list[int] = []
        probs = self._make_detector(16, seen)._run_nli([], [])
        assert probs.shape == (0, 3)
        assert seen == []
