from __future__ import annotations

from app.data.schemas import AnalysisRequest, Evidence, EvidenceKind
from app.evaluation.walk_forward import make_folds
from app.strategies.pipeline import run_analysis
from tests.helpers import make_request


def test_pipeline_returns_a_contract_valid_response_on_realistic_data():
    payload = make_request(count=260)
    response = run_analysis(AnalysisRequest(**payload))
    assert response.schemaVersion == "1.0.0"
    assert response.requestId == payload["requestId"]
    assert response.dataQuality.candleCounts["1h"] == 260
    assert response.dataQuality.fresh is True
    assert response.timingsMs.total >= 0
    assert response.noSetupReason is None or isinstance(response.noSetupReason, str)
    if response.signal is not None:
        assert len(response.signal.takeProfits) >= 1
        assert response.signal.dedupeKey


def test_evidence_omits_unset_optional_fields():
    dumped = Evidence(
        kind=EvidenceKind.INDICATOR,
        label="RSI",
        description="test",
        confirmed=True,
    ).model_dump(mode="json")
    assert set(dumped) == {"kind", "label", "description", "confirmed"}


def test_walk_forward_folds_are_chronological_with_embargo():
    folds = make_folds(n_samples=1000, n_folds=4, embargo=12)
    assert len(folds) == 4
    for fold in folds:
        assert fold.train_start == 0
        assert fold.train_end + 12 <= fold.test_start
        assert fold.test_start < fold.test_end
    assert folds[-1].test_end == 1000
