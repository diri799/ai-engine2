from app.independent.evidence_policy import (
    EVIDENCE_POLICY_VERSION,
    PROMOTION_ELIGIBLE_SOURCES,
    RESEARCH_ONLY_SOURCES,
    counts_toward_promotion,
    describe_policy,
    qualifies_for_training,
)


def test_policy_is_versioned():
    assert EVIDENCE_POLICY_VERSION == "evidence-policy-1.1.0"


def test_broker_demo_requires_demo_environment():
    assert counts_toward_promotion("BROKER_DEMO_TRADE", "DEMO") is True
    assert counts_toward_promotion("BROKER_DEMO_TRADE", "SIMULATED") is False
    assert counts_toward_promotion("BROKER_DEMO_TRADE") is False
    assert qualifies_for_training("BROKER_DEMO_TRADE", "DEMO") is True
    assert qualifies_for_training("BROKER_DEMO_TRADE", "SIMULATED") is False
    assert qualifies_for_training("BROKER_DEMO_TRADE") is False


def test_existing_sources_and_unknown_sources_keep_their_semantics():
    assert counts_toward_promotion("LIVE_PAPER_TRADE") is True
    assert counts_toward_promotion("REAL_USER_TRADE") is True
    assert qualifies_for_training("LIVE_PAPER_TRADE") is True
    assert qualifies_for_training("REAL_USER_TRADE") is True
    assert qualifies_for_training("HISTORICAL_BACKTEST") is True
    assert counts_toward_promotion("HISTORICAL_BACKTEST") is False
    assert qualifies_for_training("UNKNOWN") is False
    assert counts_toward_promotion("BROKER_DEMO_TRADE", "REAL") is False
    assert qualifies_for_training("LIVE_PAPER_TRADE", "SIMULATED") is False
    assert qualifies_for_training("REAL_USER_TRADE", "DEMO") is False
    assert qualifies_for_training("HISTORICAL_BACKTEST", "DEMO") is False
    assert counts_toward_promotion("LIVE_PAPER_TRADE", "SIMULATED") is False


def test_live_and_real_sources_count_toward_promotion():
    assert counts_toward_promotion("LIVE_PAPER_TRADE") is True
    assert counts_toward_promotion("REAL_USER_TRADE") is True


def test_backtest_is_research_only():
    assert counts_toward_promotion("HISTORICAL_BACKTEST") is False
    assert "HISTORICAL_BACKTEST" in RESEARCH_ONLY_SOURCES


def test_unknown_source_does_not_count():
    assert counts_toward_promotion("SOMETHING_ELSE") is False


def test_promotion_eligible_sources_exact():
    assert PROMOTION_ELIGIBLE_SOURCES == (
        "LIVE_PAPER_TRADE",
        "REAL_USER_TRADE",
        "BROKER_DEMO_TRADE",
    )


def test_backtest_still_qualifies_for_research_training():
    # Research datasets may train candidates, but never qualify promotion.
    assert qualifies_for_training("HISTORICAL_BACKTEST") is True
    assert qualifies_for_training("LIVE_PAPER_TRADE") is True


def test_unknown_source_does_not_qualify_for_training():
    assert qualifies_for_training("SOMETHING_ELSE") is False


def test_describe_policy_surfaces_separation():
    policy = describe_policy()
    assert policy["version"] == EVIDENCE_POLICY_VERSION
    assert policy["promotionEligible"] == list(PROMOTION_ELIGIBLE_SOURCES)
    assert policy["researchOnly"] == list(RESEARCH_ONLY_SOURCES)
    assert "BROKER_DEMO_TRADE" in policy["promotionEligible"]
    assert "broker eligibility additionally requires DEMO" in policy["note"]
    assert "non-broker observation evidence requires a null environment" in policy["note"]