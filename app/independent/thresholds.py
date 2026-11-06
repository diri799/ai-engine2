"""Evidence gates shared by the outcome and executed-trade channels."""

MIN_EVIDENCE = 20
MIN_ADAPTATION_EVIDENCE = 30
MIN_DRIFT_EVIDENCE = 30
WEAK_WIN_RATE = 0.40
WEAK_EXPECTANCY_R = -0.15
STRONG_WIN_RATE = 0.55
STRONG_EXPECTANCY_R = 0.15
DRIFT_EXPECTANCY_DROP = 0.25

# Journal trades are a second, smaller sample and get their own gates so the
# two channels can never be pooled into one inflated sample.
MIN_TRADE_EVIDENCE = 20
MIN_TRADE_ADAPTATION_EVIDENCE = 30
