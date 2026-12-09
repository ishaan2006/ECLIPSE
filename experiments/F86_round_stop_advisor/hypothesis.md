# F86 round stop advisor hypothesis

Hypothesis [mine]: the advisor flags every accepted round with no bucket reduction reaching the declared noise threshold, recommends stopping at three accepted rounds, and separately counts attempted and accepted rounds while remaining advisory-only.

Falsifier: a known plateau or three-round cap is missed, rejected attempts count toward the accepted cap, or the tool mutates/overrides round state.

Acceptance uses synthetic round records only.
