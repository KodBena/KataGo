"""Single source for the sanity check's research protocol settings."""

EXPECTED_MODELS: tuple[str, ...] = (
    "kata1-tf3-b11c768-s12382M-d6533M",
    "kata1-tf3-b11c768-s12002M-d6304M",
)
VISIT_TARGETS: tuple[int, ...] = (500, 1000)
DIAGNOSTIC_POLICY_FIELDS: tuple[str, ...] = (
    "ordinaryHead",
    "optimisticHead",
    "afterOptimismBlend",
    "effectiveRootPrior",
)
MOVE_DETAIL_FIELDS: tuple[str, ...] = ("childNN", "preLcb", "postLcb")
RESEARCH_PARAM_FIELDS: tuple[str, ...] = (
    "policyOptimism",
    "rootPolicyOptimism",
    "useUncertainty",
    "useLcbForSelection",
    "lcbStdevs",
    "minVisitPropForLCB",
)
