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

# Resource ceilings for this first-step sanity utility (not the later research driver).
MAX_SAMPLE_COUNT: int = 10
MAX_CANDIDATES: int = 120
MAX_VISITS: int = 100_000
MAX_SGF_CHARACTERS: int = 1_000_000
MAX_ANALYSIS_RESPONSES: int = 8
MAX_WEBSOCKET_FRAME_BYTES: int = 64 * 1024 * 1024
MAX_MESSAGES_PER_FRAME: int = 8
MAX_DB_QUERY_SECONDS: int = 30
MAX_AUDIT_BYTES: int = 512 * 1024 * 1024
