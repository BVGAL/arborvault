import importlib.util


def test_published_fusion_artifacts_can_be_recomputed_and_meet_both_criteria():
    spec = importlib.util.spec_from_file_location("verifier", "scripts/verify_searchtome_fusion.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    result = verifier.main()
    for key in ("primary", "secondary_control"):
        low, high = result[key]["interval95"]
        assert result[key]["passed"] and 0 < low < result[key]["difference"] < high
