import importlib.util


def test_published_artifacts_match_their_manifest_and_the_frozen_criterion():
    spec = importlib.util.spec_from_file_location("verifier", "scripts/verify_searchtome_v1.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    comparison = verifier.main()
    low, high = comparison["interval95"]
    assert 0 < low < comparison["difference"] < high
