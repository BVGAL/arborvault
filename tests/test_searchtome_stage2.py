from arborvault.searchtome import read_json
from arborvault.searchtome_stage2 import chunk_passages, rerank_order, union


def test_passages_are_those_of_e5_content():
    leaves = [
        {"title": "1 A", "content": " ".join(f"w{i}" for i in range(500))},
        {"title": "2 B", "content": "short leaf"},
        {"title": "3 C", "content": ""},
    ]
    passages, owner = chunk_passages(leaves, 256, 200)
    assert owner == [0, 0, 0, 1, 2]
    assert [p[1].split()[0] for p in passages[:3]] == ["w0", "w200", "w244"]
    assert passages[2][1].split()[-1] == "w499" and len(passages[2][1].split()) == 256
    assert passages[3] == ("2 B", "short leaf") and passages[4] == ("3 C", "")


def test_pools_and_reranked_order_are_deterministic():
    pool = union([[3, 1, 2], [2, 7], [1, 9]])
    assert pool == [3, 1, 2, 7, 9]
    scores = {3: 0.5, 1: 2.0, 2: 0.5, 7: -1.0, 9: 2.0}
    assert rerank_order(pool, scores) == [1, 9, 3, 2, 7]


def test_the_development_configuration_never_names_the_test_split():
    config = read_json("configs/searchtome-v1-phase4.json")
    assert config["status"].startswith("DEVELOPMENT ONLY")
    assert "test" not in config["base"]["published_dev_rows"]
    for settings in list(config["dense"].values()) + list(config["rerankers"].values()):
        assert len(settings["revision"]) == 40
