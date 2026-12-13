from fastapi.testclient import TestClient

from chess_app.registry.storage import RegistrySnapshot
from dataset_viewer.backend import registry_service
from dataset_viewer.backend.api import create_app


def browser_registry(monkeypatch):
    snapshot = RegistrySnapshot()

    def add(cid, text, *, valid=True, paraphrase=None):
        canonical_id = f"{cid}-canonical"
        snapshot.challenges.append({"challenge_id": cid, "root_id": cid.split("-")[0],
                                    "challenge_text": text})
        snapshot.text_variants.append({"challenge_id": cid, "text_variant_id": canonical_id,
                                        "variant_type": "canonical", "text": text})
        snapshot.annotations.append({"challenge_id": cid, "text_variant_id": canonical_id,
                                      "status": "translated",
                                      "grammar": "CHALLENGE(FORBID(CAPTURE(T)))" if valid else "CHALLENGE(NOPE(T))"})
        if paraphrase:
            snapshot.text_variants.append({"challenge_id": cid, "text_variant_id": f"{cid}-other",
                                            "variant_type": "paraphrase", "text": paraphrase})
            snapshot.annotations.append({"challenge_id": cid, "text_variant_id": f"{cid}-other",
                                          "status": "translated", "grammar": "CHALLENGE()"})

    add("CH000010", "Capture a piece with a knight.")
    add("CH000011", "Avoid moving the knight.", valid=False, paraphrase="Invisible strawberry")
    add("CH000012", "Use a queen to give check.")
    add("CH000013", "Protected strawberry puzzle.")
    add("CH000013-0001", "Protected strawberry sibling.")
    add("CH000014", "Collect pawns with a bishop.", valid=False)
    add("CH000015", "Collect pawns with a bishop.")
    snapshot.examples = [{"example_id": "held-out", "challenge_id": "CH000013-0001"}]
    snapshot.datasets = [{"dataset_id": "train", "examples": [{"example_id": "held-out", "split": "train"}]},
                         {"dataset_id": "test", "examples": [{"example_id": "held-out", "split": "test"}]}]
    monkeypatch.setattr(registry_service, "load_registry", lambda _: snapshot)


def test_gameplay_rank_supports_exact_partial_keyword_and_fuzzy_queries(monkeypatch):
    browser_registry(monkeypatch)
    with TestClient(create_app()) as client:
        def search(query):
            response = client.get("/api/gameplay/challenges", params={"q": query, "grammar_only": False})
            assert response.status_code == 200
            return [item["challenge_id"] for item in response.json()["items"]]
        assert search("CH000011") == ["CH000011"]
        assert search("11") == ["CH000011"]
        assert search("CH00001")[:2] == ["CH000010", "CH000012"]
        assert search("knight capture")[0] == "CH000010"
        assert search("caputre knigth")[0] == "CH000010"
        assert search("collect pawns") == ["CH000015"]
        assert search("CH000014") == ["CH000014"]


def test_gameplay_search_uses_only_primary_wording_and_excludes_test_families(monkeypatch):
    browser_registry(monkeypatch)
    with TestClient(create_app()) as client:
        url = "/api/gameplay/challenges"
        results = client.get(url, params={"grammar_only": False}).json()
        ids = [item["challenge_id"] for item in results["items"]]
        assert len(ids) == len(set(ids)) == results["count"] == 4
        assert ids[-1] == "CH000011"
        primary = next(item for item in results["items"] if item["challenge_id"] == "CH000011")
        assert primary == {"challenge_id": "CH000011", "text": "Avoid moving the knight.",
                           "has_valid_translation": False, "reference_grammar": None}
        for query in ("strawberry", "CH000013", "CH000013-0001"):
            assert client.get(url, params={"q": query, "grammar_only": False}).json() == {"count": 0, "items": []}
        page = client.get(url, params={"offset": 1, "limit": 2, "grammar_only": False}).json()
        assert [item["challenge_id"] for item in page["items"]] == ids[1:3]


def test_gameplay_browser_defaults_to_valid_primary_reference_grammars(monkeypatch):
    browser_registry(monkeypatch)
    with TestClient(create_app()) as client:
        url = "/api/gameplay/challenges"
        default = client.get(url).json()["items"]
        assert {item["challenge_id"] for item in default} == {"CH000010", "CH000012", "CH000015"}
        assert all(item["reference_grammar"] == "CHALLENGE(FORBID(CAPTURE(T)))" for item in default)
        assert client.get(url, params={"q": "CH000011"}).json()["items"] == []
        unfiltered = client.get(url, params={"q": "CH000011", "grammar_only": False}).json()["items"]
        assert len(unfiltered) == 1 and unfiltered[0]["reference_grammar"] is None
