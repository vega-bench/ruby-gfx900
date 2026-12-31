"""#1 warm-server smoke. The native fixture must have an API key."""
from urllib.parse import quote

ROOT = "/ruby/v1/models"


def run(client):
    client.expect("GET", ROOT, status=401, headers={"Authorization": "Bearer invalid-fixture"})
    if not client.key:
        raise AssertionError("management smoke requires a keyed fixture")
    doc = client.expect("GET", ROOT)
    assert doc["schema_version"] == 1
    assert doc["lifecycle"] == {"load": False, "unload": False}
    assert doc["data"]
    for model in doc["data"]:
        assert set(model) == {"id", "kind", "state", "context_tokens"}
        assert model["state"] == "ready"
        if sum(other["id"] == model["id"] for other in doc["data"]) == 1:
            path = ROOT + "/" + quote(model["id"], safe="")
            assert client.expect("GET", path)["model"] == model
    client.expect("GET", ROOT + "?model=unused", status=400)
    client.expect("GET", ROOT + "/unknown-model-fixture-8bba", status=404)
    client.expect("POST", ROOT + "/unknown-model-fixture-8bba/load", status=501)
    assert client.expect("GET", "/v1/models")["object"] == "list"
