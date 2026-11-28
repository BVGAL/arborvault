"""How the engine talks to a section ranker: one question, one document version."""

import httpx


def shared_token(value):
    """The secret the engine and the ranker share. Neither starts without one."""
    if len(value or "") < 24:
        raise RuntimeError("RANKER_TOKEN must be a random secret of at least 24 characters")
    return value


class HttpRanker:
    """Client of the ranker service. It sends the sections only when the service asks."""

    def __init__(self, url, token, timeout=120, client=None):
        self.url, self.token = url.rstrip("/"), token
        self.client = client or httpx.Client(timeout=timeout)

    def rank(self, key, query, k, sections):
        """The k best sections as (section id, score), and the sources that proposed them.

        ``sections`` is called only if the service does not hold the index yet.
        """
        headers = {"Authorization": "Bearer " + self.token}
        address = f"{self.url}/v1/indexes/{key}"
        response = self.client.post(
            address + "/rank", json={"query": query, "k": k}, headers=headers
        )
        if response.status_code == 404:
            self.client.put(
                address, json={"sections": sections()}, headers=headers
            ).raise_for_status()
            response = self.client.post(
                address + "/rank", json={"query": query, "k": k}, headers=headers
            )
        response.raise_for_status()
        body = response.json()
        results = [(item["id"], float(item["score"])) for item in body["results"]]
        return results, [str(name) for name in body.get("sources", [])]
