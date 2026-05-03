from tavily import TavilyClient
import os

_client = None


def get_client():
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return None

    _client = TavilyClient(api_key=api_key)
    return _client

def web_search(query, k=3):
    try:
        client = get_client()
        if client is None:
            return []

        response = client.search(query=query, max_results=k)
        results = []

        for r in response["results"]:
            results.append(r["content"])

        return results

    except Exception as e:
        return []
