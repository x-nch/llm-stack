import httpx
import pytest

from xnch_llm.config import WebSettings
from xnch_llm.daemon.web import (
    DuckDuckGoSearch,
    FallbackSearch,
    SearchResult,
    SearxNgSearch,
    WebToolError,
    fetch_url,
    is_public_url,
    make_search_provider,
)

DDG_HTML = """
<div class="result results_links">
  <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2F&amp;rut=abc">Python.org</a>
  <a class="result__snippet">The official home of Python.</a>
</div>
<div class="result results_links">
  <a rel="nofollow" class="result__a" href="https://docs.python.org/3/">Python Docs</a>
  <a class="result__snippet">Tutorials and reference.</a>
</div>
"""


async def test_ddg_parses_results():
    def handler(request):
        return httpx.Response(200, text=DDG_HTML)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    results = await DuckDuckGoSearch(client=client).search("python", k=5)
    assert [r.title for r in results] == ["Python.org", "Python Docs"]
    assert results[0].url == "https://www.python.org/"
    assert results[1].snippet == "Tutorials and reference."


def test_make_search_provider_defaults_to_ddg():
    assert isinstance(make_search_provider(WebSettings()), DuckDuckGoSearch)


async def test_searxng_parses_results():
    def handler(request):
        return httpx.Response(
            200,
            json={"results": [{"title": "A", "url": "https://a.example", "content": "about a"}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = SearxNgSearch("http://127.0.0.1:8888", client=client)
    results = await provider.search("a", k=3)
    assert results == [SearchResult(title="A", url="https://a.example", snippet="about a")]


def _public_dns(monkeypatch):
    import ipaddress

    def fake_getaddrinfo(host, port, *args, **kwargs):
        try:
            ip = str(ipaddress.ip_address(host))
        except ValueError:
            ip = "127.0.0.1" if host == "localhost" else "93.184.216.34"
        return [(2, 1, 6, "", (ip, 0))]

    monkeypatch.setattr("xnch_llm.daemon.web.socket.getaddrinfo", fake_getaddrinfo)


def test_is_public_url_rejects_internal_targets(monkeypatch):
    _public_dns(monkeypatch)
    assert not is_public_url("http://127.0.0.1:8765/status")
    assert not is_public_url("http://localhost/")
    assert not is_public_url("http://169.254.169.254/latest/meta-data")
    assert not is_public_url("http://192.168.1.10/")
    assert not is_public_url("file:///etc/passwd")
    assert is_public_url("https://example.com/x")


async def test_fetch_rejects_private_host():
    with pytest.raises(WebToolError, match="not a public"):
        await fetch_url("http://127.0.0.1:8765/status")


async def test_fetch_strips_html_and_scripts():
    def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body><h1>Hi</h1><script>evil()</script><p>text</p></body></html>",
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    text = await fetch_url("https://example.com/", client=client)
    assert "Hi" in text and "text" in text
    assert "evil()" not in text


async def test_fetch_rejects_redirect_to_private_target(monkeypatch):
    _public_dns(monkeypatch)

    def handler(request):
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:8765/status"})
        return httpx.Response(200, text="secret")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(WebToolError, match="not a public"):
        await fetch_url("https://example.com/", client=client)


async def test_fetch_caps_response_size():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 5000)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    text = await fetch_url("https://example.com/", max_bytes=1000, client=client)
    assert text.endswith("[truncated]")
    assert len(text) < 1200


async def test_ddg_202_raises_blocked_error():
    def handler(request):
        return httpx.Response(202, text="challenge")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(WebToolError, match="searxng or tavily"):
        await DuckDuckGoSearch(client=client).search("q", k=3)


async def test_fallback_search_uses_first_success():
    calls = []

    class Failing:
        async def search(self, query, k):
            calls.append("failing")
            raise WebToolError("blocked")

    class Working:
        async def search(self, query, k):
            calls.append("working")
            return [SearchResult(title="A", url="https://a.example", snippet="s")]

    results = await FallbackSearch([Failing(), Working()]).search("q", 3)
    assert calls == ["failing", "working"]
    assert results[0].title == "A"


async def test_fallback_search_raises_when_all_fail():
    class Failing:
        async def search(self, query, k):
            raise WebToolError("blocked")

    with pytest.raises(WebToolError, match="all search backends failed"):
        await FallbackSearch([Failing(), Failing()]).search("q", 3)


def test_auto_provider_chains_configured_backends():
    settings = WebSettings(
        provider="auto", searxng_url="http://127.0.0.1:8888", tavily_api_key="k"
    )
    assert isinstance(make_search_provider(settings), FallbackSearch)


def test_auto_provider_without_backends_falls_back_to_ddg():
    assert isinstance(make_search_provider(WebSettings(provider="auto")), DuckDuckGoSearch)
