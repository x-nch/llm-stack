import ipaddress
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import ClassVar, Protocol, TypeVar
from urllib.parse import parse_qs, urlparse

import httpx

from ..config import WebSettings

T = TypeVar("T")

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)


class WebToolError(Exception):
    """A web tool failure with a message safe to show to the model."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class WebSearchProvider(Protocol):
    async def search(self, query: str, k: int) -> list[SearchResult]: ...


async def _with_client(
    client: httpx.AsyncClient | None,
    timeout: float,
    run: Callable[[httpx.AsyncClient], Awaitable[T]],
) -> T:
    if client is not None:
        return await run(client)
    async with httpx.AsyncClient(timeout=timeout) as owned:
        return await run(owned)


def _unwrap_ddg_url(href: str) -> str:
    parsed = urlparse(href if "://" in href else f"https:{href}")
    if parsed.netloc.endswith("duckduckgo.com"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return target[0]
    return href


class _DdgParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._capture: str | None = None
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "result__a" in classes:
            self.results.append(
                {
                    "title": "",
                    "url": _unwrap_ddg_url(attributes.get("href") or ""),
                    "snippet": "",
                }
            )
            self._capture = "title"
            self._buffer = []
        elif "result__snippet" in classes and self.results:
            self._capture = "snippet"
            self._buffer = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._capture or not self.results:
            return
        self.results[-1][self._capture] = " ".join("".join(self._buffer).split())
        self._capture = None
        self._buffer = []


class DuckDuckGoSearch:
    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    async def search(self, query: str, k: int) -> list[SearchResult]:
        async def run(client: httpx.AsyncClient) -> list[SearchResult]:
            resp = await client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": _USER_AGENT},
            )
            if resp.status_code == 202:
                raise WebToolError(
                    "search blocked by duckduckgo (HTTP 202); "
                    "set web.provider to searxng or tavily"
                )
            if resp.status_code != 200:
                raise WebToolError(f"search failed: HTTP {resp.status_code}")
            parser = _DdgParser()
            parser.feed(resp.text)
            return [
                SearchResult(r["title"], r["url"], r["snippet"]) for r in parser.results[:k]
            ]

        return await _with_client(self._client, 15.0, run)


class SearxNgSearch:
    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client

    async def search(self, query: str, k: int) -> list[SearchResult]:
        async def run(client: httpx.AsyncClient) -> list[SearchResult]:
            resp = await client.get(
                f"{self._base_url}/search", params={"q": query, "format": "json"}
            )
            if resp.status_code != 200:
                raise WebToolError(f"search failed: HTTP {resp.status_code}")
            return [
                SearchResult(r.get("title", ""), r.get("url", ""), r.get("content", ""))
                for r in resp.json().get("results", [])[:k]
            ]

        return await _with_client(self._client, 15.0, run)


class TavilySearch:
    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None) -> None:
        self._api_key = api_key
        self._client = client

    async def search(self, query: str, k: int) -> list[SearchResult]:
        async def run(client: httpx.AsyncClient) -> list[SearchResult]:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": self._api_key, "query": query, "max_results": k},
            )
            if resp.status_code != 200:
                raise WebToolError(f"search failed: HTTP {resp.status_code}")
            return [
                SearchResult(r.get("title", ""), r.get("url", ""), r.get("content", ""))
                for r in resp.json().get("results", [])[:k]
            ]

        return await _with_client(self._client, 15.0, run)


class FallbackSearch:
    """Tries each provider in order; the first non-empty result wins."""

    def __init__(self, providers: list[WebSearchProvider]) -> None:
        self._providers = providers

    async def search(self, query: str, k: int) -> list[SearchResult]:
        errors: list[str] = []
        for provider in self._providers:
            try:
                results = await provider.search(query, k)
            except (WebToolError, httpx.HTTPError) as exc:
                errors.append(f"{type(provider).__name__}: {exc}")
                continue
            if results:
                return results
            errors.append(f"{type(provider).__name__}: no results")
        raise WebToolError("all search backends failed: " + "; ".join(errors))


def _auto_provider(settings: WebSettings) -> WebSearchProvider:
    providers: list[WebSearchProvider] = []
    if settings.searxng_url:
        providers.append(SearxNgSearch(settings.searxng_url))
    if settings.tavily_api_key:
        providers.append(TavilySearch(settings.tavily_api_key))
    if not providers:
        return DuckDuckGoSearch()
    if len(providers) == 1:
        return providers[0]
    return FallbackSearch(providers)


def make_search_provider(settings: WebSettings) -> WebSearchProvider:
    if settings.provider == "auto":
        return _auto_provider(settings)
    if settings.provider == "duckduckgo":
        return DuckDuckGoSearch()
    if settings.provider == "searxng":
        if not settings.searxng_url:
            raise ValueError("web.searxng_url is required for provider 'searxng'")
        return SearxNgSearch(settings.searxng_url)
    if settings.provider == "tavily":
        if not settings.tavily_api_key:
            raise ValueError("web.tavily_api_key is required for provider 'tavily'")
        return TavilySearch(settings.tavily_api_key)
    raise ValueError(f"unknown web search provider '{settings.provider}'")


_MAX_REDIRECTS = 5
_TEXT_TYPES = ("text/html", "text/plain", "application/json")


def is_public_url(url: str) -> bool:
    """True only for http(s) URLs whose host resolves to public addresses.

    Residual risk: DNS rebinding between this check and the request (TOCTOU)
    is accepted; the daemon has no secrets beyond its own local API.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if not parsed.hostname or parsed.username or parsed.password:
        return False
    try:
        infos = socket.getaddrinfo(
            parsed.hostname, parsed.port or 80, type=socket.SOCK_STREAM
        )
    except (socket.gaierror, UnicodeError):
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


class _TextExtractor(HTMLParser):
    _SKIP: ClassVar[set[str]] = {"script", "style", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    @property
    def text(self) -> str:
        lines = (" ".join(chunk.split()) for chunk in self._chunks)
        return "\n".join(line for line in lines if line)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._chunks.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text


async def fetch_url(
    url: str,
    *,
    timeout_s: float = 15.0,
    max_bytes: int = 2_000_000,
    client: httpx.AsyncClient | None = None,
) -> str:
    async def run(http: httpx.AsyncClient) -> str:
        target = url
        for _hop in range(_MAX_REDIRECTS + 1):
            if not is_public_url(target):
                raise WebToolError(f"refusing to fetch {target}: not a public http(s) address")
            try:
                async with http.stream(
                    "GET",
                    target,
                    follow_redirects=False,
                    headers={"User-Agent": _USER_AGENT},
                ) as resp:
                    if resp.is_redirect:
                        target = str(resp.url.join(resp.headers.get("location", "")))
                        continue
                    if resp.status_code != 200:
                        raise WebToolError(f"fetch failed: HTTP {resp.status_code}")
                    content_type = resp.headers.get("content-type", "").split(";")[0].strip()
                    if content_type and content_type not in _TEXT_TYPES:
                        raise WebToolError(f"unsupported content type '{content_type}'")
                    chunks: list[bytes] = []
                    total = 0
                    truncated = False
                    async for chunk in resp.aiter_bytes():
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= max_bytes:
                            truncated = True
                            break
            except httpx.HTTPError as exc:
                raise WebToolError(f"fetch failed: {exc}") from exc
            body = b"".join(chunks)[:max_bytes].decode("utf-8", errors="replace")
            text = html_to_text(body) if content_type == "text/html" else body
            return text + ("\n[truncated]" if truncated else "")
        raise WebToolError(f"too many redirects fetching {url}")

    return await _with_client(client, timeout_s, run)
