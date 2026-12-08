"""Поиск, загрузка открытых страниц и локальная модерация корпуса."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import time
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from queue import Empty, Queue
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore, Lock, Thread
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

from config import PATHS, AppPaths, append_training_jsonl, file_lock, read_jsonl, utc_timestamp
from extras import QualityJudge, TopicGuard
from identity import IdentityRebrander
from security import ADMIN_SESSION


MAX_PAGE_BYTES = 1_048_576
MAX_TEXT_CHARS = 100_000
MIN_TEXT_CHARS = 200
REQUEST_INTERVAL = 1.0
REQUEST_TIMEOUT = 15.0
SOCKET_TIMEOUT = 5.0
MAX_REDIRECTS = 5
MAX_RESULTS = 10
SEARCH_TTL = 3600
PAGE_TTL = 86400
CACHE_ENTRIES = 64

_SEARCH_URL = "https://lite.duckduckgo.com/lite/"
_SEARCH_FALLBACK = "https://www.bing.com/search"
_USER_AGENT = "bogsony-ai/0.6 (public web reader)"
_REQUEST_LOCK = Lock()
_DNS_SLOTS = BoundedSemaphore(4)
_last_request = 0.0
_MIME_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
_RSS_TYPES = {"application/rss+xml", "application/xml", "text/xml"}
_REDIRECT_CODES = {301, 302, 303, 307, 308}
_VOID = set("area base br col embed hr img input link meta param source track wbr".split())
_BLOCK = set("address article blockquote br dd div dl dt h1 h2 h3 h4 h5 h6 hr li main p pre section table td th tr".split())
_HIDDEN = set("aside button canvas dialog footer form iframe nav noscript script select style svg template".split())
_CONTENT = {"main", "article"}
_HIDDEN_ROLES = {"banner", "complementary", "contentinfo", "dialog", "menu", "navigation", "search"}
_HIDDEN_CLASSES = re.compile(
    r"(?:^|[\s_-])(?:nav|navbar|navigation|sidebar|breadcrumbs?|cookie[-_ ]?(?:banner|notice|consent)|"
    r"advert(?:s|isement)?|social[-_ ]share)(?:$|[\s_-])", re.IGNORECASE,
)
_BOILERPLATE = re.compile(
    r"(?:skip to (?:main )?content|перейти к (?:содержанию|контенту)|все права защищены|"
    r"all rights reserved|accept all cookies|принять все cookie)[.!]?", re.IGNORECASE,
)
_CHALLENGE = re.compile(
    r"verify (?:that )?you are human|checking your browser|enable javascript and cookies to continue|"
    r"before you continue to (?:google|youtube)|проверяем ваш браузер|подтвердите, что вы не робот",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_WEB_LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


class WebError(RuntimeError):
    """Запрос отклонён или открытый источник недоступен."""


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title: list[str] = []
        self.title_open = False
        self.hidden: str | None = None
        self.hidden_depth = 0
        self.content_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.hidden:
            if tag == self.hidden:
                self.hidden_depth += 1
            return
        attr = {name: value or "" for name, value in attrs}
        if tag == "title":
            self.title_open = True
        elif tag not in _VOID and (
            tag in _HIDDEN or "hidden" in attr or attr.get("aria-hidden", "").lower() == "true"
            or tag == "header" and not self.content_depth
            or attr.get("role", "").lower() in _HIDDEN_ROLES
            or _HIDDEN_CLASSES.search(attr.get("class", "") + " " + attr.get("id", ""))
            or re.search(r"display\s*:\s*none\b|visibility\s*:\s*hidden\b", attr.get("style", ""), re.I)
        ):
            self.parts.append("\n")
            self.hidden = tag
            self.hidden_depth = 1
        elif tag in _BLOCK:
            self.parts.append("\n")
            if tag in _CONTENT:
                self.content_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            if tag == self.hidden:
                self.hidden_depth -= 1
                if self.hidden_depth == 0:
                    self.hidden = None
            return
        if tag == "title":
            self.title_open = False
        elif tag in _BLOCK:
            self.parts.append("\n")
            if tag in _CONTENT:
                self.content_depth = max(0, self.content_depth - 1)

    def handle_data(self, data: str) -> None:
        if self.title_open:
            self.title.append(data)
        elif not self.hidden:
            self.parts.append(data)


class _SearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self.result: dict[str, str] | None = None
        self.capture: tuple[str, str] | None = None
        self.parts: list[str] = []
        self.no_results = False
        self.blocked = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {name: value or "" for name, value in attrs}
        classes = attr.get("class", "").split()
        if any(name.startswith("result--no-result") or name == "no-results" for name in classes):
            self.no_results = True
        if tag == "form" and "anomaly.js" in attr.get("action", ""):
            self.blocked = True
        if tag == "a" and ("result-link" in classes or "result__a" in classes):
            self.result = None
            self.capture = None
            try:
                url = _search_link(attr.get("href", ""))
            except ValueError:
                return
            self.result = {"url": url, "title": "", "snippet": ""}
            self.results.append(self.result)
            self.capture = tag, "title"
            self.parts = []
        elif self.result is not None and ("result-snippet" in classes or "result__snippet" in classes):
            self.capture = tag, "snippet"
            self.parts = []

    def handle_endtag(self, tag: str) -> None:
        if self.capture and self.capture[0] == tag and self.result is not None:
            self.result[self.capture[1]] = " ".join("".join(self.parts).split())
            self.capture = None

    def handle_data(self, data: str) -> None:
        if self.capture:
            self.parts.append(data)


def _normalize_url(url: str) -> str:
    if not isinstance(url, str):
        raise TypeError("URL должен быть строкой.")
    if not url or len(url) > 4096 or "\\" in url or any(
        char.isspace() or unicodedata.category(char) == "Cc" for char in url
    ):
        raise ValueError("Некорректный URL.")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("Укажите открытый HTTP(S) URL без учётных данных.")
    host = parts.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    port = parts.port
    if (
        not host or "%" in host or port == 0
        or host in {"localhost", "localhost.localdomain"}
        or host.endswith((".localhost", ".local", ".internal"))
    ):
        raise ValueError("URL должен указывать на публичный веб-сервер.")
    authority = f"[{host}]" if ":" in host else host
    if port is not None and port != (443 if parts.scheme == "https" else 80):
        authority += f":{port}"
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = quote(parts.query, safe="/%?:@!$&'()*+,;=-._~")
    return urlunsplit((parts.scheme, authority, path, query, ""))


def _search_link(href: str) -> str:
    target = urljoin(_SEARCH_URL, href)
    parts = urlsplit(target)
    if parts.hostname in {"duckduckgo.com", "lite.duckduckgo.com", "www.duckduckgo.com"}:
        target = parse_qs(parts.query).get("uddg", [""])[0] if parts.path == "/l/" else ""
    return _normalize_url(target)


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Истекло время веб-запроса.")
    return remaining


def _public_addresses(host: str, port: int, deadline: float) -> list[str]:
    result: Queue = Queue(maxsize=1)
    if not _DNS_SLOTS.acquire(timeout=_remaining(deadline)):
        raise TimeoutError("Истекло время ожидания DNS.")

    def resolve() -> None:
        try:
            result.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except OSError as error:
            result.put(error)
        finally:
            _DNS_SLOTS.release()

    worker = Thread(target=resolve, daemon=True)
    try:
        worker.start()
    except RuntimeError:
        _DNS_SLOTS.release()
        raise
    try:
        addresses = result.get(timeout=_remaining(deadline))
    except Empty as error:
        raise TimeoutError("Истекло время ожидания DNS.") from error
    if isinstance(addresses, OSError):
        raise addresses

    public = []
    for _, _, _, _, sock_address in addresses:
        ip = ipaddress.ip_address(sock_address[0])
        checked = (ip.ipv4_mapped or ip) if isinstance(ip, ipaddress.IPv6Address) else ip
        if (
            not checked.is_global or checked.is_multicast or checked.is_reserved
            or isinstance(ip, ipaddress.IPv6Address) and (ip.teredo or ip.sixtofour)
        ):
            raise WebError("Разрешены только общедоступные адреса HTTP(S).")
        public.append(str(checked))
    if not public:
        raise WebError("У веб-сервера нет публичного адреса.")
    return list(dict.fromkeys(public))


class _PinnedHTTPSConnection(http.client.HTTPConnection):
    def __init__(self, address: str, port: int, *, timeout: float, hostname: str) -> None:
        super().__init__(address, port, timeout=timeout)
        self.hostname = hostname

    def connect(self) -> None:
        super().connect()
        self.sock = ssl.create_default_context().wrap_socket(self.sock, server_hostname=self.hostname)


def _pace_request() -> None:
    global _last_request
    with _REQUEST_LOCK:
        delay = _last_request + REQUEST_INTERVAL - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _last_request = time.monotonic()


def _read_response(response: http.client.HTTPResponse, transport: socket.socket, deadline: float) -> str:
    encoding = response.headers.get("Content-Encoding", "identity").lower().strip()
    if encoding not in {"", "identity"}:
        raise WebError("Сервер прислал сжатую страницу вместо несжатого текста.")
    if response.length is not None and response.length > MAX_PAGE_BYTES:
        raise WebError(f"Страница превышает {MAX_PAGE_BYTES} байт.")
    body = bytearray()
    while not response.isclosed():
        transport.settimeout(min(SOCKET_TIMEOUT, _remaining(deadline)))
        chunk = response.read1(min(65536, MAX_PAGE_BYTES + 1 - len(body)))
        if not chunk:
            break
        body.extend(chunk)
        if len(body) > MAX_PAGE_BYTES:
            raise WebError(f"Страница превышает {MAX_PAGE_BYTES} байт.")
    if response.length:
        raise WebError("Сервер завершил передачу до конца страницы.")
    charset = response.headers.get_content_charset()
    if not charset:
        match = re.search(rb"<meta\b[^>]{0,512}?\bcharset\s*=\s*['\"]?([\w-]+)", body[:4096], re.I)
        if match:
            charset = match[1].decode("ascii")
    try:
        return body.decode(charset or "utf-8-sig", errors="replace")
    except (LookupError, UnicodeError):
        return body.decode("utf-8-sig", errors="replace")


def _download(url: str, *, mime_types: set[str] = _MIME_TYPES) -> tuple[str, str, str]:
    url = _normalize_url(url)
    deadline = None
    for _ in range(MAX_REDIRECTS + 1):
        _pace_request()
        if deadline is None:
            deadline = time.monotonic() + REQUEST_TIMEOUT
        parts = urlsplit(url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        try:
            addresses = _public_addresses(parts.hostname, port, deadline)
            for index, address in enumerate(addresses):
                timeout = min(SOCKET_TIMEOUT, _remaining(deadline))
                if parts.scheme == "https":
                    connection = _PinnedHTTPSConnection(address, port, timeout=timeout, hostname=parts.hostname)
                else:
                    connection = http.client.HTTPConnection(address, port, timeout=timeout)
                try:
                    try:
                        connection.connect()
                    except (TimeoutError, ConnectionError):
                        if index + 1 == len(addresses):
                            raise
                        continue
                    target = urlunsplit(("", "", parts.path, parts.query, ""))
                    connection.request("GET", target, headers={
                        "Host": parts.netloc, "User-Agent": _USER_AGENT, "Accept-Encoding": "identity",
                        "Accept": ", ".join(sorted(mime_types)), "Connection": "close",
                    })
                    transport = connection.sock
                    transport.settimeout(min(SOCKET_TIMEOUT, _remaining(deadline)))
                    with connection.getresponse() as response:
                        if response.status in _REDIRECT_CODES:
                            location = response.headers.get("Location")
                            if not location:
                                raise WebError("Сервер прислал перенаправление без URL.")
                            url = _normalize_url(urljoin(url, location))
                            break
                        if response.status != 200:
                            raise WebError(f"{parts.hostname} вернул HTTP {response.status}.")
                        mime = response.headers.get_content_type()
                        if mime not in mime_types or "Content-Type" not in response.headers:
                            raise WebError(f"Веб-сервер прислал неподдерживаемый тип данных ({mime}).")
                        return url, mime, _read_response(response, transport, deadline)
                finally:
                    connection.close()
        except (OSError, http.client.HTTPException) as error:
            raise WebError(f"Не удалось загрузить {parts.hostname}: {error}") from error
    raise WebError("Слишком много перенаправлений.")


def _clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(
        char for char in text if char in "\n\r\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
    )
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line and not _BOILERPLATE.fullmatch(line)).strip()


def _search_rss(query: str) -> list[dict[str, str]]:
    parameters = urlencode({"q": query, "format": "rss"})
    _, _, xml = _download(f"{_SEARCH_FALLBACK}?{parameters}", mime_types=_RSS_TYPES)
    if "<!DOCTYPE" in xml.upper():
        raise WebError("Bing вернул RSS с неподдерживаемым объявлением DTD.")
    try:
        channel = ElementTree.fromstring(xml).find("channel")
    except ElementTree.ParseError as error:
        raise WebError("Bing вернул повреждённый RSS.") from error
    if channel is None:
        raise WebError("Bing не вернул поисковый RSS.")
    results = []
    for item in channel.findall("item"):
        try:
            url = _normalize_url(item.findtext("link", "").strip())
        except ValueError:
            continue
        fields = {}
        for field in ("title", "description"):
            parser = _PageParser()
            parser.feed(item.findtext(field, ""))
            parser.close()
            fields[field] = " ".join(_clean_text("".join(parser.parts)).split())
        results.append({"url": url, "title": fields["title"], "snippet": fields["description"]})
    return results


def _search_duckduckgo(query: str) -> list[dict[str, str]]:
    _, _, html = _download(f"{_SEARCH_URL}?{urlencode({'q': query})}")
    parser = _SearchParser()
    parser.feed(html)
    parser.close()
    no_results = parser.no_results or re.search(r"<h1>\s*No results found\b", html, re.I)
    if parser.blocked or not parser.results and not no_results:
        raise WebError("DuckDuckGo не вернул узнаваемую страницу результатов.")
    return parser.results


def _quality_text(text: str) -> bool:
    if len(text) < MIN_TEXT_CHARS or _CHALLENGE.search(text[:1000]) and len(text) < 4000:
        return False
    letters = sum(char.isalpha() for char in text)
    if letters < len(text) * 0.35 or text.count("\ufffd") > len(text) * 0.02:
        return False
    words = _WORD.findall(text.casefold())
    cjk = set(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    if len(cjk) < 12 and (len(words) < 15 or len(set(words)) < max(10, len(words) // 12)):
        return False
    links = _WEB_LINK.findall(text)
    return len(links) < 8 or sum(map(len, links)) < len(text) * 0.3


def _text_hash(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class WebTools:
    def __init__(self, paths: AppPaths = PATHS) -> None:
        self._cache = paths.root / "web_cache.json"
        self._staging = paths.root / "web_staging.jsonl"
        self._corpus = paths.root / "web_corpus.jsonl"
        self._lock = paths.root / ".web.lock"
        self._guard = TopicGuard(paths)
        self._judge = QualityJudge()

    def _read_cache(self) -> dict:
        try:
            with self._cache.open(encoding="utf-8") as source:
                cache = json.load(source)
        except (FileNotFoundError, ValueError):
            return {}
        if not isinstance(cache, dict):
            return {}
        now = time.time()
        return {
            key: row for key, row in cache.items() if isinstance(row, dict)
            and type(row.get("expires")) in {float, int} and row["expires"] > now and "value" in row
        }

    def _cached(self, key: str) -> object:
        with file_lock(self._lock):
            row = self._read_cache().get(key)
        return row["value"] if row is not None else None

    def _save_cache(self, key: str, value: object, ttl: int) -> None:
        with file_lock(self._lock):
            cache = self._read_cache()
            cache.pop(key, None)
            cache[key] = {"value": value, "expires": time.time() + ttl}
            cache = dict(list(cache.items())[-CACHE_ENTRIES:])
            with NamedTemporaryFile(
                dir=self._cache.parent, encoding="utf-8", mode="w", suffix=".tmp", delete=False,
            ) as output:
                temp = Path(output.name)
                try:
                    json.dump(cache, output, ensure_ascii=False)
                    output.close()
                    os.replace(temp, self._cache)
                finally:
                    output.close()
                    temp.unlink(missing_ok=True)

    def web_search(self, query: str) -> list[dict[str, str]]:
        """Возвращает до десяти поисковых результатов с URL, заголовком и фрагментом."""
        if not isinstance(query, str):
            raise TypeError("Поисковый запрос должен быть строкой.")
        query = " ".join(query.split())
        if not 1 <= len(query) <= 500:
            raise ValueError("Поисковый запрос должен содержать от 1 до 500 символов.")
        self._guard.check_request(query)
        key = f"search:{query}"
        cached = self._cached(key)
        if isinstance(cached, list):
            return [row for row in cached if isinstance(row, dict)
                    and all(isinstance(row.get(key), str) for key in ("url", "title", "snippet"))
                    and self._guard.allows(row["url"], row["title"], row["snippet"])]
        try:
            rows = _search_duckduckgo(query)
        except WebError as primary_error:
            try:
                rows = _search_rss(query)
            except WebError as fallback_error:
                raise WebError(f"Поиск недоступен. {primary_error} {fallback_error}") from fallback_error
        results = {}
        for row in rows:
            if row["title"] and self._guard.allows(row["url"], row["title"], row["snippet"]):
                results.setdefault(row["url"], row)
        found = list(results.values())[:MAX_RESULTS]
        self._save_cache(key, found, SEARCH_TTL)
        return found

    def fetch_url(self, url: str) -> str:
        """Возвращает очищенный текст. В admin_mode ставит материал в очередь."""
        url = _normalize_url(url)
        self._guard.check_request(url)
        key = f"page:{url}"
        cached = self._cached(key)
        if isinstance(cached, dict) and all(
            isinstance(cached.get(field), str) for field in ("url", "title", "text")
        ):
            self._guard.filter_output("\n".join(cached[field] for field in ("url", "title", "text")))
            text = cached["text"]
            if ADMIN_SESSION.admin_mode and not cached.get("truncated") and _quality_text(text):
                self._stage(cached["url"], cached["title"], text)
            return text
        if isinstance(cached, str) and not ADMIN_SESSION.admin_mode:
            return self._guard.filter_output(cached)
        resolved_url, mime, content = _download(url)
        title = ""
        if mime != "text/plain":
            parser = _PageParser()
            parser.feed(content)
            parser.close()
            content = "".join(parser.parts)
            title = " ".join(_clean_text("".join(parser.title)).split())[:500]
        clean = _clean_text(content)
        self._guard.filter_output("\n".join((resolved_url, title, clean)))
        text = clean[:MAX_TEXT_CHARS].rstrip()
        truncated = len(clean) > MAX_TEXT_CHARS
        if ADMIN_SESSION.admin_mode and not truncated and _quality_text(text):
            self._stage(resolved_url, title, text)
        self._save_cache(key, {"url": resolved_url, "title": title, "text": text, "truncated": truncated}, PAGE_TTL)
        return text

    def _stage(self, url: str, title: str, text: str) -> None:
        ADMIN_SESSION.require_admin()
        quality = self._judge.check(text)
        if not quality.accepted or not self._guard.allows(url, title, text):
            return
        if "secret" in self._judge.check(url, title).reasons:
            return
        identifier = _text_hash(text)
        with file_lock(self._lock):
            ADMIN_SESSION.require_admin()
            if any(
                identifier in (record["id"], record.get("text_hash"))
                for path in (self._staging, self._corpus) for record in read_jsonl(path)
            ):
                return
            append_training_jsonl(self._staging, [{
                "id": identifier, "text_hash": identifier, "status": "pending", "url": url,
                "title": title, "text": text, "tags": list(quality.tags), "fetched_at": utc_timestamp(),
            }])

    def approved_texts(self) -> list[str]:
        """Снимает согласованный с модерацией снимок утверждённых текстов."""
        ADMIN_SESSION.require_admin()
        texts = []
        with file_lock(self._lock):
            for record in read_jsonl(self._corpus):
                if record.get("status") in ("approved", "edited"):
                    text = record.get("text")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"В одобренной веб-записи {record['id']} отсутствует текст.")
                    if self._guard.allows(record.get("url", ""), record.get("title", ""), text):
                        texts.append(text)
        return texts

    def _pending(self) -> list[dict]:
        closed = {record["id"] for record in read_jsonl(self._corpus)}
        pending = {}
        for record in read_jsonl(self._staging):
            identifier = record["id"]
            if record.get("status") == "rejected":
                closed.add(identifier)
                pending.pop(identifier, None)
            elif record.get("status") == "pending" and identifier not in closed:
                pending[identifier] = record
        return [{"index": index, **record} for index, record in enumerate(pending.values())]

    def list_pending(self, limit: int | None = 10) -> list[dict]:
        """Возвращает первые записи очереди в порядке поступления."""
        ADMIN_SESSION.require_admin()
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("limit должен быть неотрицательным целым числом.")
        with file_lock(self._lock):
            return [row for row in self._pending() if self._guard.allows(row["url"], row["title"], row["text"])][:limit]

    def decide(self, index_or_id: int | str, action: str, edited_text: str | None = None) -> dict:
        """Принимает решение по нулевому индексу очереди или стабильному ID."""
        ADMIN_SESSION.require_admin()
        if action not in ("approve", "reject", "edit"):
            raise ValueError("Выберите действие approve, reject или edit.")
        if action == "edit":
            if not isinstance(edited_text, str):
                raise ValueError("Для edit требуется исправленный текст.")
            edited_text = _clean_text(edited_text)
            if len(edited_text) > MAX_TEXT_CHARS or not _quality_text(edited_text):
                raise ValueError("Исправленный текст не прошёл фильтры длины и качества.")
        elif edited_text is not None:
            raise ValueError("Исправленный текст передаётся только для edit.")

        with file_lock(self._lock):
            ADMIN_SESSION.require_admin()
            pending = self._pending()
            if type(index_or_id) is int and 0 <= index_or_id < len(pending):
                record = pending[index_or_id]
            elif isinstance(index_or_id, str):
                record = next((row for row in pending if row["id"] == index_or_id), None)
            else:
                record = None
            if record is None:
                raise ValueError("Запись отсутствует в очереди модерации.")
            record.pop("index")
            record["decided_at"] = utc_timestamp()
            if action == "reject":
                record["status"] = "rejected"
                append_training_jsonl(self._staging, [{key: record[key] for key in ("id", "status", "decided_at")}])
                if self._guard.allows(record["url"], record["title"], record["text"]):
                    return record
                return {key: record[key] for key in ("id", "status", "decided_at")}
            if action == "edit":
                identifier = _text_hash(edited_text)
                if any(
                    row["id"] != record["id"] and identifier in (row["id"], row.get("text_hash"))
                    for path in (self._staging, self._corpus) for row in read_jsonl(path)
                ):
                    raise ValueError("Исправленный текст дублирует уже собранный материал.")
                record["text"] = edited_text
                record["text_hash"] = identifier
            if not self._guard.allows(record["url"], record["title"], record["text"]):
                raise ValueError("Веб-материал заблокирован правилами тем.")
            if "secret" in self._judge.check(record["url"], record["title"]).reasons:
                raise ValueError("Метаданные веб-материала отклонены проверкой качества.")
            record["tags"] = self._judge.require(record["text"])
            record["status"] = "edited" if action == "edit" else "approved"
            append_training_jsonl(self._corpus, [record])
            return record


_DEFAULT = WebTools()


def web_search(query: str) -> list[dict[str, str]]:
    return _DEFAULT.web_search(query)


def fetch_url(url: str) -> str:
    return _DEFAULT.fetch_url(url)


def list_pending(limit: int = 10) -> list[dict]:
    return _DEFAULT.list_pending(limit)


def decide(index_or_id: int | str, action: str, edited_text: str | None = None) -> dict:
    return _DEFAULT.decide(index_or_id, action, edited_text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m web_tools", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("search").add_argument("query")
    fetch = commands.add_parser("fetch")
    fetch.add_argument("url")
    fetch.add_argument("--stage", action="store_true", help="войти в admin_mode и поставить материал в очередь")
    commands.add_parser("pending").add_argument("--limit", type=int, default=10)
    decision = commands.add_parser("decide")
    decision.add_argument("index_or_id")
    decision.add_argument("action", choices=("approve", "reject", "edit"))
    decision.add_argument("--text-file", type=Path, help="исправленный текст в UTF-8 для edit")
    args = parser.parse_args(argv)
    identity = IdentityRebrander()
    try:
        if (args.command in ("pending", "decide") or args.command == "fetch" and args.stage) and not ADMIN_SESSION.admin_mode:
            reply = ADMIN_SESSION.handle_command("/admin")
            if not ADMIN_SESSION.admin_mode:
                raise PermissionError(reply)
        if args.command == "search":
            result = web_search(args.query)
        elif args.command == "fetch":
            print(identity.display(fetch_url(args.url)))
            return 0
        elif args.command == "pending":
            result = list_pending(args.limit)
        else:
            identifier = args.index_or_id
            if re.fullmatch(r"-?\d{1,12}", identifier):
                identifier = int(identifier)
            text = args.text_file.read_text(encoding="utf-8-sig") if args.text_file else None
            result = decide(identifier, args.action, text)
        print(identity.display(json.dumps(result, ensure_ascii=False, indent=2)))
    except (OSError, ValueError, WebError) as error:
        parser.exit(1, f"{identity.display(str(error))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
