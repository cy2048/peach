"""Google 公共翻译（gtx）：免配置的作品标题与简介翻译。

`web_ai_library` 的翻译任务在没有可用的 AI 服务时回退到这条路径；结果与 AI 翻译
共用同一张复核卡（token 由那边签发），确认后才落库。接口是 Chrome 内置翻译公开使用的
`translate-pa.googleapis.com`：随请求发送的 key 是 Chrome 发行版里的公共常量，不是
Peach 或用户提供的凭据，不携带任何账号身份。

- **出口**：复用共享 `http_transport.client`（Peach 代理设置在其上展开），本模块不
  构造任何 HTTP 客户端。
- **分段**：接口用 GET 查询串携带原文，单段保守限制在 1200 个字符；切口优先落在换行处
  （连续换行归前段），其次句末标点，两者都太靠前时硬切。片段尾部的换行剥出来当分隔符，
  译文按同一分隔符接回，段落结构得以保留。标题与简介分别翻译，互不拼接。
- **缓存**：按 `目标语言 + 原文` 的 SHA-256 记在 `<follow_state_root>/gtx-translations.json`，
  进程内共享一份；命中不联网，失败不写缓存。库满时删最旧的条目。
- **失败**：网络与超时归 `freeUnavailable`，HTTP 429 归 `freeRateLimited`，其余非 200
  或返回里没有译文归 `freeUnavailable`，解析出的译文为空归 `invalidOutput`；这些 code
  落在 `server.json` 的 `api.aiLibrary.*` 命名空间，由 `web_ai_library` 转 502。
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path

import httpx

from .fsutil import atomic_write_text

#: Chrome 内置翻译使用的公共接口常量：发行版里的固定 key，不是用户凭据。
ENDPOINT = "https://translate-pa.googleapis.com/v1/translate"
PUBLIC_KEY = "AIzaSyDLEeFI5OtFBwYBIoK_jj5m32rZK5CkCXA"
#: 源语言固定日文：作品标题与简介的既定采集对象是日文原题；Google 对不匹配的源语言
#: 输入仍按目标语言返回译文，异常形状交由复核卡兜底。
SOURCE_LANGUAGE = "ja"
#: 单段原文上限：GET 查询串对长度的容忍度各家中间层不一，1200 字符留足余量。
SEGMENT_LIMIT = 1200
#: 缓存文件名与容量：命中不联网；满时按写入序淘汰最旧的。
CACHE_NAME = "gtx-translations.json"
CACHE_CAPACITY = 5000
#: 单段请求超时：整体任务的最长耗时约等于 段数 × 超时。
REQUEST_TIMEOUT = 20.0


class GtxError(Exception):
    """转成 `api.aiLibrary.{kind}` 的接口失败。"""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def segments(text: str, limit: int = SEGMENT_LIMIT) -> list[tuple[str, str]]:
    """切成 (片段, 后随分隔符)；逐项按序拼回等于原文，单片段长度不超 limit。

    切片点优先落在换行处（连续换行归前段，空行不单独成段），其次落在句末标点后，
    两处都太靠前时在窗口尽头硬切。片段尾部的换行剥出来当分隔符，译文按同一分隔符
    接回，段落结构得以保留。空文本返回空表。
    """

    if not text:
        return []
    cuts = [0]
    while text[cuts[-1]:]:
        start = cuts[-1]
        boundary = start + limit
        if len(text) <= boundary:
            cuts.append(len(text))
            break
        window = text[start:boundary]
        newline = window.rfind("\n")
        if newline >= limit // 2:
            cuts.append(start + newline + 1)
            continue
        cut = 0
        for mark in ("。", "．", ".", "！", "!", "？", "?"):
            position = window.rfind(mark)
            if position >= 0:
                cut = max(cut, position + len(mark))
        if cut >= limit // 2:
            cuts.append(start + cut)
        else:
            cuts.append(boundary)
    pieces: list[tuple[str, str]] = []
    for index in range(1, len(cuts)):
        piece = text[cuts[index - 1]:cuts[index]]
        stripped = piece.rstrip("\n")
        pieces.append((stripped, piece[len(stripped):]))
    return pieces


def _cache_path(state_root: Path | None) -> Path | None:
    return state_root / CACHE_NAME if state_root is not None else None


def _load_cache(state_root: Path | None) -> OrderedDict[str, str]:
    path = _cache_path(state_root)
    if path is None or not path.exists():
        return OrderedDict()
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return OrderedDict()
    if not isinstance(stored, dict):
        return OrderedDict()
    loaded = OrderedDict()
    for key, value in stored.items():
        if isinstance(key, str) and isinstance(value, str) and len(loaded) < CACHE_CAPACITY:
            loaded[key] = value
    return loaded


def _save_cache(state_root: Path | None, entries: "OrderedDict[str, str]") -> None:
    path = _cache_path(state_root)
    if path is None:
        return
    try:
        atomic_write_text(path, json.dumps(entries, ensure_ascii=False))
    except OSError:
        pass


def _lookup(entries: "OrderedDict[str, str]", key: str) -> str | None:
    if key in entries:
        entries.move_to_end(key)
        return entries[key]
    return None


def _record(entries: "OrderedDict[str, str]", key: str, value: str) -> None:
    entries[key] = value
    entries.move_to_end(key)
    while len(entries) > CACHE_CAPACITY:
        entries.popitem(last=False)


def _fetch_segment(client, segment: str, target: str) -> str:
    """请求单个片段并解出译文；失败抛 `GtxError`。"""

    params = {
        "params.client": "gtx",
        "dataTypes": "TRANSLATION",
        "key": PUBLIC_KEY,
        "query.sourceLanguage": SOURCE_LANGUAGE,
        "query.targetLanguage": target,
        "query.text": segment,
    }
    try:
        response = client.get(ENDPOINT, params=params, timeout=REQUEST_TIMEOUT)
    except httpx.HTTPError:
        raise GtxError("freeUnavailable") from None
    if response.status_code == 429:
        raise GtxError("freeRateLimited")
    if response.status_code != 200:
        raise GtxError("freeUnavailable")
    try:
        payload = response.json()
    except ValueError:
        raise GtxError("freeUnavailable") from None
    translation = payload.get("translation") if isinstance(payload, dict) else None
    if not isinstance(translation, str) or not translation.strip():
        raise GtxError("invalidOutput")
    return translation


def translate_text(client, text: str, target: str, *, state_root: Path | None = None,
                   entries: "OrderedDict[str, str] | None" = None) -> str:
    """把一段文本翻成目标语言；空文本返回空串，不发出任何请求。

    不传 `entries` 时自持缓存：开始时读盘，结束时无论成败都写回（已译片段的缓存
    保留）。传共享缓存字典时读写盘由调用方管。
    """

    return _translate(client, text, target, state_root=state_root, entries=entries)[0]


def _translate(client, text: str, target: str, *, state_root: Path | None,
               entries: "OrderedDict[str, str] | None") -> tuple[str, bool]:
    """`translate_text` 的实现：返回译文与是否有新缓存条目。"""

    if not text.strip():
        return "", False
    owned = _load_cache(state_root) if entries is None else entries
    translated: list[str] = []
    refreshed = False
    try:
        for segment, separator in segments(text):
            key = hashlib.sha256(f"{target}\x00{segment}".encode("utf-8")).hexdigest()
            piece = _lookup(owned, key)
            if piece is None:
                piece = _fetch_segment(client, segment, target)
                _record(owned, key, piece)
                refreshed = True
            translated.append(piece + separator)
    finally:
        if entries is None:
            _save_cache(state_root, owned)
    return "".join(translated).strip(), refreshed


_LOCK = threading.Lock()
_CACHE: "OrderedDict[str, str] | None" = None
_CACHE_ROOT: Path | None = None


def translate_fields(client, title: str, summary: str, target: str, *, state_root: Path | None) -> dict[str, str]:
    """`web_ai_library` 的入口：标题与简介各自翻译，空输入保持空输出（与 AI 路径一致）。"""

    global _CACHE, _CACHE_ROOT
    with _LOCK:
        if _CACHE is None or _CACHE_ROOT != (state_root or None):
            _CACHE = _load_cache(state_root)
            _CACHE_ROOT = state_root
        entries = _CACHE
    title_text, title_refreshed = _translate(client, title, target, state_root=state_root, entries=entries)
    summary_text, summary_refreshed = _translate(client, summary, target, state_root=state_root, entries=entries)
    if title_refreshed or summary_refreshed:
        with _LOCK:
            _save_cache(state_root, entries)
    return {"title": title_text, "summary": summary_text}
