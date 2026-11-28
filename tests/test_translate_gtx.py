"""Free translation segments, caching and error mapping (no network)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import httpx

from peach import translate_gtx
from peach.translate_gtx import (
    GtxError, SEGMENT_LIMIT, _load_cache, segments, translate_fields, translate_text,
)


def client_returning(payload=None, status=200):
    """一个替身客户端：记录请求并按预设回应。"""

    response = Mock()
    response.status_code = status
    response.json = Mock(return_value=payload if payload is not None else {})
    return Mock(get=Mock(return_value=response))


class SegmentTests(unittest.TestCase):
    def test_roundtrip_limit_and_separator_shape(self):
        paragraph = "。".join(f"第{i}句话" for i in range(200)) + "。"
        text = "短标题\n" + paragraph + "\n\n" + "x" * (SEGMENT_LIMIT * 2) + "\n结尾行"
        pieces = segments(text)
        self.assertGreater(len(pieces), 1)
        self.assertEqual("".join(part + separator for part, separator in pieces), text)
        for part, _ in pieces:
            self.assertLessEqual(len(part), SEGMENT_LIMIT)
            self.assertFalse(part.startswith("\n"))
            self.assertEqual(part, part.rstrip("\n"))

    def test_empty_text_has_no_segments(self):
        self.assertEqual(segments(""), [])


class TranslationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        translate_gtx._CACHE = None
        translate_gtx._CACHE_ROOT = None

    def test_blank_input_skips_the_network(self):
        client = client_returning({"translation": "译"})
        self.assertEqual(translate_text(client, "   \n  ", "zh-CN", state_root=self.root), "")
        client.get.assert_not_called()

    def test_hit_and_miss_are_cached_per_target(self):
        client = client_returning({"translation": "译文"})
        first = translate_text(client, "眼鏡の人", "zh-CN", state_root=self.root)
        second = translate_text(client, "眼鏡の人", "zh-CN", state_root=self.root)
        self.assertEqual((first, second), ("译文", "译文"))
        self.assertEqual(client.get.call_count, 1)
        other = translate_text(client, "眼鏡の人", "zh-TW", state_root=self.root)
        self.assertEqual(other, "译文")
        self.assertEqual(client.get.call_count, 2)
        self.assertIn("query.targetLanguage", client.get.call_args.kwargs.get("params", {}))

    def test_long_text_is_sent_segment_by_segment(self):
        text = "。".join(["これはテストです"] * 900)
        client = client_returning({"translation": "段"})
        translate_text(client, text, "zh-CN", state_root=self.root)
        self.assertGreater(client.get.call_count, 1)
        for call in client.get.call_args_list:
            self.assertLessEqual(len(call.kwargs["params"]["query.text"]), SEGMENT_LIMIT)

    def test_http_failures_map_to_user_codes(self):
        cases = [
            (client_returning(status=429), "freeRateLimited"),
            (client_returning(status=500), "freeUnavailable"),
            (client_returning(payload={"nothing": 1}), "invalidOutput"),
        ]
        for client, kind in cases:
            with self.subTest(kind=kind):
                with self.assertRaises(GtxError) as raised:
                    translate_text(client, "タイトル", "zh-CN", state_root=self.root)
                self.assertEqual(raised.exception.kind, kind)

    def test_transport_errors_map_to_free_unavailable(self):
        client = Mock(get=Mock(side_effect=httpx.HTTPError("boom")))
        with self.assertRaises(GtxError) as raised:
            translate_text(client, "タイトル", "zh-CN", state_root=self.root)
        self.assertEqual(raised.exception.kind, "freeUnavailable")

    def test_failed_requests_are_not_cached(self):
        client = client_returning(status=500)
        with self.assertRaises(GtxError):
            translate_text(client, "タイトル", "zh-CN", state_root=self.root)
        self.assertEqual(_load_cache(self.root), {})

    def test_fields_keep_empty_in_and_empty_out(self):
        client = client_returning({"translation": "訳"})
        values = translate_fields(client, "", "あらすじ", "zh-CN", state_root=self.root)
        self.assertEqual(values, {"title": "", "summary": "訳"})
        self.assertEqual(client.get.call_count, 1)

    def test_cache_survives_a_process_restart(self):
        writing = client_returning({"translation": "訳"})
        first = translate_fields(writing, "題名", "あらすじ", "zh-CN", state_root=self.root)
        self.assertEqual(first, {"title": "訳", "summary": "訳"})
        stored = json.loads((self.root / "gtx-translations.json").read_text(encoding="utf-8"))
        self.assertEqual(len(stored), 2)
        translate_gtx._CACHE = None
        translate_gtx._CACHE_ROOT = None
        reading = client_returning({"translation": "未被使用"})
        second = translate_fields(reading, "題名", "あらすじ", "zh-CN", state_root=self.root)
        self.assertEqual(second["title"], "訳")
        reading.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
