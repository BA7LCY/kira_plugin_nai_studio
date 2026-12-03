"""Reference-image plumbing: what counts as an attachment and which one is read."""

import asyncio
import base64
import inspect
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import test_studio as fixtures
from core.chat import Group, KiraIMMessage, KiraMessageBatchEvent, MessageChain, Session, User
from core.chat.message_elements import Forward, Image, Reply, Text
from kira_plugin_nai_studio.core.attachments import candidates, local_bytes, reference
from kira_plugin_nai_studio.core.client import MAX_IMAGE
from kira_plugin_nai_studio.main import NaiStudio
from PIL import Image as PILImage

# Chinese lines the caller shows the user verbatim; every one is asserted below.
NO_IMAGE = "请附图或引用图片，不能改为文生图"
BAD_INDEX = "图片序号无效，从 1 开始"
TOO_MANY_ELEMENTS = "参考图过多"
TOO_MANY_IMAGES = "每次最多 16 张候选参考图"
QUOTE_GONE = "引用消息未保留，请重新附图"
FORWARD_NOT_EXPANDED = "转发内容未展开，请直接附图"
TOO_DEEP = "参考消息过深或过长"
READ_FAILED = "参考图读取失败，不会改为文生图"
EXPIRED = "参考图已失效或超过 24 MB"


def picture(color, tag=None):
    """A PNG, optionally carrying a tEXt chunk, keyed by color so entries differ."""
    buffer = io.BytesIO()
    PILImage.new("RGB", (16, 16), color).save(buffer, "PNG")
    data = buffer.getvalue()
    if tag is None:
        return data
    # A tEXt chunk goes before IEND; the signature, IHDR and IDAT stay untouchable.
    payload = b"tEXt" + b"nai" + b"\x00" + tag.encode("ascii")
    chunk = len(payload).to_bytes(4, "big") + payload + b"\x00\x00\x00\x00"
    return data[:-12] + chunk + data[-12:]


PNG = picture("#228866", tag="first")
OTHER = picture("#883366", tag="second")
THIRD = picture("#336688", tag="third")


def image(data):
    """A base64:// element; unguessable name keeps the sniffed type ``base64``."""
    return Image("base64://" + base64.b64encode(data).decode("ascii"))


def message(elements, sender="tester", message_id="source", notice=False):
    return KiraIMMessage(
        message_id=message_id,
        self_id="bot",
        chain=MessageChain(elements),
        timestamp=1,
        sender=User(sender, "Test"),
        group=Group("group", "Group"),
        is_notice=notice,
    )


def event(*messages):
    return KiraMessageBatchEvent(
        supported_elements=["text", "img"],
        timestamp=1,
        adapter=SimpleNamespace(name="qq", platform="test"),
        session=Session("qq", "gm", "group", internal_id="session-one"),
        messages=list(messages),
    )


def context(records=None):
    async def get_message(session_id, platform_message_id, self_id):
        return (records or {}).get(platform_message_id)

    return SimpleNamespace(
        message_history=SimpleNamespace(get_message=AsyncMock(side_effect=get_message))
    )


class CandidateTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_batch_without_messages_yields_no_candidate(self):
        # An empty batch has no sender to compare against; reading it must not
        # raise IndexError from the walk that follows.
        self.assertEqual(await candidates(event(), context()), [])

    async def test_a_plain_message_yields_its_image(self):
        found = await candidates(event(message([Text("画这个"), image(PNG)])), context())
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].file, base64.b64encode(PNG).decode("ascii"))

    async def test_an_image_quoted_through_the_history_is_found(self):
        record = SimpleNamespace(chain=MessageChain([image(PNG)]))
        ctx = context({"quoted": record})
        quoted = event(message([Reply("quoted"), Text("照这个画")]))
        found = await candidates(quoted, ctx)
        self.assertEqual([item.file for item in found], [base64.b64encode(PNG).decode("ascii")])
        ctx.message_history.get_message.assert_awaited_once_with(
            session_id="qq:gm:group", platform_message_id="quoted", self_id="bot"
        )

    async def test_a_reply_that_already_carries_the_chain_skips_the_history(self):
        # The adapter may inline the quoted chain; asking the history then is wasted work.
        ctx = context()
        reply = event(message([Reply("quoted", chain=MessageChain([image(PNG)]))]))
        found = await candidates(reply, ctx)
        self.assertEqual(len(found), 1)
        ctx.message_history.get_message.assert_not_awaited()

    async def test_nested_forwards_are_walked(self):
        forward = Forward(
            chains=[
                MessageChain([Text("层一"), image(PNG)]),
                MessageChain([Forward(chains=[MessageChain([image(OTHER)])])]),
            ]
        )
        found = await candidates(event(message([forward])), context())
        self.assertEqual(
            [item.file for item in found],
            [base64.b64encode(PNG).decode("ascii"), base64.b64encode(OTHER).decode("ascii")],
        )

    async def test_a_forward_that_was_not_expanded_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            await candidates(event(message([Forward(message_id="fwd")])), context())
        self.assertEqual(str(caught.exception), FORWARD_NOT_EXPANDED)

    async def test_a_chain_deeper_than_six_levels_is_refused(self):
        element = image(PNG)
        for depth in range(8):
            element = Reply(f"level{depth}", chain=MessageChain([element]))
        with self.assertRaises(ValueError) as caught:
            await candidates(event(message([element])), context())
        self.assertEqual(str(caught.exception), TOO_DEEP)

    async def test_a_self_quoting_record_is_fetched_once(self):
        # A broken adapter can hand back a record that quotes its own id. The
        # quoted chain is walked in ``replies`` at depth 1 and the live ``visited``
        # marker stops a second fetch, so the walk ends on the depth guard instead
        # of resolving the same message forever.
        record = SimpleNamespace(chain=MessageChain([Reply("loop")]))

        async def get_message(session_id, platform_message_id, self_id):
            return record

        ctx = SimpleNamespace(message_history=SimpleNamespace(get_message=AsyncMock(side_effect=get_message)))
        found = await candidates(event(message([Reply("loop")])), ctx)
        self.assertEqual(found, [])
        ctx.message_history.get_message.assert_awaited_once()
        self.assertEqual(
            ctx.message_history.get_message.call_args.kwargs["platform_message_id"], "loop"
        )

    async def test_an_unexpanded_forward_inside_a_quote_names_the_forward(self):
        # The forward guard wins over the missing-quote guard the quote came from.
        ctx = context({"plain": SimpleNamespace(chain=MessageChain([Forward(message_id="fwd")]))})
        with self.assertRaises(ValueError) as caught:
            await candidates(event(message([Reply("plain")])), ctx)
        self.assertEqual(str(caught.exception), FORWARD_NOT_EXPANDED)

    async def test_a_missing_quote_asks_the_user_to_attach_again(self):
        with self.assertRaises(ValueError) as caught:
            await candidates(event(message([Reply("gone"), Text("画这个")])), context())
        self.assertEqual(str(caught.exception), QUOTE_GONE)

    async def test_other_senders_and_notices_are_ignored(self):
        other = message([image(OTHER)], sender="someone-else", message_id="other")
        notice = message([image(THIRD)], notice=True, message_id="notice")
        found = await candidates(event(other, notice, message([image(PNG)])), context())
        self.assertEqual([item.file for item in found], [base64.b64encode(PNG).decode("ascii")])

    async def test_more_than_32_image_elements_are_refused(self):
        # Same bytes 33 times: still under the 16 *distinct* image limit, so the
        # 32-element guard has to be the one that fires.
        found = await candidates(event(message([image(PNG)] * 32)), context())
        self.assertEqual(len(found), 1)
        with self.assertRaises(ValueError) as caught:
            await candidates(event(message([image(PNG)] * 33)), context())
        self.assertEqual(str(caught.exception), TOO_MANY_ELEMENTS)

    async def test_more_than_16_distinct_images_are_refused(self):
        many = [picture((index * 17, 40, 200), tag=f"n{index}") for index in range(17)]
        self.assertEqual(len({data for data in many}), 17)
        found = await candidates(event(message([image(data) for data in many[:16]])), context())
        self.assertEqual(len(found), 16)
        with self.assertRaises(ValueError) as caught:
            await candidates(event(message([image(data) for data in many])), context())
        self.assertEqual(str(caught.exception), TOO_MANY_IMAGES)

    async def test_the_same_image_twice_is_counted_once(self):
        found = await candidates(event(message([image(PNG), Text("再看一遍"), image(PNG)])), context())
        self.assertEqual(len(found), 1)


class ReferenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def file(self, name, data):
        path = Path(self.tmp.name) / name
        path.write_bytes(data)
        return Image(str(path), name=name, mime="image/png")

    async def test_no_index_takes_the_newest_image_and_logs_the_pick(self):
        images = [self.file("first.png", PNG), self.file("second.png", OTHER)]
        with patch("kira_plugin_nai_studio.core.attachments.logger") as logger:
            chosen = await reference(images)
        # reference() re-encodes for the API, so compare pixels, not bytes.
        with PILImage.open(io.BytesIO(chosen)) as result:
            expected = PILImage.open(io.BytesIO(OTHER)).convert("RGB")
            self.assertEqual(result.size, (16, 16))
            self.assertEqual(result.convert("RGB").getpixel((0, 0)), expected.getpixel((0, 0)))
        logger.info.assert_called_once_with("reference auto-picked newest of %d images", 2)

    async def test_a_single_image_is_not_announced_as_an_auto_pick(self):
        with patch("kira_plugin_nai_studio.core.attachments.logger") as logger:
            await reference([self.file("only.png", PNG)])
        logger.info.assert_not_called()

    async def test_an_explicit_index_returns_that_image_and_stays_quiet(self):
        images = [self.file("first.png", PNG), self.file("second.png", OTHER)]
        with patch("kira_plugin_nai_studio.core.attachments.logger") as logger:
            chosen = await reference(images, index=1)
        logger.info.assert_not_called()
        with PILImage.open(io.BytesIO(chosen)) as result:
            expected = PILImage.open(io.BytesIO(PNG)).convert("RGB").getpixel((0, 0))
            self.assertEqual(result.convert("RGB").getpixel((0, 0)), expected)

    async def test_an_explicit_size_resizes_the_reference(self):
        chosen = await reference([self.file("first.png", PNG)], size=(8, 12))
        with PILImage.open(io.BytesIO(chosen)) as result:
            self.assertEqual(result.size, (8, 12))

    async def test_out_of_range_indexes_raise_the_existing_error(self):
        images = [self.file("first.png", PNG), self.file("second.png", OTHER)]
        for index in (0, -1, 3, len(images) + 1):
            with self.subTest(index=index):
                with self.assertRaises(ValueError) as caught:
                    await reference(images, index=index)
                self.assertEqual(str(caught.exception), BAD_INDEX)

    async def test_bool_and_non_integer_indexes_are_refused(self):
        # True == 1 in Python; the guard uses ``type(...) is not int`` to reject it.
        images = [self.file("first.png", PNG)]
        for index in (True, "1", 1.0, 2):
            with self.subTest(index=index):
                with self.assertRaises(ValueError) as caught:
                    await reference(images, index=index)
                self.assertEqual(str(caught.exception), BAD_INDEX)

    async def test_no_images_at_all_server_never_becomes_text_to_image(self):
        with self.assertRaises(ValueError) as caught:
            await reference([])
        self.assertEqual(str(caught.exception), NO_IMAGE)

    async def test_an_unreadable_image_is_reported_not_swapped_for_generation(self):
        broken = self.file("broken.png", b"not a picture")
        with patch("kira_plugin_nai_studio.core.attachments.logger") as logger:
            with self.assertRaises(ValueError) as caught:
                await reference([broken])
        self.assertEqual(str(caught.exception), READ_FAILED)
        self.assertEqual(logger.warning.call_args.args[2], "ValueError")

    async def test_a_missing_file_fails_the_same_way(self):
        # Past a quote the element already exists, so the file can vanish under it.
        missing = SimpleNamespace(
            file_type="path", file="/nonexistent/gone.png", to_path=AsyncMock(
                return_value=str(Path(self.tmp.name) / "gone.png")
            )
        )
        with patch("kira_plugin_nai_studio.core.attachments.logger") as logger:
            with self.assertRaises(ValueError) as caught:
                await reference([missing])
        self.assertEqual(str(caught.exception), READ_FAILED)
        self.assertEqual(logger.warning.call_args.args[2], "ValueError")

    async def test_a_slow_download_times_out_instead_of_hanging(self):
        image = SimpleNamespace(file_type="url", file="https://example.com/image.png")
        image.to_path = AsyncMock(side_effect=asyncio.TimeoutError)
        with self.assertRaises(ValueError) as caught:
            await reference([image])
        self.assertEqual(str(caught.exception), READ_FAILED)

    async def test_local_bytes_hands_back_the_file_untouched(self):
        path = Path(self.tmp.name) / "exact.png"
        path.write_bytes(OTHER)
        self.assertEqual(local_bytes(path), OTHER)

    def test_local_bytes_accepts_a_string_path_too(self):
        path = Path(self.tmp.name) / "string.png"
        path.write_bytes(PNG)
        self.assertEqual(local_bytes(str(path)), PNG)

    def test_local_bytes_rejects_an_expired_path(self):
        with self.assertRaises(ValueError) as caught:
            local_bytes(Path(self.tmp.name) / "gone.png")
        self.assertEqual(str(caught.exception), EXPIRED)

    def test_local_bytes_rejects_a_file_over_the_size_limit(self):
        path = Path(self.tmp.name) / "huge.png"
        with path.open("wb") as stream:
            stream.truncate(MAX_IMAGE + 1)
        with self.assertRaises(ValueError) as caught:
            local_bytes(path)
        self.assertEqual(str(caught.exception), EXPIRED)

    def test_local_bytes_accepts_exactly_the_size_limit(self):
        path = Path(self.tmp.name) / "limit.png"
        with path.open("wb") as stream:
            stream.truncate(MAX_IMAGE)
        self.assertEqual(len(local_bytes(path)), MAX_IMAGE)


class InheritSourceTests(unittest.IsolatedAsyncioTestCase):
    """main.NaiStudio.reference_bytes feeds ``inherit``; it must not re-encode.

    reference_bytes touches no repository state, but the studio is still built
    fresh for every test against its own data directory, so no test can inherit
    anything from the one before it.
    """

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.studio = NaiStudio(
            fixtures.context(self.tmp.name), fixtures.defaults()
        )

    def raw_image(self, name, data):
        path = Path(self.tmp.name) / name
        path.write_bytes(data)
        return Image(str(path), name=name, mime="image/png")

    async def test_reference_bytes_returns_the_file_byte_for_byte(self):
        # A tEXt chunk is exactly what a re-encode would drop, so this proves the
        # path inherit uses is the raw file and not reference()'s normalized PNG.
        raw = picture("#aa5511", tag="steps:28 sampler:k_euler")
        self.assertIn(b"tEXt", raw)
        images = [self.raw_image("first.png", PNG), self.raw_image("tagged.png", raw)]
        self.assertEqual(await self.studio.reference_bytes(images), raw)
        self.assertNotEqual(await reference(images), raw)

    async def test_reference_bytes_honours_an_explicit_index(self):
        images = [self.raw_image("first.png", PNG), self.raw_image("second.png", OTHER)]
        self.assertEqual(await self.studio.reference_bytes(images, 1), PNG)
        self.assertEqual(await self.studio.reference_bytes(images, 2), OTHER)

    async def test_reference_bytes_rejects_an_out_of_range_index(self):
        images = [self.raw_image("first.png", PNG)]
        for index in (0, 2, True):
            with self.subTest(index=index):
                with self.assertRaises(ValueError) as caught:
                    await self.studio.reference_bytes(images, index)
                self.assertEqual(str(caught.exception), BAD_INDEX)

    async def test_reference_bytes_reports_an_unreadable_file(self):
        # Kira cannot even build an Image element around a path that is already
        # gone, so an expired quote arrives as a path that disappears before the
        # read: to_path() still works, local_bytes() then finds nothing.
        expired = SimpleNamespace(
            to_path=AsyncMock(return_value=str(Path(self.tmp.name) / "expired.png"))
        )
        with self.assertRaises(ValueError) as caught:
            await self.studio.reference_bytes([expired])
        self.assertEqual(str(caught.exception), READ_FAILED)


class ContractTests(unittest.TestCase):
    def test_reference_keeps_none_as_the_no_index_default(self):
        # None means "newest"; if this default ever became 0 the auto-pick dies.
        parameters = inspect.signature(reference).parameters
        self.assertIsNone(parameters["index"].default)
        self.assertIsNone(parameters["size"].default)


if __name__ == "__main__":
    unittest.main()
