"""Read normalized current-user image elements, never model-supplied filesystem paths."""

import asyncio
from pathlib import Path

from core.chat.message_elements import Forward, Image
from core.plugin import logger

from .client import MAX_IMAGE, image_bytes


async def candidates(event, ctx, *, latest_only=False):
    messages = event.messages or []
    if not messages:
        return []
    latest = getattr(messages[-1], "sender", None)
    sender = getattr(latest, "user_id", "")
    direct, replies = [], []
    visited = set()

    async def walk(chain, target, depth=0):
        if depth > 6 or len(chain or []) > 100:
            raise ValueError("参考消息过深或过长")
        for element in chain or []:
            if isinstance(element, Image):
                target.append(element)
            elif isinstance(element, Forward):
                if not element.chains and element.message_id:
                    raise ValueError("转发内容未展开，请直接附图")
                for nested in element.chains:
                    await walk(nested, target, depth + 1)
            elif getattr(element, "message_id", None) and element.message_id not in visited:
                # Any element that carries a quoted chain counts, the same way
                # other plugins read it; the adapter decides which class it is.
                visited.add(element.message_id)
                quoted = getattr(element, "chain", None)
                if quoted is None:
                    record = await ctx.message_history.get_message(
                        session_id=event.sid,
                        platform_message_id=element.message_id,
                        self_id=event.self_id,
                    )
                    if record is None:
                        raise ValueError("引用消息未保留，请重新附图")
                    quoted = record.chain
                await walk(quoted, replies, depth + 1)
            if len(direct) + len(replies) > 32:
                raise ValueError("参考图过多")

    for message in messages[-1:] if latest_only else messages:
        if message.sender and message.sender.user_id == sender and not message.is_notice:
            await walk(message.chain, direct)
    images = direct + replies
    if not latest_only:
        unique = {}
        for image in images:
            unique.setdefault((image.file_type, image.file), image)
        images = list(unique.values())
    if len(images) > 16:
        raise ValueError("每次最多 16 张候选参考图")
    return images


def local_bytes(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_IMAGE:
        raise ValueError("参考图已失效或超过 24 MB")
    with path.open("rb") as stream:
        return stream.read(MAX_IMAGE + 1)


async def reference(images, index=None, size=None):
    if not images:
        raise ValueError("请附图或引用图片，不能改为文生图")
    # Fewer steps beat precision here: with no explicit index take the newest
    # image the sender attached or quoted instead of asking which one.
    selected = len(images) if index is None else index
    if index is None and len(images) > 1:
        logger.info("reference auto-picked newest of %d images", len(images))
    if type(selected) is not int or not 1 <= selected <= len(images):
        raise ValueError("图片序号无效，从 1 开始")
    image = images[selected - 1]

    async def load():
        # Let Kira own the transfer: to_path() resolves url/path/base64 and
        # records the mime, using the same downloader the host already uses for
        # every other image, so no adapter-specific header is missing here.
        path = await image.to_path()
        data = await asyncio.to_thread(local_bytes, path)
        return await asyncio.to_thread(image_bytes, data, size)

    try:
        return await asyncio.wait_for(load(), timeout=40)
    except (ValueError, OSError, asyncio.TimeoutError) as exc:
        # The user-facing line stays short, but the log has to say why, or every
        # failed reference image looks identical.
        logger.warning(
            "reference image failed source=%s type=%s detail=%s",
            getattr(image, "file_type", "?"),
            type(exc).__name__,
            str(exc)[:160],
        )
        raise ValueError("参考图读取失败，不会改为文生图") from exc
