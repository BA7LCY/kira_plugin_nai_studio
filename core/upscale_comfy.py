"""连接已有 ComfyUI 服务，只提交一次并取回本次指定节点的回图。"""

import asyncio
import json
import re
from uuid import uuid4

from aiohttp import FormData

from .upscale_http import read_image, read_object

MODEL = "realesrganX4plusAnime_v1.pt"
NODE_TYPES = {"NAI Input": "LoadImage", "NAI Scale": "ImageScale", "NAI Output": "SaveImage"}
_ID = re.compile(r"[a-zA-Z0-9_-]{1,80}\Z")


def _builtin_workflow():
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "NAI Input"}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": MODEL}},
        "3": {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]},
        },
        "4": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["3", 0],
                "upscale_method": "lanczos",
                "width": 1024,
                "height": 1024,
                "crop": "disabled",
            },
            "_meta": {"title": "NAI Scale"},
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {"images": ["4", 0], "filename_prefix": ""},
            "_meta": {"title": "NAI Output"},
        },
    }


def _bindings(graph):
    found = {}
    for key, node in graph.items():
        if (
            not _ID.fullmatch(key)
            or not isinstance(node, dict)
            or not isinstance(node.get("inputs"), dict)
        ):
            raise ValueError("ComfyUI 工作流须导出为 API 格式，每个节点需要 inputs")
        if not isinstance(node.get("class_type"), str) or not node["class_type"]:
            raise ValueError("ComfyUI 工作流节点缺少类型，请重新导出 API 格式")
        meta = node.get("_meta")
        title = meta.get("title") if isinstance(meta, dict) else None
        if not isinstance(title, str) or title not in NODE_TYPES:
            continue
        if title in found or node.get("class_type") != NODE_TYPES[title]:
            raise ValueError(f"ComfyUI 工作流只允许一个 {title}，类型须为 {NODE_TYPES[title]}")
        found[title] = key
    if found.keys() != NODE_TYPES.keys():
        raise ValueError("ComfyUI 工作流缺少 NAI Input、NAI Scale 或 NAI Output 节点，请核对标题")
    return found


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("ComfyUI 工作流不能包含重复的键")
    return obj


def validate_workflow(value: str) -> dict:
    if not isinstance(value, str) or len(value) > 16000:
        raise ValueError("ComfyUI 工作流须为不超过 16000 字的 API JSON")
    if not value.strip():
        return _builtin_workflow()
    try:
        graph = json.loads(value, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("ComfyUI 工作流 JSON 无效，请重新导出 API 格式") from None
    if not isinstance(graph, dict) or not 1 <= len(graph) <= 64:
        raise ValueError("ComfyUI 工作流须是 1–64 个节点的 API 格式对象")
    _bindings(graph)
    return graph


async def _upload(session, base_url, data, name):
    form = FormData()
    form.add_field("image", data, filename=name, content_type="image/png")
    form.add_field("type", "input")
    async with session.post(
        f"{base_url}/upload/image", data=form, allow_redirects=False
    ) as response:
        saved = await read_object(response, "ComfyUI 收图")
    # 不使用上游任意回填路径，只允许读取这次上传的临时名。
    if saved.get("name") != name or saved.get("type") != "input" or saved.get("subfolder") != "":
        raise ValueError("ComfyUI 没有确认本次上传的图片，未提交工作流")


async def _run(session, base_url, graph):
    async with session.post(
        f"{base_url}/prompt", json={"prompt": graph}, allow_redirects=False
    ) as response:
        accepted = await read_object(response, "ComfyUI 提交工作流")
    prompt_id = accepted.get("prompt_id")
    if not isinstance(prompt_id, str) or not _ID.fullmatch(prompt_id):
        raise ValueError("ComfyUI 没有确认任务编号，这次没有重发")
    return prompt_id


async def _wait(session, base_url, prompt_id, output_id, prefix):
    while True:
        async with session.get(
            f"{base_url}/history/{prompt_id}", allow_redirects=False
        ) as response:
            history = await read_object(response, "ComfyUI 查回图")
        if prompt_id in history:
            break
        await asyncio.sleep(0.75)
    record = history[prompt_id]
    if not isinstance(record, dict):
        raise ValueError("ComfyUI 返回的任务记录无效")
    status = record.get("status")
    if (
        not isinstance(status, dict)
        or status.get("completed") is not True
        or status.get("status_str") != "success"
    ):
        raise ValueError("ComfyUI 工作流没有成功，请检查工作流和模型是否安装")
    outputs = record.get("outputs")
    output = outputs.get(output_id) if isinstance(outputs, dict) else None
    images = output.get("images") if isinstance(output, dict) else None
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError("ComfyUI 的 NAI Output 须恰好返回一张图")
    image = images[0]
    filename = image.get("filename")
    if (
        image.get("type") != "output"
        or image.get("subfolder") != ""
        or not isinstance(filename, str)
        or not re.fullmatch(re.escape(prefix) + r"_[0-9]+_\.png", filename)
    ):
        raise ValueError("ComfyUI 回图与本次任务不匹配")
    return filename


async def upscale(
    session, base_url: str, workflow: str, data: bytes, factor: int, *, width: int, height: int
) -> bytes:
    graph = validate_workflow(workflow)
    bindings = _bindings(graph)
    prefix = f"nai-upscale-{uuid4().hex}"
    uploaded = f"{prefix}.png"
    graph[bindings["NAI Input"]]["inputs"]["image"] = uploaded
    graph[bindings["NAI Scale"]]["inputs"].update(width=width * factor, height=height * factor)
    output_id = bindings["NAI Output"]
    graph[output_id]["inputs"]["filename_prefix"] = prefix
    await _upload(session, base_url, data, uploaded)
    prompt_id = await _run(session, base_url, graph)
    filename = await _wait(session, base_url, prompt_id, output_id, prefix)
    params = {"filename": filename, "subfolder": "", "type": "output"}
    async with session.get(f"{base_url}/view", params=params, allow_redirects=False) as response:
        return await read_image(response, "ComfyUI 下载回图")
