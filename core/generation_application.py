"""纯生成组装；外部图片、实际归属和入队由调用层提供。"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace

from .domain import (
    MODELS,
    ImageRequest,
    Preset,
    anlas_cost,
    deduplicate_negative,
    dimensions,
    extract_resolution,
    family,
    join_prompts,
    model_id,
    supports,
)

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass(frozen=True, slots=True)
class ComposedGeneration:
    request: ImageRequest
    artist_prefix: str
    style: str
    negative_source: str
    size_in_text: bool


class GenerationApplication:
    """独立组装每图实际参数，不读取配置、随机源或聊天框架。"""

    def compose(self, *, requested: str, model: str, settings: Mapping, subject: str,
                fragment_prompt: str = "", selected: Preset | None = None, inline_style: str = "",
                role_prompts: tuple[str, ...] = (), centers: tuple = (), size=None, steps=None,
                scale=None, seed: int = 0, strength: float = 0.6, noise: float = 0.1,
                fit_size: Callable[[int, int], tuple[int, int]] | None = None) -> ComposedGeneration:
        if not isinstance(settings, Mapping) or model not in MODELS:
            raise ValueError("生成配置或模型族无效")
        if selected is not None and not isinstance(selected, Preset):
            raise ValueError("画风预设无效")
        style = (selected.artist_prompt
                 if selected is not None and (not selected.default_only or selected.append_quality) else "")
        artist_prefix = style
        style = join_prompts(style, inline_style)
        text = join_prompts(fragment_prompt, subject, style)
        if role_prompts:
            if "|" in subject:
                raise ValueError("角色用 characters 时，画面描述里不要再写 | 分隔")
            text = " | ".join([text, *role_prompts])
        negative = settings.get("negative_prompt", "")
        negative_source = f"{model} 设置"
        if selected is not None and selected.negative_prompt is not None:
            negative, negative_source = selected.negative_prompt, f"预设 {selected.id}"
        negative = deduplicate_negative(negative, text)
        asked = text
        text, width, height = extract_resolution(text, settings.get("size", "832x1216"))
        size_in_text = text != asked
        if size:
            width, height = dimensions(size)
        if fit_size is not None:
            width, height = fit_size(width, height)
        # 族名使用该族设置；明确别名或完整模型名不被配置中的默认模型覆盖。
        wire_model = (settings.get("model", MODELS[model]) if requested == model
                      else model_id(requested))
        if family(wire_model) == "nai4" and HAN.search(text + "\n" + negative):
            raise ValueError("提示词里还有中文，NAI 4.5 只收英文 tags：先翻成英文再提交，这次没有发请求，也没有扣费")
        request = ImageRequest(
            model=wire_model, prompt=text, negative_prompt=negative,
            uc_preset=settings.get("uc_preset", "none"), width=width, height=height,
            steps=steps if steps is not None else settings.get("steps", 23 if model == "nai4" else 28),
            scale=scale if scale is not None else settings.get("scale", 5),
            sampler=settings.get("sampler", "k_euler_ancestral"),
            noise_schedule=settings.get("noise_schedule", "karras"),
            cfg_rescale=settings.get("cfg_rescale", 0), seed=seed,
            smea=bool(settings.get("smea", False)), smea_dyn=bool(settings.get("smea_dyn", False)),
            variety_plus=bool(settings.get("variety_plus", False)),
            quality="standard" if selected is not None and selected.append_quality else "none",
            negative_from_preset=selected is not None and selected.negative_prompt is not None,
            character_centers=centers, strength=strength, noise=noise,
        )
        if family(request.model) != model:
            raise ValueError("配置中的模型与模型族不一致")
        return ComposedGeneration(request, artist_prefix, style, negative_source, size_in_text)

    def jobs(self, request: ImageRequest, count: int, *, owner: str, sid: str, batch: str,
             target: Mapping, source: str, prefix: str = "", raw: bool = False,
             preview: str = "", vibe="", director=(), preset: str = "", fragments=(),
             source_recipe=None, source_roll=None, request_series=None, fragment_records=None, source_images=None) -> list[dict]:
        if not isinstance(request, ImageRequest) or type(count) is not int or not 1 <= count <= 8:
            raise ValueError("生成请求或张数无效")
        if request_series is not None and (
            not isinstance(request_series, tuple) or len(request_series) != count
            or any(not isinstance(item, ImageRequest) for item in request_series)
        ):
            raise ValueError("逐图生成请求与张数不一致")
        if fragment_records is not None and (not isinstance(fragment_records, tuple) or len(fragment_records) != count):
            raise ValueError("逐图片段记录与张数不一致")
        if isinstance(vibe, str):
            vibe_ids = [vibe] if vibe else []
        elif isinstance(vibe, (list, tuple)) and all(
            isinstance(item, str) and item for item in vibe
        ):
            vibe_ids = list(vibe)
        else:
            raise ValueError("风格参考图片编号无效")
        # 精准模式和蒙版重绘均不发送 Vibe，报价与实际请求保持一致。
        vibe_count = 0 if request.director else request.vibe_count()
        if vibe_count and len(vibe_ids) != vibe_count:
            raise ValueError("风格参考图片数量与请求不一致")
        result = []
        for index in range(count):
            base = request if request_series is None else request_series[index]
            actual = replace(base, seed=(base.seed + index) % 4294967296) if base.seed else base
            job = {
                "owner": owner, "sid": sid, "batch": batch, "count": count, "request": asdict(actual),
                "source": source, "artist": prefix, "preset": preset,
                "fragments": [dict(item) for item in fragments], "raw": raw, "preview": preview,
                "vibe": vibe_ids, "director": list(director), "target": copy.deepcopy(target),
                "anlas": anlas_cost(actual.model, actual.width, actual.height, actual.steps,
                                    actual.smea, actual.smea_dyn, director=len(actual.director),
                                    vibes=vibe_count,
                                    encodings=(vibe_count if supports(actual.model, "vibe_encoding") else 0)),
            }
            if source_images is not None:
                job["source_images"] = json.loads(json.dumps(source_images))
            if source_recipe is not None:
                job["source_recipe"] = json.loads(json.dumps(source_recipe))
            if source_roll is not None:
                job["source_roll"] = json.loads(json.dumps(source_roll))
            if fragment_records is not None:
                job["fragment_expansion"] = copy.deepcopy(fragment_records[index])
            result.append(job)
        return result
