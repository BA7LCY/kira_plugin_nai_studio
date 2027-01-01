"""Validate editable runtime settings without changing Kira's configuration mechanism."""

import copy
import hashlib
import json
from pathlib import Path

from . import ai_upscale, providers, upload_transport
from .domain import MODELS, ImageRequest, bounded, dimensions, family
from .instructions import PLACEHOLDER


def schema():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "settings_schema.json").read_text(
            encoding="utf-8"
        )
    )


def with_defaults(config):
    result = copy.deepcopy(config)
    for section, definition in schema().items():
        values = result.setdefault(section, {})
        if isinstance(values, dict):
            for key, item in definition["fields"].items():
                values.setdefault(key, copy.deepcopy(item["default"]))
    return result


def revision(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def canonical(config):
    """复制并规范当前连接格式；校验失败保留原段，由保存入口报告。"""
    result = copy.deepcopy(config)
    section = result.get("connection") if isinstance(result, dict) else None
    if isinstance(section, dict):
        try:
            entries = providers.load_connections(section)
            section["connections"] = providers.dump_connections(entries)
            section["chain"] = providers.dump_chain(
                providers.load_chain(section, entries), entries
            )
        except ValueError:
            pass
    return result


def normalize(config):
    if not isinstance(config, dict):
        raise ValueError("配置需为对象")
    result = {}
    definitions = schema()
    for section, definition in definitions.items():
        if definition["type"] != "section":
            continue
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{definition['name']} 配置格式无效")
        result[section] = {}
        for key, item in definition["fields"].items():
            value = values.get(key, copy.deepcopy(item.get("default")))
            kind = item["type"]
            if kind == "switch" and type(value) is not bool:
                raise ValueError(f"{item['name']} 需为布尔值")
            if kind == "integer" and type(value) is not int:
                raise ValueError(f"{item['name']} 需为整数")
            if kind == "float":
                bounded(value, item["name"], -100000, 100000)
            if kind in {"float", "integer"} and "minimum" in item:
                bounded(
                    value,
                    item["name"],
                    item["minimum"],
                    item["maximum"],
                    integer=kind == "integer",
                )
            if kind in {"string", "sensitive", "textarea"} and (
                not isinstance(value, str) or len(value) > 16000
            ):
                raise ValueError(f"{item['name']} 需为字符串且不超过 16000 字符")
            if (kind in {"string", "textarea"} and value.count(PLACEHOLDER) > 1
                    and not (section == "upload" and key in {"auth_value", "headers", "params", "access_key", "secret_key"})):
                raise ValueError(
                    f"{item['name']} 里的 {PLACEHOLDER} 只能出现一次"
                )
            if kind == "list" and (
                not isinstance(value, list)
                or len(value) > 1000
                or any(not isinstance(entry, str) or len(entry) > 300 for entry in value)
            ):
                raise ValueError(f"{item['name']} 需为用户 ID 列表")
            if item.get("options") and value not in item["options"]:
                if section in MODELS and key in ("sampler", "noise_schedule"):
                    # 老配置里可能存着现在不支持的算法（ddim、native 等）：
                    # 回到默认值让插件照常启动，设置页会显示回落后的值。
                    # 留空不算老配置，仍按下面的「不能留空」报错，不悄悄改掉。
                    if not (isinstance(value, str) and not value.strip()):
                        value = copy.deepcopy(item["default"])
                else:
                    raise ValueError(f"{item['name']} 选项无效")
            result[section][key] = value
    for model in MODELS:
        data = result[model]
        for key in ("sampler", "noise_schedule"):
            if not data[key].strip():
                raise ValueError(f"{definitions[model]['fields'][key]['name']} 不能留空")
        if family(data["model"]) != model:
            raise ValueError("完整模型名与对应模型族不一致")
        width, height = dimensions(data["size"])
        ImageRequest(
            model=data["model"],
            prompt="validation",
            width=width,
            height=height,
            steps=data["steps"],
            scale=data["scale"],
            cfg_rescale=data["cfg_rescale"],
            sampler=data["sampler"],
            noise_schedule=data["noise_schedule"],
        )
    data = result["connection"]
    connections = providers.load_connections(data)
    order = providers.load_chain(data, connections)
    result["connection"]["connections"] = providers.dump_connections(connections)
    result["connection"]["chain"] = providers.dump_chain(order, connections)
    bounded(data["timeout"], "超时秒数", 1, 900, integer=True)
    bounded(data["breaker_threshold"], "熔断阈值", 1, 20, integer=True)
    bounded(data["breaker_cooldown"], "熔断冷却秒数", 0, 86400, integer=True)
    queue = result["queue"]
    for key, low, high in (
        ("workers", 1, 8),
        ("capacity", 1, 100),
        ("per_user", 1, 100),
        ("batch", 1, 8),
        ("cooldown", 0, 86400),
        ("max_images", 0, 100000),
        ("retention_days", 0, 36500),
    ):
        bounded(queue[key], key, low, high, integer=True)
    access = result["access"]
    # The result prompt is the only reply prompt; it carries the facts once.
    for key in ("result_prompt",):
        text = access.get(key)
        if not isinstance(text, str) or len(text) > 300:
            raise ValueError("提示词需为不超过 300 字符的文本")
    upload_transport.validate(result["upload"])
    ai_upscale.options(result["ai_upscale"])
    return result

