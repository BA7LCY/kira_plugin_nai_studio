"""工具描述与有界检索结构。"""

from dataclasses import dataclass
from functools import lru_cache

from .domain import (
    AUGMENT_ACTIONS,
    AUGMENT_BASE_ACTIONS,
    AUGMENT_EMOTIONS,
    AUGMENT_LOCAL_ACTION,
    CATEGORIES,
    MAX_CHARACTERS,
    MAX_DIRECTOR_REFERENCES,
    MAX_VIBE_REFERENCES,
    NOISE_SCHEDULES,
    SAMPLERS_BY_MODEL,
    UC_PRESETS,
    VIBE_INFO,
    VIBE_STRENGTH,
    bounded,
    family,
)
from .instructions import TOOL_DESCRIPTIONS, fragment_description, prompt_description
from .outpaint import DEFAULT_PERCENT as OUTPAINT_PERCENT
from .outpaint import DIRECTIONS as OUTPAINT_DIRECTIONS
from .tag_lookup import TAG_MAX_LENGTH, TAG_MODES


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    properties: dict
    required: tuple = ()


def tool_specs(
    *, enabled, allowlisted, batch, automatic, models,
    extra_effects=False, enhance=False, ai_upscale=False, tag_lookup=False,
    default_model="",
):
    model = {"type": "string", "enum": models}
    # 不填就按设置里的默认模型来；写明这一点，模型才不会自己挑一个更贵的型号。
    hint = (
        f"用户没有点名型号时不要自己挑，这一项留空，插件就用设置里的聊天默认模型"
        f"（现在是 {default_model}）。"
        if default_model
        else "用户没有点名型号时不要自己挑，这一项留空就用设置里的聊天默认模型。"
    )
    if "nai5m" in models:
        model["description"] = (
            "模型：nai4 是 NAI 4.5 完整版、nai4c 是精选版，nai5 是 NAI 5 完整版、"
            "nai5c 是精选版，nai5m 是 V5 Medium（启动器里叫 Turbo）的快速档："
            "固定 14 步、Euler Ancestral、Heavy 排除预设，负面词、细节生成方式和 "
            "CFG 修正不会发出去，出图更快、报价也按 14 步算。" + hint
        )
    else:
        model["description"] = hint
    text = {"type": "string"}
    character = {
        "type": "object",
        "properties": {
            "prompt": text,
            "position": {
                "type": "string",
                "description": "角色位置：这个人物放在画面的哪里，用 A1 到 E5 的格子"
                "（字母从左到右 A-E，数字从上到下 1-5），也可以说「左上」「中排中间」"
                "这类方位，或者说 1-9（按三列从上到下编号）；不填就自动摆位。"
                "NAI 4.5 按网格换算坐标，V5 也认这些坐标。",
            },
            "center": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "minimum": 0, "maximum": 1},
                    "y": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["x", "y"],
                "description": "V5 才认的自由站位：x 从左到右、y 从上到下，都是 0 到 1 的小数；"
                "填了 center 就别再填 position。",
            },
        },
        "required": ["prompt"],
    }
    reference = {
        "type": "object",
        "properties": {
            "image": {
                "type": "string",
                "description": "图库编号（nai- 开头），直接用图库里的图当这张参考；与 image_index 只填一种。",
            },
            "image_index": {
                "type": "integer", "minimum": 1, "maximum": 16,
                "description": "第几张附图，从 1 开始；与 image 只填一种。",
            },
            "description": text,
            "kind": {
                "type": "string",
                "enum": ["character", "style", "character&style", "costume"],
                "description": "参考图类型：character 角色、style 画风、character&style 角色加画风、costume 服装；不填按 description 原样。",
            },
            "prefer_same_outfit": {
                "type": "boolean",
                "description": "角色参考是否优先沿用原图同款服装；只有 V5 认这个开关，其它型号自动忽略。",
            },
            "strength": {"type": "number", "minimum": 0, "maximum": 5, "default": 0.6},
            "info": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "default": 1.0,
                "description": "参考信息量：0 到 1，默认 1；官方客户端固定用 1，个别中转只接受 1，没特别需要就别改。",
            },
            "fidelity": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "default": 1.0,
                "description": "保真度：1 尽量保留原图，0 更像重画；只有 V4.5 认这个数值，V5 会忽略。",
            },
        },
    }
    image = {
        "prompt": {"type": "string", "maxLength": 12000, "description": prompt_description(models)},
        "model": model,
        "count": {"type": "integer", "minimum": 1, "maximum": batch, "default": 1},
        "preset": text,
        "fragments": {
            "type": "array",
            "items": text,
            "maxItems": 16,
            "description": fragment_description(automatic),
        },
        "new_combination": {
            "type": "boolean", "default": False,
            "description": "默认false，相同输入沿用本轮已准备的片段；用户明确说换组合才填true，需已选顺序或随机片段。仅可true/false，例如new_combination=true；填错或只有固定/锁定片段拒绝。换组合仍会收费，同轮重复调用不再抽；顺序到下一组，随机可能碰巧相同。",
        },
        "characters": {
            "type": "array",
            "items": character,
            "maxItems": max(MAX_CHARACTERS[family(item)] for item in models),
            "description": (
                "多角色逐条描述，每项可以指定角色位置；不写位置时自动摆位。"
                "画两个及以上角色、或用户分别描述每个人时必须用它，别把几个人并成一句。"
                "画面描述里用 | 分隔是另一种写法，两种只用一种。"
            ),
        },
        "references": {
            "type": "array",
            "items": reference,
            "maxItems": MAX_DIRECTOR_REFERENCES,
            "description": (
                f"精确参考：最多 {MAX_DIRECTOR_REFERENCES} 张附图按 image_index 指定，"
                "按顺序与参考图对应；只有支持的模型能用，超出上限的部分丢弃。"
            ),
        },
        "vibe": {
            "type": "boolean",
            "description": "把附图当作风格参考（vibe）传过去，不复制它的构图；需要附图，多张时用 vibe_refs。",
        },
        "vibe_strength": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "default": VIBE_STRENGTH,
        },
        "vibe_info": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "default": VIBE_INFO,
        },
        "vibe_refs": {
            "anyOf": [
                {"type": "string", "enum": ["all"]},
                {
                    "type": "array",
                    "maxItems": MAX_VIBE_REFERENCES,
                    "items": {
                        "anyOf": [
                            {"type": "integer"},
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "image": {"type": "string"},
                                    "image_index": {"type": "integer", "minimum": 1, "maximum": 16},
                                    "strength": {"type": "number", "minimum": 0, "maximum": 1},
                                    "info": {"type": "number", "minimum": 0, "maximum": 1},
                                },
                                "additionalProperties": False,
                            },
                        ]
                    },
                },
            ],
            "description": (
                f"多张风格参考：填 all 用全部附图，或数组里逐项写附图序号、图库编号，"
                f"或 {{image_index, strength, info}} 对象单独调强度；最多 {MAX_VIBE_REFERENCES} 张。"
                "填了这个就不用再传 vibe=true。"
            ),
        },
        "recipe": {"type": "string", "description": "完整方案的编号或完整名称；只使用当前用户的方案，未填时保留原生成行为。"},
        "recipe_mode": {"type": "string", "enum": ["all", "prompts", "parameters", "custom"],
                        "description": "方案套用：all 全部、prompts 仅提示词、parameters 仅参数、custom 自选。"},
        "selected_fields": {"type": "array", "items": text, "maxItems": 40,
                            "description": "custom 时填写完整绘图字段名，例如 steps、seed、negative_prompt；图片编号单独填 inputs。"},
        "overrides": {"type": "object", "description": "明确修改的完整绘图字段，例如 {seed:0, negative_prompt:\"\"}；0、false 和空字符串同样优先，不填身份或接口字段。"},
        "inputs": {"type": "object", "properties": {"image": text, "vibe": text,
                   "director": {"type": "array", "items": text,
                                "maxItems": MAX_DIRECTOR_REFERENCES}},
                   "description": "明确图片用途，只填已保存素材ID；三种用法仅选一种。"
                                  "director 按人物参数顺序填人物素材ID，条数要与 request.director 相同。"
                                  "空对象明确清空方案图片输入。"},
        "apply_inputs": {"type": "boolean", "description": "是否套用方案图片；all 默认套用，其余默认不套用，明确 inputs 优先。"},
        "asset": {"type": "string", "description": "已保存素材的编号或完整名称；只使用当前用户的素材。"},
        "asset_mode": {"type": "string", "enum": ["image", "vibe", "director"],
                       "description": "素材用法：image 底图、vibe 风格、director 人物；不填沿用素材用法，改图默认底图。"},
        "inherit": {
            "type": "boolean",
            "description": "从附图自带的生成信息里继承种子、步数、尺寸等；只填补没有指定的字段。",
        },
        "preview": {
            "type": "boolean",
            "description": "只返回最终请求的预览，不提交、不扣费。",
        },
        "size": {
            "type": "string",
            "description": "图片尺寸，写成 832x1216 这样；不填就用设置里的默认尺寸。",
        },
        "steps": {
            "type": "integer",
            "minimum": 1,
            "maximum": 28,
            "description": "生成步数，1–28；不填就用设置里的默认步数。用户要最精细时给 28，普通 23，想快一点给 12。",
        },
        "scale": {
            "type": "number",
            "minimum": 1,
            "maximum": 20,
            "description": "提示词影响强度，范围 1–20，常用 4–7；不填就用设置里的默认值。",
        },
        "strength": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "图生图强度，范围 0–1；没有底图时不要填写。",
        },
        "noise": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "图生图噪声，范围 0–1；没有底图时不要填写。",
        },
        "sampler": {
            "type": "string",
            "enum": list(dict.fromkeys(SAMPLERS_BY_MODEL["nai4"] + SAMPLERS_BY_MODEL["nai5"])),
            "description": (
                "本次用的生成算法；不填沿用设置。NAI 4.5 六种都能用，"
                "NAI 5 没有 k_dpmpp_sde，也没有 DDIM。"
            ),
        },
        "noise_schedule": {
            "type": "string",
            "enum": list(NOISE_SCHEDULES),
            "description": "本次用的细节生成方式；不填沿用设置。NAI 4.5 与 5 都不支持 native。",
        },
        "cfg_rescale": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "本次用的强度修正，0–1，越大越压掉过曝；不填沿用设置。",
        },
        "uc_preset": {
            "type": "string",
            "enum": list(UC_PRESETS),
            "description": "本次用的排除内容预设；不填沿用设置。",
        },
        "variety_plus": {
            "type": "boolean",
            "description": "本次是否加变化（Variety+）；不填沿用设置，只有 NAI 4.5 真正发送。",
        },
        "image_index": {
            "type": "integer",
            "minimum": 1,
            "maximum": 16,
            "description": "第几张附图，从 1 开始；与 image（图库编号）只填一种。",
        },
        "image": {
            "type": "string",
            "description": "图库编号（nai- 开头），用图库里的图当底图；webchat 里没有附图时靠它选图。与 image_index 只填一种。",
        },
        "previous": {
            "type": "boolean",
            "default": False,
            "description": "用本会话上一张原图当底图；只有用户明确说「用上一张」才填 true，和素材、图库编号、附图序号、精确参考只选一种。",
        },
        "characters_from": {
            "type": "string",
            "description": "图库编号（nai- 开头），从这张图自带的生成信息里读出角色资料当参考；读不到会直说，不会假装读出参数。与 characters 可配合。",
        },
        "characters_mode": {
            "type": "string",
            "enum": ["append", "replace"],
            "default": "append",
            "description": "角色资料用法：append 追加到现有角色后面（默认），replace 覆盖掉现有角色；必须同时填 characters_from。",
        },
        "recall": {
            "type": "boolean",
            "default": False,
            "description": "按这个会话在这个模型上上次记下的参数来画（步数、CFG、重缩放、采样器、噪声调度、变化加强）；没记过会用设置默认值。",
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "maximum": 4294967295,
            "description": "固定随机种子；普通生成不填或0表示随机，完整方案不填沿用其策略，明确0仍表示随机。要复现某张图时填写那张图的种子。",
        },
        "quality": {
            "type": "string",
            "description": "画质档：none 不加质量词、standard 标准、light 节约（只有 V5 有这一档）；"
            "也可以直接写自定义质量词，例如 masterpiece, best quality。不填就沿用预设自己的画质设置。",
        },
        "raw": {
            "type": "boolean",
            "description": "是否使用原始模式；只有用户明确要求时填 true。",
        },
    }
    if enhance:
        image["enhance"] = {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "default": 0,
            "description": "增强放大档位：0 关（默认），1-5 档越大越清晰；会把底图放大约 2 倍重绘并加防糊词，"
            "V5 选第 5 档且底图不太大时由服务端放大。要花 Anlas，不在免费额度里。",
        }
    definitions = [
        (
            "nai_presets",
            {
                "model": model,
                "query": {"type": "string", "maxLength": 120},
                "offset": {"type": "integer", "minimum": 0, "maximum": 20000},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            (),
        ),
        (
            "nai_fragments",
            {
                "model": model,
                "category": {"type": "string", "enum": list(CATEGORIES)},
                "query": {"type": "string", "maxLength": 120},
                "offset": {"type": "integer", "minimum": 0, "maximum": 1600},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            (),
        ),
        ("nai_select", {"model": model, "preset": text}, ("model", "preset")),
        (
            "nai_find",
            {
                "query": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "留空列最近成图；按内容找时填英文画面词或画风名，多个词用逗号分开；"
                    "中文提问请换成英文 tag 再传，比如「白裙子少女」写成 white dress, girl。",
                },
                "kind": {
                    "type": "string",
                    "enum": list(CATEGORIES),
                    "description": "按用过的分类预设筛：角色、衣服、场景、动作、道具。不填查全部。",
                },
                "days_ago": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 3650,
                    "description": "几天前：今天 0、昨天 1、前天 2；用户说「昨天那张」就填 1，不要自己算日期。",
                },
                "date": {
                    "type": "string",
                    "description": "具体某天，写成 2026-11-05；用户说得出日期时才填。",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
            },
            (),
        ),
        ("nai_tasks", {}, ()),
        (
            "nai_cancel",
            {
                "task_id": text,
                "index": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "任务列表里的第几条，从 1 开始；用户说「取消第二个」时用它。",
                },
                "all": {
                    "type": "boolean",
                    "default": False,
                    "description": "仅用户明确要求取消全部当前活动任务时为 true；默认 false，不能猜目标。",
                },
            },
            (),
        ),
        (
            "nai_retrieve",
            {
                "task_id": text,
                "image": {
                    "type": "string",
                    "description": "nai_find 给的编号（nai- 开头），用来取回指定的那一张。",
                },
                "index": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "最近一次 nai_find 结果里的第几张，从 1 开始。",
                },
            },
            (),
        ),
        (
            "nai_resend",
            {
                "index": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 16,
                    "description": "最近一次提交里的第几张，从 1 开始；不填按第 1 张。",
                },
                "task_index": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "任务列表里的第几次，从 1 开始；用户说「重发上次那张」时填 2，"
                    "「重发倒数第三张」时按列表顺序数。不填用最近一次提交。",
                },
                "query": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "按内容找旧图重发，写法和 nai_find 的 query 相同，取最像的一张。",
                },
                "image": {
                    "type": "string",
                    "description": "nai_find 给的编号（nai- 开头），有多个候选时用它指定。",
                },
            },
            (),
        ),
        (
            "nai_inspect",
            {
                "fields": {
                    "type": "array", "minItems": 1, "maxItems": 11,
                    "items": {"type": "string", "enum": ["prompt", "negative", "seed", "steps", "width",
                              "height", "model", "sampler", "noise_schedule", "scale", "smea"]},
                    "description": "仅返回指定的原图字段；不填返回完整信息，缺失不猜。",
                },
                "image_index": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 16,
                    "description": "附图或引用图的序号，从 1 开始；不填用最新一张，不要追问用户。",
                }
            },
            (),
        ),
        ("nai_assets", {
            "asset_action": {"type": "string", "enum": ["list", "save", "get", "update", "delete"], "default": "list"},
            "asset": image["asset"], "asset_mode": image["asset_mode"],
            "name": {"type": "string", "maxLength": 120},
            "description": {"type": "string", "maxLength": 4000},
            "tags": {"type": "array", "items": {"type": "string", "maxLength": 40}, "maxItems": 32},
            "favorite": {"type": "boolean"},
            "revision": {"type": "integer", "minimum": 0,
                         "description": "修改或删除时填查询结果的版本；不填写不能覆盖。新建为 0。"},
            "image": {"type": "string", "description": "从图库保存时填 nai_find 返回的 nai- 编号；不填则取附图。"},
            "image_index": {"type": "integer", "minimum": 1, "maximum": 16},
            "query": {"type": "string", "maxLength": 200},
            "offset": {"type": "integer", "minimum": 0, "maximum": 200000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        }, ()),
        ("nai_recipes", {
            "recipe_action": {"type": "string", "enum": ["list", "save", "get", "update", "delete", "apply", "apply_image"]},
            "asset": image["asset"], "image_index": {"type": "integer", "minimum": 1, "maximum": 16},
            "recipe": image["recipe"], "recipe_mode": image["recipe_mode"],
            "selected_fields": image["selected_fields"], "overrides": image["overrides"],
            "inputs": image["inputs"], "apply_inputs": image["apply_inputs"],
            "request": {"type": "object", "description": "保存时的完整绘图参数；不填用当前用户上次实际生成参数，不猜缺失图片。"
                                                          "director 每项只写 description、strength、info、kind、prefer_same_outfit、fidelity "
                                                          "六个键的对象，不放图片编号；图片要先用 nai_assets 存成人物素材"
                                                          "（asset_mode=director），再把素材ID按顺序填 inputs.director。"},
            "base": {"type": "object", "description": "套用时的当前草稿完整参数，不填写则用当前设置。"},
            "image": {"type": "string", "description": "保存图库生成参数时填 nai_find 返回的 nai- 编号。"},
            "name": {"type": "string", "maxLength": 120},
            "description": {"type": "string", "maxLength": 4000},
            "favorite": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string", "maxLength": 40}, "maxItems": 32},
            "revision": {"type": "integer", "minimum": 0, "description": "修改/删除必须填查询得到的版本；新建为0。"},
            "seed_policy": {"type": "string", "enum": ["random", "fixed"], "description": "默认random每次随机；fixed必须有已知非零种子。"},
            "query": {"type": "string", "maxLength": 200},
            "offset": {"type": "integer", "minimum": 0, "maximum": 200000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        }, ()),
        (
            "nai_status",
            {
                "probe": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "查接口余额和延迟：默认关，只报队列和上次参数；"
                        "用户问还剩多少张、哪家接口快时填 true，会联网等几秒。"
                    ),
                }
            },
            (),
        ),
    ]
    if enabled:
        definitions.extend(
            [
                ("nai_generate", image, ()),
                ("nai_edit", image, ()),
                ("nai_reroll", {
                    "image": {"type": "string", "description": "指定历史图时填 nai_find 返回的 nai- 编号；与recipe只填一种。"},
                    "recipe": image["recipe"],
                    "count": {"type": "integer", "minimum": 1, "maximum": min(batch, 8),
                              "description": "明确重画张数，默认1；超过当前批量上限拒绝，不自动少画。"},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295,
                             "description": "默认0只换随机种子；非零时逐张递增，不改变来源最终提示词。"},
                }, ()),
                (
                    "nai_upscale",
                    {
                        "index": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 16,
                            "description": "最近一次提交里的第几张，从 1 开始；不填按第 1 张。",
                        },
                        "image": {
                            "type": "string",
                            "maxLength": 80,
                            "description": "图库编号（nai- 开头）或 find 结果里的短号；填了就放大这张，index 不再生效。",
                        },
                        "local": {
                            "type": "boolean",
                            "default": False,
                            "description": "默认 false 走官方放大接口，会按放大计费；接口不可用或用户明确要在这台机器上放大时填 true，只做 2 倍或 4 倍整数放大，不联网也不花 Anlas。",
                        },
                        "factor": {
                            "type": "integer",
                            "enum": [2, 4],
                            "default": 2,
                            "description": "本机放大的倍数，只在 local=true 时生效，默认 2；结果任一边不能超过 4096 像素。",
                        },
                    },
                    (),
                ),
                (
                    "nai_inpaint",
                    {
                        "prompt": {
                            "type": "string",
                            "maxLength": 4000,
                            "description": "圈里要改成的画面，写清替换后的内容；只描述圈内，不要重写整张图。",
                        },
                        "image_index": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 16,
                            "description": "带标记那张图的序号，从 1 开始；不填时两张图按「先原图、后标记图」的顺序认，单张就用那一张。与 image 只填一种。",
                        },
                        "image": {
                            "type": "string",
                            "description": "原图的图库编号 nai- 开头；和 marked 标记图或 mask 蒙版素材二选一配合使用。webchat 用编号代替附图。",
                        },
                        "marked": {
                            "type": "string",
                            "description": "画了标记那张的图库编号 nai- 开头；只填它时按单图形状找圈。",
                        },
                        "mask": {
                            "type": "string",
                            "maxLength": 80,
                            "description": "画布保存的黑白 PNG 图片素材编号（不是图库编号）；必须配 image 原图，尺寸要一致。与 marked、task、附图序号只选一种；不会再次外扩蒙版。",
                        },
                        "task": {
                            "type": "string",
                            "description": "上一次局部重画的任务号（nai- 开头）：接着用那次的原图和蒙版改同一块地方，不用再发图；与附图、图库编号只选一种。",
                        },
                        "size": {
                            "type": "string",
                            "description": "固定请求尺寸，写成 832x1216 这样；只在 focus=false 时能填，"
                            "和聚焦重绘不能同时用。",
                        },
                        "focus": {
                            "type": "boolean",
                            "default": True,
                            "description": "聚焦重绘：默认 true，只把圈周围的一块放大重画再贴回整图，"
                            "小图更清楚；用户要按固定尺寸整图重画时填 false，并给 size。",
                        },
                        "model": model,
                        "seed": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 4294967295,
                        },
                        "strength": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "改动幅度，常用 0.4–0.9；不填用 1（官方默认）。",
                        },
                    },
                    ("prompt",),
                ),
                (
                    "nai_outpaint",
                    {
                        "image": {
                            "type": "string",
                            "description": "要扩的那张图的图库编号 nai- 开头；和 index 只填一种，填了就不用附图。",
                        },
                        "index": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 16,
                            "description": "最近一次提交里的第几张，从 1 开始；不填按第 1 张。与 image 只填一种。",
                        },
                        "direction": {
                            "type": "string",
                            "enum": list(OUTPAINT_DIRECTIONS),
                            "default": "all",
                            "description": "往哪边扩：all 四周、left 左、right 右、up 上、down 下，默认 all。",
                        },
                        "percent": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": OUTPAINT_PERCENT,
                            "description": "扩展区占对应边长的百分比，默认 25，可填 1-100；画布超过 3 百万像素时会自动调小。",
                        },
                        "prompt": {
                            "type": "string",
                            "maxLength": 4000,
                            "description": "扩出来的部分画什么，最多 4000 字；不填沿用原图提示词。原图本身不会被重画。",
                        },
                        "model": model,
                        "steps": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 28,
                            "description": "不填沿用当前模型设置里的步数。",
                        },
                        "seed": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 4294967295,
                        },
                    },
                    (),
                ),
                (
                    "nai_augment",
                    {
                        "effect": {
                            "type": "string",
                            "enum": (
                                list(AUGMENT_ACTIONS) + [AUGMENT_LOCAL_ACTION]
                                if extra_effects
                                else list(AUGMENT_BASE_ACTIONS)
                            ),
                            "description": (
                                "要做哪一项：emotion 改表情、colorize 上色、bg-removal 去背景（固定回抠图、背景、合成三张）；"
                                "lineart 线稿化、sketch 草图、declutter 清理杂物；"
                                "pixel-snap 像素对齐，只在本地算，不花 Anlas，只适合像素画。"
                                if extra_effects
                                else "要做哪一项：emotion 改表情、colorize 上色、bg-removal 去背景（固定回抠图、背景、合成三张）。"
                            )
                            + "做完会报这次大概花多少 Anlas，去背景三张一起算。",
                        },
                        "image": {
                            "type": "string",
                            "description": "要处理那张图的图库编号 nai- 开头；和 index 只填一种，填了就不用附图。",
                        },
                        "index": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 16,
                            "description": "最近一次提交里的第几张，从 1 开始；不填按第 1 张。与 image 只填一种。",
                        },
                        "mood": {
                            "type": "string",
                            "enum": list(AUGMENT_EMOTIONS),
                            "description": "effect 是 emotion 时必填：只能从这 24 个英文词里挑一个。",
                        },
                        "prompt": {
                            "type": "string",
                            "maxLength": 4000,
                            "description": (
                                "emotion 的附加描述，可留空；colorize 写要上的颜色，比如 red hair, blue eyes；"
                                "其它工具都不用。"
                                if extra_effects
                                else "emotion 的附加描述，可留空；colorize 写要上的颜色，比如 red hair, blue eyes；bg-removal 不用。"
                            ),
                        },
                        "defry": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 5,
                            "default": 0,
                            "description": "改图时的降噪强度 0–5，默认 0；越大越干净，只对 emotion 和 colorize 有用。",
                        },
                    },
                    ("effect",),
                ),
            ]
        )
        if allowlisted:
            definitions.append(
                ("nai_sample", {"model": model, "preset": text}, ("model", "preset"))
            )
    if enabled and ai_upscale:
        definitions.append(("nai_ai_upscale", {
            "image": {"type": "string", "maxLength": 80, "description": "当前消息明确写出的 nai- 图库编号；与 image_index 只选一种。"},
            "image_index": {"type": "integer", "minimum": 1, "maximum": 16, "description": "当前附图序号；多图时明确选择一张。"},
            "factor": {"type": "integer", "enum": [2, 4], "default": 2, "description": "AI 超分倍数，只能 2 或 4。"},
        }, ()))
    if enabled and tag_lookup:
        definitions.append(("nai_tags", {
            "tag": {"type": "string", "minLength": 1, "maxLength": TAG_MAX_LENGTH,
                    "description": "单个英文标签或词根，多词用下划线，如 orange_cat；不发整句。"},
            "match": {"type": "string", "enum": list(TAG_MODES), "default": "exact",
                      "description": "exact 核对原词；fuzzy 找不到原词时找近似拼写。"},
        }, ("tag",)))
    return [
        ToolSpec(name, TOOL_DESCRIPTIONS[name], properties, required)
        for name, properties, required in definitions
    ]


@lru_cache(maxsize=16)
def tool_templates(
    *, enabled, allowlisted, batch, automatic, models, extra_effects, enhance, ai_upscale, tag_lookup=False,
    default_model="",
):
    """按能力复用内部定义；不缓存调用上下文，公开 schema 总会重新投影。"""
    return tuple(tool_specs(
        enabled=enabled, allowlisted=allowlisted, batch=batch, automatic=automatic,
        models=list(models), extra_effects=extra_effects, enhance=enhance, ai_upscale=ai_upscale,
        tag_lookup=tag_lookup, default_model=default_model,
    ))


def merged_spec(specs):
    """所有操作合成一个工具，按动作选择对应字段。"""
    properties = {
        "action": {
            "type": "string",
            "enum": [spec.name.removeprefix("nai_") for spec in specs],
            "description": "要执行的操作；先选动作再填对应参数。",
        }
    }
    for spec in specs:
        for key, value in spec.properties.items():
            properties.setdefault(key, value)
    description = TOOL_DESCRIPTIONS["nai"]
    if "ai_upscale" in properties["action"]["enum"]:
        description += " AI 超分用 action=ai_upscale。" + TOOL_DESCRIPTIONS["nai_ai_upscale"]
        properties["factor"] = {
            **properties["factor"],
            "description": "ai_upscale 或普通 upscale 的 local=true 时用，2 或 4，默认 2。",
        }
    return ToolSpec("nai", description, properties, ("action",))


def preset_page(document, model, *, query="", offset=0, limit=20):
    model = family(model)
    if not isinstance(query, str) or len(query) > 120:
        raise ValueError("搜索词需为不超过 120 字符的文字")
    offset = int(bounded(offset, "起始位置", 0, 20000, integer=True))
    limit = int(bounded(limit, "每页数量", 1, 20, integer=True))
    needle = query.strip().casefold()
    matches = [
        item
        for item in document.get("presets", [])
        if (item["model"] == model or item.get("shared"))
        and not item.get("default_only")
        and (
            not needle
            or any(
                needle in str(item.get(field, "")).casefold()
                for field in ("id", "name", "description", "artist_prompt")
            )
        )
    ]
    items = [
        {
            "id": item["id"],
            "name": item["name"],
            "model": item["model"],
            "shared": bool(item.get("shared")),
            "description": str(item.get("description", ""))[:250],
            "artist_prompt_preview": str(item.get("artist_prompt", ""))[:300],
            "prompt_truncated": len(str(item.get("artist_prompt", ""))) > 300,
        }
        for item in matches[offset : offset + limit]
    ]
    return {
        "model": model,
        "query": query,
        "total": len(matches),
        "offset": offset,
        "has_more": offset + len(items) < len(matches),
        "items": items,
    }


def fragment_page(document, model, *, category=None, query="", offset=0, limit=12):
    model = family(model)
    if category is not None and category not in CATEGORIES:
        raise ValueError("分类编号无效")
    if not isinstance(query, str) or len(query) > 120:
        raise ValueError("搜索词需为不超过 120 字符的文字")
    offset = int(bounded(offset, "起始位置", 0, 1600, integer=True))
    limit = int(bounded(limit, "每页数量", 1, 20, integer=True))
    needle = query.strip().casefold()
    matches = [
        item
        for item in document.get("fragments", [])
        if (item["model"] == model or item.get("shared"))
        and (category is None or item["category"] == category)
        and (
            not needle
            or any(
                needle in str(item.get(field, "")).casefold()
                for field in ("id", "name", "description", "prompt")
            )
        )
    ]
    items = [
        {
            "id": item["id"],
            "name": item["name"],
            "model": item["model"],
            "shared": bool(item.get("shared")),
            "category": item["category"],
            "description": item.get("description", "")[:250],
            "prompt_preview": item["prompt"][:600],
            "prompt_truncated": len(item["prompt"]) > 600,
        }
        for item in matches[offset : offset + limit]
    ]
    return {
        "model": model,
        "query": query,
        "total": len(matches),
        "offset": offset,
        "has_more": offset + len(items) < len(matches),
        "items": items,
    }
