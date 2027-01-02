<div align="center">

# NAI Studio

用自然语言生成和修改 NovelAI 图片，在网页管理预设、素材和画廊。

[![version](https://img.shields.io/badge/version-1.1.0-4e9a06)](https://github.com/BA7LCY/kira_plugin_nai_studio/releases)
[![Kira](https://img.shields.io/badge/Kira-%E2%89%A53.0.2-3d7fbf)](https://github.com/BA7LCY/kira_plugin_nai_studio)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-GPL--3.0-9aa0a6)](https://github.com/BA7LCY/kira_plugin_nai_studio/blob/main/LICENSE)

[快速开始](#快速开始) · [聊天示例](#聊天示例) · [网页工具](#网页工具) · [自动上传](#自动上传与聊天投递) · [配置](#配置) · [常见问题](#常见问题) · [更新日志](https://github.com/BA7LCY/kira_plugin_nai_studio/blob/main/CHANGELOG.md) · [预设分享](https://github.com/BA7LCY/prompt-library)

</div>

> [!WARNING]
> **本插件的所有文件内容，全部由 AI 编写完成**，作者几乎没有为该插件编写任何一行代码，仅进行了一拍脑袋的架构设计，修改部分文字描述和负责本 WARNING。作者不是专业开发者，本插件含人量不足 1%

> [!WARNING]
> **本插件一拍脑袋生成的内容很多，有问题多多谅解**

> [!WARNING]
> 本插件和文档由 AI 生成，内容仅供参考，请仔细甄别。

## 快速开始

需要 [KiraAI](https://github.com/xxynet/KiraAI) 3.0.2 或以上、Python 3.10 或以上，以及 NovelAI 官方或兼容服务的密钥。

1. 从 [Releases](https://github.com/BA7LCY/kira_plugin_nai_studio/releases) 下载安装包，在 KiraAI「插件」页上传并启用。手动安装请解压到 `data/plugins/kira_plugin_nai_studio/`，然后重载 KiraAI。
2. 打开 **NAI Studio → 设置 → 图片接口**，新增连接。官方 NovelAI 只需填写密钥；第三方接口请按服务商说明填写以 `/v1`、`/native` 或 `/ai` 结尾的完整地址和密钥。点击这条连接的「保存」。
3. 在聊天里发送「用 NAI 画一只坐在窗台上的橘猫」。只想检查参数时，改说「用 NAI 预览一只橘猫的绘图参数，只预览，不出图」。

支持 NAI 4.5、NAI 5 及其精选版和 V5 Medium。聊天中的 `nai4` 指 4.5，`nai5` 指 5；不指定型号时使用「聊天默认模型」。

## 聊天示例

**生成新图时，请在本条消息点名 NAI 或 NovelAI，或直接回复本插件已发出的图片。** 单独附图、提供图库编号或之前提过 NAI 都不算点名。只查参数、找图、重发和预览不需要点名。

| 想做什么 | 可以这样说 |
| --- | --- |
| 批量生成 | 用 nai4 画两张雨后的街道 |
| 改图 | 附图后说「用 NAI 把背景换成夜景」 |
| 参考画风 | 用 NAI 参考这张的氛围画一片森林 |
| 局部重画或扩图 | 用 NAI 把圈内换成花，或把画面向左扩展 |
| 重画 | 回复插件发出的图片：「保留构图，再画两张」 |
| 提取参数 | 附图后说「这张图用了什么提示词和种子？」 |
| 找图或重发 | 找一下昨天画的白裙子；把第二张再发一次 |
| 复用方案 | 把上次的参数保存为方案「森林」；用 NAI 按方案「森林」画两张 |

接单后可以继续聊天。**重画会重新生成，可能收费；重发只取已有图片。** 普通生成默认最多 4 张，可调至 8 张。指定来源重画超出上限会拒绝提交。

## 网页工具

- **概览和任务**：查看接口状态、排队进度和失败原因。发送未确认时先检查聊天和画廊，避免重复生成或扣费。
- **预设和素材**：管理画风、角色和场景片段，保存参考图与完整方案。片段可固定、顺序、随机或锁定；素材按账号隔离。
- **画廊**：查看参数、复制种子、收藏或导出原图，选 2–4 张可并排比较。点「画蒙版」标出要改的区域，白色修改、黑色保留。保存只创建蒙版素材，把准备好的请求发到聊天才会重画。
- **创作备份**：v2 备份可包含整个图库原图、预设、当前管理账号的素材和方案。请妥善保管，不要公开分享。导入只追加图库，不覆盖旧图；中断后先核对已导入内容。待处理的大文件任务可从「传输」继续。

<details>
<summary>进阶：角色站位、标签查询和子代理</summary>

- 多个角色用 `|` 分隔，也可用 `characters` 分别指定位置（`A1`–`E5` 或 `1`–`9`）。不指定则自动摆位。
- 说「用 NAI 查标签 orange_cat」可通过 [Danbooru 官方接口](https://danbooru.donmai.us/wiki_pages/help:api) 核对英文标签。只发送候选词，可在「聊天与权限」关闭。
- 子代理选择工具 `nai`，仅支持从原聊天继承工具的可信首轮委托，按原用户权限执行并返回原聊天。

</details>

<details>
<summary>可选：配置 AI 超分</summary>

在「设置 → 图像设置 → AI 超分」启用，附图说「用 NAI 把这张图 AI 超分 2 倍」。每次一张，支持 2 倍或 4 倍。插件不安装模型。

- **ComfyUI**：填服务器可访问的地址。内置模板需在 `models/upscale_models` 放置 `realesrganX4plusAnime_v1.pt`。自定义工作流请导出 API 格式 JSON，把唯一的 `LoadImage`、`ImageScale`、`SaveImage` 节点分别命名为 `NAI Input`、`NAI Scale`、`NAI Output`。
- **通用 HTTP**：POST 表单发送 `image`（去除元数据的 PNG）和 `scale`（2 或 4），服务须直接返回对应倍数的 PNG、JPEG 或 WebP。可自行封装 [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)。
- **本机脚本**：在 KiraAI 运行环境用 `NAI_STUDIO_UPSCALE_SCRIPTS` 登记可信脚本及解释器，重启后填写脚本绝对路径。脚本从 `NAI_INPUT` 读取图片，按 `NAI_SCALE` 放大，写入 `NAI_OUTPUT`。脚本以宿主权限运行，不能让普通用户修改。

外部超分服务会收到所选图片，可能记录或收费。超分部署配置不随创作备份迁移。

</details>

## 自动上传与聊天投递

「设置 → 自动上传与投递方式」默认关闭。开启后，新图会以原文件上传。支持自定义 HTTP（POST 表单、原始 POST/PUT）和 S3 兼容存储（含 R2）。HTTP 表单默认文件字段为 `file`，返回链接字段为 `data.url`；S3 需另填公开访问域名。

- **始终发送图片**：照常发图，后台上传，不另发链接。
- **始终发送链接**：上传成功后只发链接。失败不改发原图，也不重画。明确取回历史图时优先复用链接，未上传的原图可能首次上传。

> [!WARNING]
> 原图可能含生成参数，公开链接可以转发，删除本地图片不会删除远端副本。只使用可信服务和 HTTPS。上传凭据在设置中明文显示，请限制后台访问并在截图前遮挡。更换服务时请更换或清空旧凭据和额外参数。创作备份不含上传配置。

## 配置

在「设置」中调整聊天权限、模型参数和队列限制。多条图片连接按设置顺序尝试，代理留空表示直连。

<details>
<summary>展开全部设置项、默认值和范围</summary>

<!-- SETTINGS TABLE START -->

### 自动上传与投递方式

| 设置 | 填写说明 |
| --- | --- |
| 启用自动上传（`upload.enabled`） | 默认关闭，关闭后新任务恢复发图。开启会把新图原文件及内嵌参数交给外部服务，持有公开链接的人可查看。 |
| 上传接口（`upload.backend`） | 默认自定义 HTTP，也可选 S3 兼容存储。 |
| 聊天发送方式（`upload.delivery`） | 默认始终发送图片，不等待上传；仅链接模式上传失败不发原图。 |
| 上传地址（`upload.url`） | 填写完整 HTTPS 地址，原始文件可用 {filename} 代替文件名。请勿将凭据写入地址。 |
| 上传格式（`upload.format`） | 默认 POST 表单；原始文件可选 POST 或 PUT。 |
| 文件字段名（`upload.file_field`） | 表单默认 file，按图床文档填写。 |
| 鉴权请求头（`upload.auth_header`） | 默认 Authorization；也可填 X-API-Key。 |
| 鉴权内容（`upload.auth_value`） | 填写完整请求头值，例如 Bearer 加空格和令牌。留空不发送。 |
| 额外请求头（`upload.headers`） | 可选，JSON 字符串键值对，例如 {"Accept":"application/json"}。 |
| 额外请求参数（`upload.params`） | 默认留空。按图床要求填写 JSON 字符串键值对，例如 {"album":"art"}。原始 POST/PUT 会把参数放进网址，请勿填写凭据。 |
| 返回链接字段（`upload.result_path`） | 默认 data.url，支持嵌套 JSON 和纯文本直链。 |
| 链接前缀（`upload.link_prefix`） | 返回相对路径时填访问域名，例如 https://img.example.com。 |
| S3 服务端点（`upload.endpoint`） | 支持路径式寻址的 HTTPS 端点，不含桶名。 |
| 区域（`upload.region`） | R2 默认 auto，其他服务填写实际区域。 |
| 存储桶（`upload.bucket`） | 填已有桶名，例如 my-images。 |
| 访问密钥 ID（`upload.access_key`） | 填写仅允许写入目标目录的访问密钥 ID。 |
| 访问密钥（`upload.secret_key`） | 填写对应的 Secret Access Key。 |
| 公开访问域名（`upload.public_url`） | 例如 https://img.example.com，须能访问桶内原图，插件不会更改桶权限。 |
| 存储路径前缀（`upload.prefix`） | 默认 nai-studio/，其后按日期和随机文件名存储。 |
| 上传超时（`upload.timeout`） | 默认 60 秒，可填 1–300。超时结果不明时不自动重传。 |
| 上传并发（`upload.concurrency`） | 默认 2，可填 1–8。与生图槽独立。 |
| 最大重试次数（`upload.retries`） | 默认 2，可填 0–5。仅连接失败或明确限流时重试。 |

### 图片接口

| 设置 | 填写说明 |
| --- | --- |
| 连接列表（`connection.connections`） | 在 NAI Studio 页面的插件配置里维护；这里是 JSON 文本，一般不用手改。 |
| 连接顺序（`connection.chain`） | 在 NAI Studio 页面里拖动排序，松手即保存；这里是连接 id 的 JSON 数组，留空表示按列表顺序。 |
| 最多等图秒数（`connection.timeout`） | 默认 300。可填 1-900 的整数。 |
| 风格参考最多等几秒（`connection.vibe_timeout`） | 默认 20。读取风格参考时要单独问接口，超过这个时间就换下一条连接。 |
| 连续失败几次后熔断（`connection.breaker_threshold`） | 默认 3。某条连接连续失败到这个次数就排到最后兜底，其它连接没出图时仍会试它，冷却后恢复正常顺序。 |
| 熔断冷却秒数（`connection.breaker_cooldown`） | 默认 120。冷却只影响先试谁：冷却中的连接会排到最后兜底，不会因此完全不出图；冷却结束后恢复正常顺序。 |
| 出图前先探测接口（`connection.probe_relays`） | 默认关。开启后每次出图前先用空请求探测备用接口是否可用，自动跳过失效的中转站；官方接口不探测。 |

### NAI 4.5

| 设置 | 填写说明 |
| --- | --- |
| 模型名（`nai4.model`） | 默认 nai-diffusion-4-5-full。可选官方完整版 nai-diffusion-4-5-full 或精选版 nai-diffusion-4-5-curated。 |
| 默认图片尺寸（`nai4.size`） | 默认 832x1216。可填 宽x高，或提示词里的分辨率词：方图、竖图、横图、长图、宽图。 |
| 生成步数（`nai4.steps`） | 默认 23。可填 1-28 的整数。 |
| 提示词影响强度（`nai4.scale`） | 默认 5。可填 1-20 的数字。 |
| 生成算法（`nai4.sampler`） | 默认 k_euler_ancestral。只能选下拉里的算法；NAI 4.5 没有 DDIM，填别的保存时会提示选项无效。 |
| 细节生成方式（`nai4.noise_schedule`） | 默认 karras。只能选 karras、exponential、polyexponential；NAI 4.5 与 5 都不支持 native。 |
| 强度修正（`nai4.cfg_rescale`） | 默认 0。可填 0-20 的数字。 |
| Variety+ 增强（`nai4.variety_plus`） | 默认关。开启后向官方接口发送 skip_cfg_above_sigma 延迟采样参数；只有 NAI 4.5 支持，NAI 5 已取消该参数，开启也不会发送。 |
| SMEA 采样增强（`nai4.smea`） | 默认关。不再随请求发送，只参与本地的 Anlas 费用估算（官方接口已不收 sm 字段）。 |
| SMEA Dynamic（`nai4.smea_dyn`） | 默认关。不再随请求发送，只参与本地的 Anlas 费用估算，且需同时开启 SMEA。 |
| 负面提示词（Undesired Content）（`nai4.negative_prompt`） | 默认空。这里填的就是 NovelAI 的 Undesired Content，原样发给官方接口，不回显到聊天。 |
| 官方排除预设（`nai4.uc_preset`） | 默认不用预设，只发上面填的文字，不会偷偷加官方排除词。需要时可选 Heavy / Light / Human Focus / Furry Focus，官方那一组会一起发给接口。 |

### NAI 5

| 设置 | 填写说明 |
| --- | --- |
| 模型名（`nai5.model`） | 默认 nai-diffusion-5-full。可选官方完整版 nai-diffusion-5-full、精选版 nai-diffusion-5-curated，或 Medium（Turbo）快速档 nai-diffusion-5-full-medium；选它时步数固定 14、Euler Ancestral、Heavy 排除预设，负面词和细节生成方式不会发出去。 |
| 默认图片尺寸（`nai5.size`） | 默认 832x1216。可填 宽x高，或提示词里的分辨率词：方图、竖图、横图、长图、宽图。 |
| 生成步数（`nai5.steps`） | 默认 28。可填 1-28 的整数。 |
| 提示词影响强度（`nai5.scale`） | 默认 5。可填 1-20 的数字。 |
| 生成算法（`nai5.sampler`） | 默认 k_euler_ancestral。只能选下拉里的算法；NAI 5 没有 DPM++ SDE，也没有 DDIM，填别的保存时会提示选项无效。 |
| 细节生成方式（`nai5.noise_schedule`） | 默认 karras。只能选 karras、exponential、polyexponential；NAI 4.5 与 5 都不支持 native。 |
| 强度修正（`nai5.cfg_rescale`） | 默认 0。可填 0-20 的数字。 |
| Variety+ 增强（`nai5.variety_plus`） | 默认关。开启后向官方接口发送 skip_cfg_above_sigma 延迟采样参数；只有 NAI 4.5 支持，NAI 5 已取消该参数，开启也不会发送。 |
| SMEA 采样增强（`nai5.smea`） | 默认关。不再随请求发送，只参与本地的 Anlas 费用估算（官方接口已不收 sm 字段）。 |
| SMEA Dynamic（`nai5.smea_dyn`） | 默认关。不再随请求发送，只参与本地的 Anlas 费用估算，且需同时开启 SMEA。 |
| 负面提示词（Undesired Content）（`nai5.negative_prompt`） | 默认空。这里填的就是 NovelAI 的 Undesired Content，原样发给官方接口，不回显到聊天。 |
| 官方排除预设（`nai5.uc_preset`） | 默认不用预设，只发上面填的文字，不会偷偷加官方排除词。需要时可选 Heavy / Light / Human Focus / Furry Focus，官方那一组会一起发给接口。 |

### 聊天与权限

| 设置 | 填写说明 |
| --- | --- |
| 聊天默认模型（`access.default_family`） | 默认 nai4。可选 nai4 或 nai5。 |
| 使用模式（`access.mode`） | 默认 NAI 5 仅白名单可用。可选 所有人可用 / 仅白名单可用 / NAI 5 仅白名单可用。 |
| 白名单（`access.allowlist`） | 默认空。每行填 用户ID 或 适配器名:用户ID。 |
| 查 Danbooru 标签（`access.tag_lookup`） | 默认开。不确定标签时，只把英文候选词（例如 orange_cat）发给 Danbooru 查询，不发送聊天原句；普通生图不查。用 true 开、false 关，其他值不能保存；关闭后隐藏查词入口、不联网。 |
| 结果提示词（`access.result_prompt`） | 结束之后发一句话给模型让它生成回复。留空则只给模型结构化事实；填了会作为指令；{{facts}} 只能出现一次，写成它就会替换成任务事实。默认留空，可选。 |

### 图像设置

| 设置 | 填写说明 |
| --- | --- |
| 按描述选用分类预设（`access.auto_fragments`） | 默认开。可选 true 或 false。 |
| 额外图片工具（`access.extra_image_tools`） | 默认关。打开后 augment 多四样：线稿化 lineart、草图 sketch、清理杂物 declutter（走接口，会花 Anlas），以及像素对齐 pixel-snap（只在本地算，不花 Anlas，只适合像素画）。关着时这四样不出现在工具选项里。 |
| 增强放大（`access.enhance`） | 默认关。打开后 generate 可以填 enhance 1-5 档：把底图放大约 2 倍重绘，并自动加上防糊的那段提示词；V5 选第 5 档且底图不到 2.4MP 时改由服务端放大。按放大后的尺寸计费，不在免费额度内。关着时工具里没有这个参数。 |
| 局部重画留白（`access.inpaint_padding`） | 默认 96。可填 32-192 的整数，只在聚焦重画（focus=true）时生效：圈周围多留多少像素一起放大重画，留得越多上下文越完整，请求尺寸也越大。 |
| 蒙版扩张（`access.mask_grow`） | 默认 0（不扩）。可填 0-64 的整数：找到圈之后再往外扩几像素，顺带补上圈上的小缺口。圈画得紧、边缘总差一点时调大一点；扩太多会把圈外也改掉。 |

#### AI 超分

| 设置 | 填写说明 |
| --- | --- |
| 启用 AI 超分（`ai_upscale.enabled`） | 默认关。只有用户在本条聊天消息明确要求 AI 超分，才把所选图片交给下面配置的服务。不会改走其它方式。 |
| 超分接法（`ai_upscale.backend`） | 默认 ComfyUI。也可选通用 HTTP 或本机脚本；插件不安装模型或推理环境。 |
| ComfyUI 地址（`ai_upscale.comfy_url`） | 默认空。填 Kira 能访问的地址，例如 http://127.0.0.1:8188。不要加账号、密码或查询参数；开启时必填。 |
| API 格式工作流（`ai_upscale.workflow`） | 默认空，使用内置动漫 ESRGAN 模板。自定义时粘贴含 NAI Input、NAI Scale、NAI Output 三个绑定节点的 API 格式 JSON，最多 16000 字符；格式不对不能启用。 |
| 超分 HTTP 地址（`ai_upscale.http_url`） | 默认空。填完整 POST 地址，例如 http://127.0.0.1:8190/upscale。收 image 和 scale，直接回图；不要加账号、密码或查询参数。 |
| 可信脚本路径（`ai_upscale.script_path`） | 默认空。只接受部署者已登记的绝对路径，例如 /opt/upscale/run.py 或 D:/upscale/run.bat。未登记不执行，.bat 只在 Windows 可用。 |
| 最多等待秒数（`ai_upscale.timeout`） | 默认 120 秒，可填 10–300 秒整数。超时停止等待，不会再次提交；外部服务可能仍在处理。 |

### 后台绘图与画廊

| 设置 | 填写说明 |
| --- | --- |
| 同时生成数量（`queue.workers`） | 默认 2。可填 1-8 的整数。 |
| 最多待处理任务（`queue.capacity`） | 默认 10。可填 1-100 的整数。 |
| 每人每会话任务上限（`queue.per_user`） | 默认 4。可填 1-100 的整数。 |
| 一次最多生成张数（`queue.batch`） | 默认 4。可填 1-8 的整数。普通生成超出上限会截断；指定来源重画（roll）超出上限会拒绝，不提交。例如上限为 4 时，指定来源重画 5 张会拒绝。 |
| 两次提交间隔秒数（`queue.cooldown`） | 默认 0。可填 0-86400 的整数。 |
| 失败后做什么（`queue.failure_strategy`） | 默认 continue（继续）。可选 continue/stop；填 stop 会在自动安全重试用完后，停住仍在排队的同批任务，例如 stop。正在处理的任务继续，不取消可能已扣费的请求，不删图片；停住的任务可在任务页确认后重画。只影响之后新提交的任务，填其它值会提示选项无效。 |
| 失败自动重试次数（`queue.retries`） | 默认 1。可填 0-5 的整数。全部连接都没图以后，只有整条尝试链都能确认未被受理（限流 429 或连接没建立）才自动重发，种子不变；出现过超时、断连或 5xx 就留在任务页人工处理。填 0 表示一律人工，之后改设置只影响新任务。填错会拒绝保存。 |
| 重试间隔秒数（`queue.retry_delay`） | 默认 5。可填 0-300 的整数，例如 10 表示首次普通退避等 10 秒；之后每次翻倍，普通退避最多 60 秒。接口要求的 Retry-After 是等待下限，最多 91 秒；从首次提交算起超过 5 分钟就不再自动重试。之后改设置只影响新任务。填错会拒绝保存。 |
| 重试抖动百分比（`queue.retry_jitter`） | 默认 25。可填 0-100 的整数。实际等待时间在这个百分比内随机浮动，避免几个任务同时重试撞在一起；填 0 表示严格按间隔等。填错会拒绝保存。 |
| 每个模型最多保留图片数（`queue.max_images`） | 默认 0，表示不限制。可填 0-100000 的整数；NAI 4.5 与 NAI 5 分别计算，超过后清理该模型最旧的图片，收藏图片不会被自动清理。 |
| 图片保留天数（`queue.retention_days`） | 默认 0，表示不过期。可填 0-36500 的整数；生成超过 N 天的图片自动清理，收藏图片不会被自动清理。与数量上限同时设置时，先删过期的，再删超出数量的。 |

<!-- SETTINGS TABLE END -->

</details>

## 常见问题

- **没有出图权限？** 检查本条消息是否点名 NAI，以及「聊天与权限」中的白名单和模型限制。
- **接口不通？** 在「概览」查看连接状态，再检查接口地址后缀、密钥和代理。中转不支持空请求时，关闭「出图前先探测接口」。
- **图片变少了？** 检查「后台绘图与画廊」中的保留张数和天数。收藏的图片不会被自动清理。

## 致谢

感谢 [astrbot_plugin_novelai](https://github.com/xxuanzQAQ/astrbot_plugin_novela)、[astrbot_plugin_nai_series](https://github.com/muyouzhi6/astrbot_plugin_nai_series)、[Aaalice_NAI_Launcher](https://github.com/Aaalice233/Aaalice_NAI_Launcher) 和 [W.O.F_NAI_Launcher](https://github.com/z15087716457-stack/W.O.F_NAI_Launcher) 提供的参考。特别感谢 Aaalice_NAI_Launcher。
