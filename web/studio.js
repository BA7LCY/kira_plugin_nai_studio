/* Copyright (c) 2026 BA7LCY. MIT License. */
import { CATEGORIES, freshId, validateEntry, importDocument, selectVisible, pageTarget, searchText,
  loadConnections, dumpConnections, loadChain, dumpChain, nextConnectionId, moveStep, splitIds, healthTone, latencyPercentile,
  filterGallery, galleryModels, galleryParams, galleryParamLine, fullPromptText, splitTags, joinTags, tagWeight, bumpTagWeight,
  dropTag, nextTab, TABS, referenceLine, gallerySendLine, gallerySendRef, pickChatComposer, settingGroups
} from "./studio-model.mjs";

import { createTaskController, taskActions, taskActionLabel } from "./task-controller.mjs";
import { createAssetController } from "./asset-controller.mjs";
import { createRecipeController } from "./recipe-controller.mjs";
import { createBackupController } from "./backup-controller.mjs";
import { createGalleryController } from "./gallery-controller.mjs";
import { createComparisonController } from "./comparison-controller.mjs";
import { createMaskController } from "./mask-controller.mjs";
import { createFragmentEditor } from "./fragment-controller.mjs";
import { galleryFiltersActive } from "./gallery-model.mjs";
import { applyPresetPatch, createDefaultDrafts } from "./preset-state.mjs";
import { createViewerState } from "./viewer-state.mjs";
import { createPageOwnership } from "./page-state.mjs";
import { createThumbnailQueue } from "./thumbnail-queue.mjs";
import { boundedText, textLength } from "./text-model.mjs";
import { createTransferClient } from "./transfer-client.mjs";
import { createTransferController } from "./transfer-controller.mjs";

const API = "/api/plugin/kira_plugin_nai_studio";
// Every lookup in this file is either a plain "#id" or one class selector. Ids
// are resolved once and re-checked for connectedness, so a render pass never
// re-runs the selector engine for labels that cannot have moved. Rebuilt nodes
// (the editor fields, for instance) fail `isConnected` and are re-resolved.
const idElements = new Map();
const $ = selector => {
  if (selector.charCodeAt(0) !== 35 || selector.indexOf(" ") > -1 || selector.indexOf("[") > -1 || selector.indexOf(".") > -1) return document.querySelector(selector);
  const cached = idElements.get(selector);
  if (cached !== undefined && cached.isConnected) return cached;
  const element = document.getElementById(selector.slice(1));
  if (element) idElements.set(selector, element); else idElements.delete(selector);
  return element;
};
const words = {
  zh: {
    compareSelected:"比较选中", compareHint:"只列已知参数差异，不评价画面优劣。选一张只准备并复制重画请求；发到可读取该图的聊天才会出图并收费。", compareImage:"图片", compareContinue:"选这张继续重画", compareUnknown:"未记录", compareEmpty:"空文本", compareLoading:"正在读取比较参数", comparePreparing:"正在准备重画参数", comparePrepared:"已准备并复制请求，尚未生成", compareSelectionError:"请选择2–4张不同的图片", compareResponseError:"比较返回数据无效", compareField_prompt:"提示词", compareField_negative_prompt:"负面词", compareField_model:"模型", compareField_width:"宽", compareField_height:"高", compareField_seed:"种子", compareField_sampler:"采样器", compareField_steps:"步数", compareField_scale:"CFG",
    fragmentMode:"片段选择方式", fragmentMode_fixed:"固定：用原提示词", fragmentMode_sequence:"顺序：逐张轮流选候选", fragmentMode_random:"随机：每张抽一个候选", fragmentMode_locked:"锁定：每张用指定候选", fragmentModeHint:"默认固定。固定方式使用上面的提示词；其余方式只用选中的候选，上面的原文仍保留，不会再拼一遍。", fragmentChoices:"候选文字列表", fragmentChoicesHint:'填写 JSON 字符串列表，例如 ["red_hair", "blue_hair"]。最多64项，每项1–16000字符且不能只写空白，合计不超过64KiB；保留每项原文和顺序。固定方式可填 []，其他方式至少1项。', fragmentLock:"锁定候选", fragmentLockHint:"列表中的第1项位置为0；只有锁定方式使用这里的选择。", fragmentLockChoose:"请选择要锁定的候选", fragmentNoGeneration:"仅编辑，保存也不会出图或推进顺序", invalid_fragment_mode:"请选择固定、顺序、随机或锁定方式", invalid_fragment_choices:"候选须是最多64项的 JSON 字符串列表，每项1–16000字符，合计最多64KiB；非固定方式不能留空", invalid_fragment_lock:"锁定方式必须选择列表中有效的候选，位置0也有效",
    presets:"画风预设", fragments:"分类预设", config:"插件配置", save:"保存", saved:"已保存",
    searchPreset:"输入名称搜索", noMatch:"没有匹配的预设", noPresets:"还没有预设，请先导入",
    new:"新建预设", edit:"编辑预设", duplicate:"复制预设", delete:"删除预设", all:"全部", none:"无预设", default:"默认",
    name:"预设名称", model:"模型", category:"分类", prompt:"提示词",
    artist_prompt:"提示词", negative_prompt:"该预设负面提示词", preview_prompt:"试画内容", preview_size:"展示图尺寸", description:"预设说明",
    character:"角色", clothing:"衣服", scene:"场景", action:"动作", item:"物品", unclassified:"待分类", gallery:"图册", list:"列表",
    inherit:"继承模型默认负面词", upload:"上传展示图", noImage:"暂无展示图", zoom:"查看大图", copy:"复制提示词", copied:"已复制",
    search:"搜索名称或提示词", empty:"暂无预设", noMatch:"没有匹配的预设", reload:"重新读取", import:"导入", export:"导出",
    cancel:"取消", confirm:"确认", apply:"应用修改", close:"关闭", selectVisible:"全选当前结果", selection:"已选", total:"个预设",
    defaultPreset:"默认预设", defaultPick:"选择默认预设", defaultNameLabel:"名称", defaultNamePlaceholder:"例如 默认画质", noDefaultPresets:"还没有默认预设，填写名称和提示词后保存", defaultNameRequired:"请填写名称", artistPrompt:"提示词", negativePrompt:"该预设负面提示词", appendQuality:"自动追加", appendQualityHint:"勾选后这个预设的内容会追加到 LLM 提示词后面；不勾选就只用 LLM 写的提示词。新建默认预设时默认勾选，可以自己取消。", defaultHint:"没选中预设时什么也不加，完全用 LLM 写的提示词；选中预设并勾选「自动追加」才会追加它的内容。", defaultSaved:"默认预设已保存", deleteDefault:"删除默认预设", deleteDefaultMessage:"删除后这个模型的默认预设会被清空。", defaultName:"默认画质", builtinPreset:"默认画质", move:"移动分类", up:"上移", down:"下移", deleteSelected:"删除选中项",
    jsonFile:"JSON 文件", append:"导入到列表", importPlaceholder:"粘贴原有预设 JSON",
    discard:"放弃当前表单修改？", discardMessage:"重新加载会恢复服务器上的数据。", editorDiscard:"关闭会放弃当前表单修改。",
    deleteMessage:"删除后会立即保存。", saveFirst:"预设已不存在，无法上传展示图", uploadDone:"展示图已保存", imageQueued:"展示图将在保存预设时上传",
    importDone:"已导入并保存", fileLarge:"JSON 文件超过 32 MB", imageLarge:"展示图超过 24 MB", failed:"请求失败", requestTimeout:"服务器太久没有回应，请检查连接后重试",
    folderImport:"从本机文件夹导入（presets.json + previews/）", replaceExisting:"替换现有预设（不勾选则按 id 合并）", renameDuplicates:"重名项自动改名（追加编号）", startImport:"开始导入", needFolder:"请填写文件夹路径", importing:"正在导入，请稍候……", imported:"已导入", previews:"张展示图",
    auth:"登录已失效，请重新登录 Kira", copyFailed:"浏览器未允许复制，已选中提示词", loadFailed:"读取失败，请重新加载",
    invalid_name:"名称应为 1-120 字符", invalid_prompt:"提示词格式无效或超过 16000 字符", invalid_category:"请选择有效分类并填写提示词",
    invalid_model:"模型必须为 nai4 或 nai5", invalid_size:"尺寸需为 64 的倍数，面积不超过 2097152",
    invalid_import:"无法读取预设数据", duplicateName:"同一模型的画风或分类预设名称已存在",
    connection:"图片连接", nai4:"NAI 4.5", nai5:"NAI 5", access:"工具与权限", queue:"队列",
    protocol:"接口类型",
    timeout:"请求超时秒数", stream:"中转接口使用流式请求",
    modelName:"模型名", size:"默认尺寸", steps:"步数", scale:"CFG", sampler:"采样器", noise_schedule:"噪声调度", cfg_rescale:"CFG 重缩放",
    default_family:"聊天默认模型",
    mode:"使用模式", allowlist:"白名单", workers:"同时生成数量", capacity:"队列容量",
    per_user:"每人每会话待处理任务上限", batch:"单次最多生成张数", cooldown:"提交间隔（秒）", retention_days:"任务和图片保留天数",
    reveal:"显示或隐藏密钥",
    nai4_negative_prompt:"NAI 4.5 默认负面提示词", nai5_negative_prompt:"NAI 5 默认负面提示词",
    configReload:"保存配置并重载？", configReloadMessage:"正在生成或发送的任务会标为结果未确认，不自动重复提交。",
    style:"画风", library:"预设库", favorites:"收藏", favorite:"收藏预设", copyPrompt:"复制提示词", download:"下载",
    shared:"NAI 4.5 与 NAI 5 通用", sharedHint:"勾选后这个预设会同时出现在两个模型下，也能设为另一个模型的默认画风。", bothModels:"NAI 4.5 + NAI 5",
    copyTo:"复制到另一模型",
    historyGallery:"画廊", historyImages:"历史图片", deleteImages:"删除图片", deleteImagesMessage:"删除后无法恢复，确定删除选中的图片？", deleted:"已删除", galleryEmpty:"暂无历史图片", galleryPrompt:"提示词", galleryFavorite:"收藏图片",
    galleryModel:"模型", gallerySize:"尺寸", galleryTime:"时间", gallerySeed:"种子", galleryFallback:"接口切换", totalImages:"张图片", refreshGallery:"刷新画廊", galleryRefreshed:"画廊已刷新",
    gallerySteps:"步数", galleryScale:"CFG 强度", gallerySampler:"采样器", galleryNoise:"噪声调度", galleryUc:"UC 预设", galleryNegative:"负面提示词", galleryProvider:"接口",
    galleryFilterAll:"全部", galleryFilterFavorites:"收藏", galleryAllModels:"全部模型", galleryModelFilter:"按模型筛选",
    galleryCopyParams:"复制参数", gallerySeedCopy:"复制种子", galleryNoMatch:"没有匹配的图片", galleryDetails:"参数与种子",
    copyNegativePrompt:"复制负面提示词", copyFullPrompt:"复制完整提示词", 
    batchSelect:"批量选择", pick:"选择", exportSelected:"导出选中", exportAll:"导出全部", exportBare:"导出 JSON（不带图）", exportZip:"导出 ZIP（含图）", exportEmpty:"请先选择要导出的项目", prevPage:"上一页", nextPage:"下一页",
    assets:"素材", assetNew:"保存新素材", assetEdit:"编辑素材", assetDelete:"删除素材", assetUse:"复制用法", assetSearch:"搜索素材", assetEmpty:"还没有保存素材", assetCount:"个素材", assetLoading:"正在读取素材……", assetName:"素材名称", assetFile:"原图（最多 24 MB）", assetMode:"默认用法", assetModeimage:"图生图底图", assetModevibe:"风格", assetModedirector:"人物", assetDescription:"说明", assetTags:"标签（逗号分隔）", assetScope:"管理聊天的个人素材，不自动与其他聊天或账号共享。", assetCapability:"实际生成按模型能力检查，不支持的用法不会静默丢弃。", assetDeleteHint:"删除素材记录；仍被方案或任务使用时会拒绝删除。", assetNameError:"素材名称应为 1-120 字符", assetDescriptionError:"说明最多 4000 字符", assetModeError:"请选择有效的素材用法", assetTagsError:"最多 32 个标签，每个 1-40 字符", assetFileError:"请选择 1 字节至 24 MB 的原图", assetResponseError:"素材响应格式无效，请重新读取",
    recipes:"完整方案", recipeTextLibrary:"画风与片段", recipeScope:"完整参数和素材编号独立保存，旧画风与片段仍是文本。编辑与套用不会生成图片。", recipeSearch:"搜索方案", recipeNew:"新建完整方案", recipeEdit:"编辑完整方案", recipeDelete:"删除完整方案", recipeDeleteHint:"删除方案记录并释放自己的素材关联，不删除素材或历史图片。", recipeEmpty:"还没有完整方案", recipeCount:"个方案", recipeLoading:"正在读取方案……", recipeName:"方案名称", recipeDescription:"说明", recipeSeedPolicy:"种子策略", recipeSeedrandom:"每次随机", recipeSeedfixed:"固定非零种子", recipeParameters:"完整绘图参数 JSON", recipeInputs:"素材用途 JSON（image、vibe、director）", recipeInputHint:"只填写已保存素材编号，三种用法只能选一种；人物编号顺序与参数一致。固定策略需要非零种子。", picturePrepare:"套图片参数", pictureSourceKind:"来源类型", pictureMissing:"图片中未记录", pictureInputsHint:"图库或素材图片只套用已有参数，保留当前草稿的素材用途。", recipePrepareTitle:"选择来源并套用到草稿", recipeSource:"来源编号或完整名称", recipeApplyMode:"套用方式", recipeAll:"全部参数", recipePrompts:"只提示词", recipeOnlyParameters:"只生成参数", recipeCustom:"自选字段", recipeFields:"自选字段（逗号分隔）", recipeExplicit:"明确覆盖字段 JSON（优先于来源）", recipeApplyInputs:"图片用途", recipeInputsAuto:"全部套用时取来源，其余保留草稿", recipeInputsYes:"采用来源素材", recipeInputsNo:"保留草稿素材", recipeDraftApply:"仅套用到草稿", recipePrepareHint:"只准备，不保存也不生成；明确的 0、false 和空负面词仍然有效。", recipePrepared:"已准备，尚未保存或生成", recipeJsonError:"请输入不超过 1 MB 的 JSON 对象", recipeInputsError:"素材用途只能使用已保存编号，三种用法互斥且人物最多 16 项", recipeParameterError:"绘图参数或自选字段无效，不接受路径和身份字段", recipeNameError:"方案名称应为 1-120 字符", recipeMetadataError:"说明、收藏或标签格式无效", recipePromptError:"请填写参数中的 prompt，长度为 1-16000 字符", recipeSeedError:"固定策略需要 1-4294967295 的整数种子", recipeSourceError:"请填写来源编号或完整名称", recipeResponseError:"方案响应格式无效，请重新读取",
    backupTitle:"创作备份", backupScope:"包含当前管理聊天的素材与方案、预设、设置和去掉密钥的连接清单。导入只追加素材和方案；预设同名跳过，设置和连接需配置版本一致才应用。", backupScopeGallery:"包含当前管理聊天的素材与方案、预设、设置和去掉密钥的连接清单，以及整个图库的原图与索引。图库导入保原归属、只追加、不恢复排队或投递；预设同名跳过，设置和连接需配置版本一致才应用。", backupSettingsNotApplied:"设置与连接没有应用，已导入的数据仍保留。请在设置页核对，不要重复上传整个 ZIP。", galleryCount:"张图库图片", backupImportUncertain:"导入结果未确认。先核对图库、素材和方案；此页已锁住重传，确认后再决定是否重新载入页面。", backupRefreshFailed:"页面刷新失败，已导入的数据仍保留", backupExport:"下载创作备份", backupImport:"增量导入备份", backupChoose:"选择创作备份 ZIP", backupLimit:"压缩包上限", backupWorking:"正在处理备份……", backupDownloaded:"备份已交给浏览器下载", backupImported:"备份已增量导入", backupFileError:"请选择大小在允许范围内的创作备份 ZIP", backupResponseError:"备份响应格式无效，请重新读取",
    galleryQuery:"全库关键词", galleryQueryPlaceholder:"例如 blue eyes, beach", galleryDateFrom:"开始日期", galleryDateTo:"结束日期", galleryBatch:"批次编号", galleryQueryApply:"筛选全库", galleryQueryReset:"清空筛选", galleryQueryHint:"关键词、日期和批次查全库；模型与收藏只筛当前页。日期按服务器本地日期，包括起止日。", galleryQueryLoading:"正在筛选全库……", galleryQueryApplied:"已应用筛选", galleryQueryError:"关键词最多512字/16逗号分隔项，批次最多80字；日期须有效且开始不晚于结束。", galleryResponseError:"图库响应格式无效，请重新读取。",
    pageJump:"跳转到页码", searchHint:"按 / 键聚焦搜索",
    transferOpen:"传输", transferTitle:"大文件传输", transferHint:"大文件会分块并行传输。关闭页面或重启插件后，进度仍保存在本机；上传若缺少原文件，会提示重新选择。", transferClean:"清除已完成", transferEmpty:"暂无传输记录", transferCount:"{count} 项传输", importFileHint:"选择 JSON 文件会分块上传，网络中断或页面刷新后可在“传输”里继续；粘贴文本仍按原方式导入。",
    transferKindPresets:"预设", transferKindAsset:"素材", transferKindBackup:"创作备份", transferKindGallery:"图库", transferKindFile:"文件",
    transferState_uploading:"上传中", transferState_ready:"待提交", transferState_committing:"正在提交", transferState_committed:"已完成", transferState_failed:"失败", transferState_paused:"已暂停", "transferState_needs-source":"需要原文件", transferState_building:"正在打包", transferState_downloading:"下载中", transferState_saving:"正在保存", transferState_downloaded:"已下载，待保存", transferState_done:"已保存", transferStateFailed:"传输失败，可重试", transferStateFailedServer:"提交失败，需重新上传", transferBuilt:"已生成", transferWaiting:"等待上传", transferBuilding:"等待服务器打包",
    transferPause:"暂停", transferResume:"继续", transferPickSource:"选择原文件", transferRestart:"重新上传", transferRetry:"重试", transferSave:"保存文件", transferRemove:"移除记录", transferDelete:"删除", transferDeleteHint:"删除后本机进度会被清除，服务器上的临时文件会过期清理。", transferRemoveHint:"只移除本机记录，不删除已导入的数据或导出文件。", transferRestartHint:"重新上传会创建新的传输，旧记录保留；提交失败的结果需先核对是否已导入。", transferCommittingLocked:"服务器正在提交，请等待结果，不能删除这个记录。", transferFailed:"传输操作失败", transferSourceError:"选择原文件失败", transferCleaned:"已清除完成的传输记录", transferStarted:"已开始传输，可在顶部“传输”查看进度和断点恢复。", transferExportStarted:"已开始准备导出，可在顶部“传输”查看进度并下载。", transferDownloadDone:"导出文件已保存", transferImportDone:"预设已导入", transferAssetDone:"素材已保存", transferBackupDone:"备份已增量导入", transferPresetFileLarge:"JSON 文件超过 256 MB", transferInvalidFile:"请选择有效的文件",
  },
  en: {
    compareSelected:"Compare selected", compareHint:"Known parameters only, no quality rating. Choosing an image prepares and copies a reroll request; generation is charged only after it is sent to a chat allowed to read that image.", compareImage:"Image", compareContinue:"Continue from this image", compareUnknown:"Not recorded", compareEmpty:"Empty text", compareLoading:"Reading comparison", comparePreparing:"Preparing reroll", comparePrepared:"Prepared and copied, not generated", compareSelectionError:"Select 2–4 different images", compareResponseError:"Invalid comparison response", compareField_prompt:"Prompt", compareField_negative_prompt:"Negative", compareField_model:"Model", compareField_width:"Width", compareField_height:"Height", compareField_seed:"Seed", compareField_sampler:"Sampler", compareField_steps:"Steps", compareField_scale:"CFG",
    fragmentMode:"Fragment selection", fragmentMode_fixed:"Fixed: use original prompt", fragmentMode_sequence:"Sequence: cycle per image", fragmentMode_random:"Random: choose per image", fragmentMode_locked:"Locked: use one candidate", fragmentModeHint:"Fixed uses the prompt above. Other modes use only the chosen candidate and retain the original text without appending it again.", fragmentChoices:"Candidate text list", fragmentChoicesHint:'Enter a JSON string list, e.g. ["red_hair", "blue_hair"]. Up to 64 entries, 1–16000 characters each, 64 KiB total; text and order are preserved. Fixed may use []; other modes need at least one entry.', fragmentLock:"Locked candidate", fragmentLockHint:"The first entry is position 0. Only Locked uses this selection.", fragmentLockChoose:"Choose a candidate", fragmentNoGeneration:"Editing and saving do not generate or advance sequence", invalid_fragment_mode:"Choose Fixed, Sequence, Random or Locked", invalid_fragment_choices:"Use a JSON string list of up to 64 nonempty entries, 1–16000 characters each, 64 KiB total; nonfixed modes need candidates", invalid_fragment_lock:"Select a valid candidate for Locked; position 0 is valid",
    presets:"Style presets", fragments:"Prompt presets", config:"Configuration", save:"Save", saved:"Saved",
    searchPreset:"Search by name", noMatch:"No matching preset", noPresets:"No presets yet, import first",
    new:"New preset", edit:"Edit preset", duplicate:"Duplicate preset", delete:"Delete preset", all:"All", none:"None", default:"Default",
    name:"Preset name", model:"Model", category:"Category", prompt:"Prompt",
    artist_prompt:"Prompt", negative_prompt:"Negative prompt", preview_prompt:"Sample prompt", preview_size:"Sample size", description:"Description",
    character:"Character", clothing:"Clothing", scene:"Scene", action:"Action", item:"Item", unclassified:"Unclassified", gallery:"Gallery", list:"List",
    inherit:"Use model's default negative prompt", upload:"Upload preview", noImage:"No preview", zoom:"View full image", copy:"Copy prompt", copied:"Copied",
    search:"Search names or prompts", empty:"No presets", noMatch:"No matching presets", reload:"Reload", import:"Import", export:"Export",
    cancel:"Cancel", confirm:"Confirm", apply:"Apply changes", close:"Close", selectVisible:"Select visible", selection:"Selected", total:"presets",
    defaultPreset:"Default preset", defaultPick:"Pick default preset", defaultNameLabel:"Name", defaultNamePlaceholder:"e.g. Default quality", noDefaultPresets:"No default presets yet; enter a name and prompt, then save", defaultNameRequired:"Enter a name", artistPrompt:"Prompt", negativePrompt:"Negative prompt", appendQuality:"Auto append", appendQualityHint:"When checked, this preset's text is appended after the LLM prompt; when unchecked only the LLM prompt is used. A new preset starts checked; untick it if you do not want it.", defaultHint:"With no preset selected nothing is added. Select a preset and check Auto append to append its text.", defaultSaved:"Default preset saved", deleteDefault:"Delete default preset", deleteDefaultMessage:"Deleting clears this model's default preset.", defaultName:"Default quality", builtinPreset:"Default quality", move:"Move category", up:"Move up", down:"Move down", deleteSelected:"Delete selected",
    jsonFile:"JSON file", append:"Add to list", importPlaceholder:"Paste existing preset JSON",
    discard:"Discard changes?", discardMessage:"Reload restores the data saved on the server.", editorDiscard:"Closing discards changes in this form.",
    deleteMessage:"Deletion is saved immediately.", saveFirst:"Preset no longer exists, cannot upload a preview", uploadDone:"Preview saved", imageQueued:"Preview uploads when you save the preset",
    importDone:"Imported and saved", fileLarge:"JSON exceeds 32 MB", imageLarge:"Preview exceeds 24 MB", failed:"Request failed", requestTimeout:"The server never answered. Check the connection and try again",
    folderImport:"Import from a local folder (presets.json + previews/)", replaceExisting:"Replace existing presets (otherwise merge by id)", renameDuplicates:"Rename duplicates automatically (append a number)", startImport:"Start import", needFolder:"Enter a folder path", importing:"Importing, please wait...", imported:"Imported", previews:"previews",
    auth:"Session expired. Sign in to Kira again", copyFailed:"Clipboard unavailable. Prompt selected", loadFailed:"Load failed. Please reload",
    invalid_name:"Name must contain 1-120 characters", invalid_prompt:"Invalid prompt or more than 16000 characters", invalid_category:"Choose a category and enter a prompt",
    invalid_model:"Model must be nai4 or nai5", invalid_size:"Dimensions must be multiples of 64; area limit 2097152",
    invalid_import:"Invalid preset data", duplicateName:"This preset name already exists",
    connection:"Image connection", nai4:"NAI 4.5", nai5:"NAI 5", access:"Tools and permissions", queue:"Queue",
    protocol:"Protocol",
    timeout:"Timeout (seconds)", stream:"Stream relay responses",
    modelName:"Model name", size:"Default size", steps:"Steps", scale:"CFG", sampler:"Sampler", noise_schedule:"Noise schedule", cfg_rescale:"CFG rescale",
    default_family:"Default model",
    mode:"Access mode", allowlist:"Allowlist", workers:"Concurrent requests", capacity:"Queue capacity",
    per_user:"Tasks per user and session", batch:"Maximum batch size", cooldown:"Cooldown (seconds)", retention_days:"Retention (days)",
    reveal:"Show or hide key",
    nai4_negative_prompt:"NAI 4.5 default negative prompt", nai5_negative_prompt:"NAI 5 default negative prompt",
    configReload:"Save and reload configuration?", configReloadMessage:"In-flight generation or delivery will be marked unconfirmed and will not be automatically replayed.",
    style:"Style", library:"Library", favorites:"Favorites", favorite:"Favorite preset", copyPrompt:"Copy prompt", download:"Download",
    shared:"Shared by NAI 4.5 and NAI 5", sharedHint:"The preset appears under both models and can be either model's default style.", bothModels:"NAI 4.5 + NAI 5",
    copyTo:"Copy to other model",
    historyGallery:"Gallery", historyImages:"History", deleteImages:"Delete images", deleteImagesMessage:"Permanently delete the selected images?", deleted:"Deleted", galleryEmpty:"No history images", galleryPrompt:"Prompt", galleryFavorite:"Favorite image",
    galleryModel:"Model", gallerySize:"Size", galleryTime:"Time", gallerySeed:"Seed", galleryFallback:"Route switched", totalImages:"images", refreshGallery:"Refresh gallery", galleryRefreshed:"Gallery refreshed",
    gallerySteps:"Steps", galleryScale:"CFG scale", gallerySampler:"Sampler", galleryNoise:"Noise schedule", galleryUc:"UC preset", galleryNegative:"Negative prompt", galleryProvider:"Route",
    galleryFilterAll:"All", galleryFilterFavorites:"Favorites", galleryAllModels:"All models", galleryModelFilter:"Filter by model",
    galleryCopyParams:"Copy parameters", gallerySeedCopy:"Copy seed", galleryNoMatch:"No matching images", galleryDetails:"Parameters and seed",
    copyNegativePrompt:"Copy negative prompt", copyFullPrompt:"Copy full prompt", 
    batchSelect:"Batch select", pick:"Select", exportSelected:"Export selected", exportAll:"Export all", exportBare:"Export JSON (no images)", exportZip:"Export ZIP (with images)", exportEmpty:"Select something to export first", prevPage:"Previous", nextPage:"Next",
    assets:"Assets", assetNew:"Save new asset", assetEdit:"Edit asset", assetDelete:"Delete asset", assetUse:"Copy usage", assetSearch:"Search assets", assetEmpty:"No saved assets", assetCount:"assets", assetLoading:"Loading assets…", assetName:"Asset name", assetFile:"Original image (up to 24 MB)", assetMode:"Default use", assetModeimage:"Initial image", assetModevibe:"Style", assetModedirector:"Character", assetDescription:"Description", assetTags:"Tags (comma separated)", assetScope:"Personal assets of the management chat; other chats and accounts remain separate.", assetCapability:"Model capabilities are checked; unsupported uses are never silently dropped.", assetDeleteHint:"Remove the asset record; assets used by recipes or tasks cannot be deleted.", assetNameError:"Name must contain 1-120 characters", assetDescriptionError:"Description is limited to 4000 characters", assetModeError:"Choose a valid use", assetTagsError:"Up to 32 tags, each 1-40 characters", assetFileError:"Select an original image of 1 byte to 24 MB", assetResponseError:"Invalid asset response. Reload the page.",
    recipes:"Complete recipes", recipeTextLibrary:"Styles and fragments", recipeScope:"Complete parameters and asset IDs are saved separately. Existing styles remain text. Editing and applying do not generate images.", recipeSearch:"Search recipes", recipeNew:"New complete recipe", recipeEdit:"Edit complete recipe", recipeDelete:"Delete recipe", recipeDeleteHint:"Remove this recipe and release its asset links without deleting assets or history images.", recipeEmpty:"No complete recipes", recipeCount:"recipes", recipeLoading:"Loading recipes…", recipeName:"Recipe name", recipeDescription:"Description", recipeSeedPolicy:"Seed policy", recipeSeedrandom:"Random each time", recipeSeedfixed:"Fixed nonzero seed", recipeParameters:"Complete image parameters JSON", recipeInputs:"Asset inputs JSON (image, vibe, director)", recipeInputHint:"Use saved asset IDs and only one input mode. Character ID order must match its settings. Fixed policy requires a nonzero seed.", picturePrepare:"Apply image parameters", pictureSourceKind:"Source type", pictureMissing:"Not recorded in image", pictureInputsHint:"Gallery and asset images only supply recorded parameters; current draft assets are kept.", recipePrepareTitle:"Select a source and apply to draft", recipeSource:"Source ID or full name", recipeApplyMode:"Apply mode", recipeAll:"All parameters", recipePrompts:"Prompts only", recipeOnlyParameters:"Generation parameters only", recipeCustom:"Selected fields", recipeFields:"Selected fields (comma separated)", recipeExplicit:"Explicit overrides JSON (higher priority)", recipeApplyInputs:"Image inputs", recipeInputsAuto:"Source for all; otherwise keep draft", recipeInputsYes:"Use source assets", recipeInputsNo:"Keep draft assets", recipeDraftApply:"Apply to draft only", recipePrepareHint:"Prepare only: no save or generation. Explicit 0, false and empty negative text remain effective.", recipePrepared:"Prepared; not saved or generated", recipeJsonError:"Enter a JSON object up to 1 MB", recipeInputsError:"Use saved IDs, one input mode, and at most 16 characters", recipeParameterError:"Invalid parameters or selected fields; identity and paths are not accepted", recipeNameError:"Name must contain 1-120 characters", recipeMetadataError:"Invalid description, favorite flag or tags", recipePromptError:"Enter prompt in parameters (1-16000 characters)", recipeSeedError:"Fixed policy requires an integer seed of 1-4294967295", recipeSourceError:"Enter a source ID or full name", recipeResponseError:"Invalid recipe response. Reload.",
    backupTitle:"Creation backup", backupScope:"Includes assets and recipes of the current management chat, presets, settings and key-free connection records. Assets and recipes are appended, same-name presets are skipped, and settings and connections require the current configuration revision.", backupScopeGallery:"Includes assets and recipes of the current management chat, presets, settings, key-free connection records, and originals plus index of the whole gallery. Gallery import preserves ownership and only appends; it never resumes generation or delivery. Same-name presets are skipped; settings and connections require the current configuration revision.", backupSettingsNotApplied:"Settings and connections were not applied. Imported data is retained; review settings without re-uploading the entire ZIP.", galleryCount:"gallery images", backupImportUncertain:"Import result is unconfirmed. Review gallery, assets and recipes first. Re-upload is locked on this page; only reload after checking the result.", backupRefreshFailed:"Page refresh failed; imported data is retained", backupExport:"Download creation backup", backupImport:"Append backup", backupChoose:"Choose creation backup ZIP", backupLimit:"Archive limit", backupWorking:"Processing backup…", backupDownloaded:"Backup sent to browser downloads", backupImported:"Backup appended", backupFileError:"Choose a creation backup ZIP within the size limit", backupResponseError:"Invalid backup response. Reload the page.",
    galleryQuery:"Full-gallery keywords", galleryQueryPlaceholder:"e.g. blue eyes, beach", galleryDateFrom:"From date", galleryDateTo:"To date", galleryBatch:"Batch ID", galleryQueryApply:"Filter full gallery", galleryQueryReset:"Clear filters", galleryQueryHint:"Keywords, dates and batch search the full gallery; model and favorites filter this page only. Dates use the server local calendar and include both days.", galleryQueryLoading:"Searching the full gallery…", galleryQueryApplied:"Applied filters", galleryQueryError:"Up to 512 characters/16 comma-separated terms and 80 characters for batch; use valid ordered dates.", galleryResponseError:"Invalid gallery response. Reload the page.",
    pageJump:"Jump to page number", searchHint:"Press / to focus search",
    transferOpen:"Transfers", transferTitle:"Large file transfers", transferHint:"Large files are sent in parallel chunks. Progress stays on this device after closing the page or restarting the plugin. If an upload lacks its source file, select it again when prompted.", transferClean:"Clear finished", transferEmpty:"No transfers yet", transferCount:"{count} transfers", importFileHint:"Choosing a JSON file uploads it in resumable chunks; after a network drop or page refresh continue from Transfers. Pasted text still uses the original import.",
    transferKindPresets:"Presets", transferKindAsset:"Asset", transferKindBackup:"Creation backup", transferKindGallery:"Gallery", transferKindFile:"File",
    transferState_uploading:"Uploading", transferState_ready:"Ready to commit", transferState_committing:"Committing", transferState_committed:"Completed", transferState_failed:"Failed", transferState_paused:"Paused", "transferState_needs-source":"Source file needed", transferState_building:"Building archive", transferState_downloading:"Downloading", transferState_saving:"Saving", transferState_downloaded:"Downloaded, not saved", transferState_done:"Saved", transferStateFailed:"Transfer failed; retry available", transferStateFailedServer:"Commit failed; upload again", transferBuilt:"Built", transferWaiting:"Waiting to upload", transferBuilding:"Waiting for the server to build",
    transferPause:"Pause", transferResume:"Resume", transferPickSource:"Choose source file", transferRestart:"Upload again", transferRetry:"Retry", transferSave:"Save file", transferRemove:"Remove record", transferDelete:"Delete", transferDeleteHint:"Deleting removes local progress; temporary server files expire later.", transferRemoveHint:"Removes only this local record. Imported data and exported files are kept.", transferRestartHint:"Uploading again creates a new transfer and keeps the old record. Verify whether a failed commit was imported before repeating it.", transferCommittingLocked:"The server is committing. Wait for the result; this record cannot be deleted.", transferFailed:"Transfer action failed", transferSourceError:"Could not select the source file", transferCleaned:"Finished transfer records cleared", transferStarted:"Transfer started. Open Transfers at the top to watch progress and resume.", transferExportStarted:"Export preparation started. Open Transfers at the top to watch progress and download.", transferDownloadDone:"Export file saved", transferImportDone:"Presets imported", transferAssetDone:"Asset saved", transferBackupDone:"Backup appended", transferPresetFileLarge:"JSON file exceeds 256 MB", transferInvalidFile:"Choose a valid file",
  },
};
// The library opens on "all" so a fresh visit shows the whole collection; the
// sidebar, counts, pager and search all read this one variable.
let locale = "zh", layout = "gallery", filter = "nai4", category = "all", query = "", favoritesOnly = false, view = "presets";
// The workbench tab is memory only: the host reloads the page for every open
// and setTab() below always starts on the overview.
let activeTab = "overview";
let data = { revision:0, presets:[], fragments:[], defaults:{ nai4:"", nai5:"" }, preview_ids:[] };
let gallery = { items: [], total: 0, more: false }, galleryRequest = null;
let galleryPage = 1;
// 模型和收藏仍筛当前页；关键词、日期、批次的页码与总数由服务器提供。
let galleryMode = "all", galleryModelValue = "";
const GALLERY_PAGE = 60;
const galleryPages = () => Math.max(1, Math.ceil(gallery.total / GALLERY_PAGE));
let loaded = false, fast = null, busy = false, config = null, configDirty = false, stamp = Date.now(), editor = null;
const PAGE = 60;
let page = 1;
const selected = new Map(), picked = new Set();
// Card/row nodes are cached per preset id. Flipping back to a visited page then
// moves the very same <article> elements back into #list: no element creation,
// no thumbnail re-request and no lost image state. Any data mutation (or a
// locale / preview change) drops the caches, so stale content can never come
// back; batching is keyed off the revision/`stamp` instead.
const cardCache = new Map(), rowCache = new Map(), galleryCache = new Map();
const NODE_CACHE_LIMIT = 900, PAGE_CACHE_LIMIT = 12;
const bumpCache = () => { cardCache.clear(); rowCache.clear(); galleryCache.clear(); };
const trimCache = map => { while (map.size > NODE_CACHE_LIMIT) map.delete(map.keys().next().value); };
// Sections start collapsed every time the dialog opens; the map only keeps
// them open across re-renders while the dialog stays open.
const settingOpen = new Map();
const t = key => words[locale][key] || key;
// Wrappers are reused per source entry so a rebuild after saving costs a
// WeakMap lookup per row instead of re-cloning tens of thousands of objects.
const wrappers = new WeakMap();
const wrap = (item, extra) => {
  let wrapper = wrappers.get(item);
  if (wrapper === undefined) {
    wrapper = { ...item, ...extra };
    wrappers.set(item, wrapper);
  }
  return wrapper;
};
let entrySource = null, entryCache = [], entryIndex = new Map();
let previewSource = null, previewSet = new Set();
const previews = () => {
  if (fast) return new Set(fast.previews ?? []);
  if (previewSource !== data) { previewSource = data; previewSet = new Set(data.preview_ids ?? []); }
  return previewSet;
};
const entries = () => {
  if (entrySource === data) return entryCache;
  entrySource = data;
  entryCache = [
    ...data.presets.map(item => wrap(item, { kind:"presets", category:"style" })),
    ...data.fragments.map(item => wrap(item, { kind:"fragments" })),
  ];
  // Card actions, selection checks and the default-preset panel all look an
  // entry up by id. A Map built alongside the array keeps those lookups O(1)
  // instead of scanning up to 28k wrappers several times per render.
  entryIndex = new Map();
  for (const item of entryCache) entryIndex.set(item.id, item);
  return entryCache;
};
// The filter+search pass over the full document is the most expensive pure
// computation in the view. It is memoised for the current filter/query pair and
// invalidated whenever the data changes (dataEpoch) instead of on every call.
let visibleKey = "", visibleRows = [], visiblePool = "", visibleQuery = "", dataEpoch = 0, poolKey = "", poolRows = [];
const invalidateEntries = () => { entrySource = null; visibleKey = ""; poolKey = ""; dataEpoch += 1; };
const inModel = (item, model) => item.model === model || !!item.shared;
// Everything the visible rows depend on except the query itself. Shared by the
// memo key and by the narrowing check, which may only reuse the previous rows
// while this part is unchanged.
const queryPool = () => `${dataEpoch}:${filter}:${category}:${favoritesOnly ? 1 : 0}`;
const visible = () => {
  const key = `${queryPool()}:${query}`;
  if (key === visibleKey) return visibleRows;
  const pool = queryPool();
  const previous = pool === visiblePool ? { rows:visibleRows, query:visibleQuery } : null;
  visibleRows = selectVisible(entries(), { model:filter, category, query, favoritesOnly, hideDefaultOnly:true }, previous);
  visibleKey = key; visiblePool = pool; visibleQuery = query;
  return visibleRows;
};
const modelEntries = () => {
  const key = `${dataEpoch}:${filter}`;
  if (key === poolKey) return poolRows;
  poolRows = entries().filter(item => inModel(item, filter) && !(item.kind === "presets" && item.default_only));
  poolKey = key;
  return poolRows;
};
const find = id => {
  entries();
  return entryIndex.get(id)
    || (fast?.items ?? []).find(item => item.id === id)
    || (fast?.default_items ?? []).find(item => item.id === id);
};

function node(tag, props = {}, children = []) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "text") element.textContent = value;
    else if (key === "class") element.className = value;
    else if (key === "data") Object.assign(element.dataset, value);
    else if (key in element) element[key] = value;
    else element.setAttribute(key, value);
  }
  element.append(...children); return element;
}
const icon = name => node("i", { "data-lucide":name });
// lucide.min.js is a deferred classic script and this file is a deferred module,
// so the bundle executes first (deferred scripts run in document order). The
// fallback below only matters when the request is slow, blocked or failed:
// icons() then queues one repaint for when the bundle arrives instead of throwing.
let iconsPending = false;
const paintIcons = (root = document) => {
  const lucide = window.lucide;
  if (!lucide || typeof lucide.createIcons !== "function") return false;
  // `root` keeps the per-render icon pass local to the freshly built nodes
  // instead of walking the whole document.
  lucide.createIcons({ attrs:{ "aria-hidden":"true" }, root });
  return true;
};
const icons = (root = document) => {
  if (paintIcons(root) || iconsPending) return;
  iconsPending = true;
  const flush = () => { iconsPending = false; paintIcons(); };
  // `load` on the element fires right after the deferred script executes; the
  // window fallback covers a bundle tag that was already resolved or replaced.
  document.querySelector('script[src*="lucide"]')?.addEventListener("load", flush, { once:true });
  window.addEventListener("load", flush, { once:true });
};
function button(action, image, id, danger = false) {
  return node("button", { type:"button", class:`icon-button${danger ? " danger" : ""}`, title:t(action), "aria-label":t(action), data:{ action, id } }, [icon(image)]);
}
// Guarded DOM writes: writing a value that is already there still costs a style
// invalidation and, for text, a fresh text node. The render pass runs on every
// keystroke and every page flip, so the guards pay for themselves.
const setText = (element, value) => { if (element.textContent !== value) element.textContent = value; };
const setHidden = (element, hidden) => { if (element.hidden !== hidden) element.hidden = hidden; };
const setAttr = (element, name, value) => { if (element.getAttribute(name) !== value) element.setAttribute(name, value); };
const setDisabled = (element, value) => { if (element.disabled !== value) element.disabled = value; };
function toast(message) {
  const el = $("#toast");
  // A modal dialog paints above body-level popovers, so the note moves inside
  // whichever dialog is open and comes back out once the page is alone again.
  const dialogs = document.querySelectorAll("dialog[open]");
  const host = dialogs.length ? dialogs[dialogs.length - 1] : document.body;
  if (el.parentElement !== host) host.appendChild(el);
  el.textContent = message; el.hidden = false;
  if (typeof el.showPopover === "function") { try { el.showPopover(); } catch {} }
  clearTimeout(toast.timer); toast.timer = setTimeout(() => {
    el.hidden = true;
    if (typeof el.hidePopover === "function") { try { el.hidePopover(); } catch {} }
  }, 3200);
}
function error(message = "") { $("#error").textContent = message; $("#error").hidden = !message; }
// Every static label in index.html only changes with the locale, so the
// document-wide text pass runs once per locale instead of on every setBusy.
let textLocale = "";
function refreshText() {
  if (textLocale === locale) return;
  textLocale = locale;
  document.documentElement.lang = locale;
  document.querySelectorAll("[data-i18n]").forEach(element => { element.textContent = t(element.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach(element => { element.placeholder = t(element.dataset.i18nPlaceholder); });
  const labels = { import:"import", export:"export", "bulk-move":"move", "move-up":"up", "move-down":"down",
    "bulk-delete":"deleteSelected", "bulk-export":"exportSelected", "close-editor":"close", "close-image":"close", "close-config":"close",
    "batch-export":"exportSelected", "batch-all":"selectVisible", "batch-delete":"deleteSelected", "gallery-export":"exportAll", "gallery-refresh":"refreshGallery",
    "default-save":"save", "default-delete":"deleteDefault" };
  for (const [id, key] of Object.entries(labels)) { $("#" + id).title = t(key); $("#" + id).setAttribute("aria-label", t(key)); }
  for (const element of document.querySelectorAll("[data-layout]")) { element.title = t(element.dataset.layout); element.setAttribute("aria-label", t(element.dataset.layout)); }
  $("#search").placeholder = t("search"); $("#search").setAttribute("aria-label", t("search")); $("#search").title = t("searchHint");
  const jump = $("#page-input");
  jump.title = t("pageJump"); jump.setAttribute("aria-label", t("pageJump"));
  $("#import-text").placeholder = t("importPlaceholder");
}
// `#list` is busy while the boot request, a page request or a full-document
// request is in flight. The stylesheet dims the stale rows instead of blanking
// the page, so paging and searching never jump.
let pendingPages = 0;
const syncListBusy = () => setAttr($("#list"), "aria-busy", String(busy || pendingPages > 0 || !(loaded || fast)));
// Controls the busy sweep owns. The pager keeps its own state (see syncPager):
// paging must stay usable while the list itself is still loading.
const PAGER_CONTROLS = new Set(["page-prev", "page-next", "page-input"]);
const BUSY_SELECTOR = "main button, main input, main select, main textarea, #editor-dialog button, #asset-dialog button, #asset-dialog input, #asset-dialog select, #asset-dialog textarea, #recipe-dialog button, #recipe-dialog input, #recipe-dialog select, #recipe-dialog textarea, #config-dialog button, #config-view input, #config-view select, #config-view textarea";
// The sweep is a document-wide query plus one write per control (400+ buttons
// once 60 cards are on screen). Running it only when `busy` actually flips keeps
// a warm render from invalidating style for every card footer; nodes that are
// built while a request is already running are disabled at build time instead.
let busyPainted = null;
function paintBusy(value) {
  busyPainted = value;
  for (const element of document.querySelectorAll(BUSY_SELECTOR)) {
    if (PAGER_CONTROLS.has(element.id) || element.closest("#tab-bar")) continue;
    element.disabled = value;
  }
}
function setBusy(value) {
  busy = value;
  if (busyPainted !== busy) paintBusy(busy);
  setDisabled($("#save-config"), busy || !configDirty || !config);
  setDisabled($("#settings-save"), busy || !configDirty || !config);
  setDisabled($("#settings-reload"), busy);
  const booted = loaded || Boolean(fast);
  setDisabled($("#add"), busy || !booted);
  setDisabled($("#import"), busy || !booted);
  setDisabled($("#export"), busy);
  syncListBusy();
  const count = selected.size;
  setDisabled($("#bulk-delete"), busy || !count);
  setDisabled($("#bulk-export"), busy || !count);
  setDisabled($("#bulk-move"), busy || !count);
  const current = defaultEntry(), builtin = Boolean(current?.builtin);
  setDisabled($("#default-save"), busy || builtin || !defaultDirty());
  // Editable with no preset too: that is the "create one" state, and the box
  // must show the value the new preset will be saved with.
  setDisabled($("#default-append"), busy || builtin);
  setDisabled($("#default-name"), busy || builtin);
  $("#default-artist").readOnly = builtin;
  $("#default-negative").readOnly = builtin;
  setDisabled($("#bulk-category"), busy || [...selected.values()].includes("presets"));
  setDisabled($("#bulk-move"), $("#bulk-category").disabled || !count);
  const rows = fast?.items ?? visible();
  const index = count === 1 ? rows.findIndex(item => selected.has(item.id)) : -1;
  const total = rows.length;
  const pages = fast ? Math.max(1, Math.ceil(fast.total / PAGE)) : Math.max(1, Math.ceil(total / PAGE));
  setDisabled($("#move-up"), busy || index <= 0);
  setDisabled($("#move-down"), busy || index < 0 || index >= total - 1);
  if (index >= 0 && rows) {
    if (index > 0 && rows[index].kind !== rows[index - 1].kind) setDisabled($("#move-up"), true);
    if (index < rows.length - 1 && rows[index].kind !== rows[index + 1].kind) setDisabled($("#move-down"), true);
  }
  syncPager(pages);
  syncGalleryBusy();
  galleryController.sync();
  editor?.fragment?.sync();
  refreshText();
}
function syncGalleryBusy() {
  const loading = Boolean(galleryRequest);
  setAttr($("#gallery-list"), "aria-busy", String(loading));
  setDisabled($("#gallery-refresh"), busy || loading);
  setDisabled($("#image-mask"), busy || loading);
  // The batch bar lives in the gallery view and is owned by renderBatch; while
  // the preset library is open there is no gallery to lock at all.
  if (view !== "gallery") return;
  for (const control of $("#gallery-list").querySelectorAll("button, input")) setDisabled(control, loading);
}
// 请求覆盖整个响应读取；超时必须解除忙状态。
const REQUEST_TIMEOUT = 120000;
async function request(path, options = {}) {
  const { signal, timeout = REQUEST_TIMEOUT, responseType = "json", ...rest } = options;
  if (!["json", "blob"].includes(responseType)) throw new Error(t("failed"));
  const stop = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; stop.abort(); }, timeout);
  const forwardAbort = () => stop.abort();
  if (signal?.aborted) forwardAbort();
  else signal?.addEventListener("abort", forwardAbort, { once:true });
  try {
    const response = await fetch(API + path, { credentials:"same-origin", ...rest, signal:stop.signal });
    if (!response.ok) {
      let message = t("failed");
      try {
        const result = await response.json(), detail = result?.detail;
        if (typeof detail === "string") message = detail;
        // 冲突响应只取可显示的文案，不把提交状态或内部标识展示给用户。
        else if (response.status === 409 && detail && typeof detail === "object" && !Array.isArray(detail)
          && typeof detail.message === "string" && detail.message.trim()) message = detail.message;
      } catch (_) { /* 上游响应可能不是JSON，仍使用原错误提示。 */ }
      const error = new Error(response.status === 401 ? t("auth") : message);
      error.status = response.status;
      throw error;
    }
    return responseType === "blob" ? await response.blob() : await response.json();
  } catch (exc) {
    if (timedOut) {
      const error = new Error(t("requestTimeout"));
      error.status = 0;
      throw error;
    }
    throw exc;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", forwardAbort);
  }
}
const transferClient = createTransferClient({ api:API });
const assetController = createAssetController({ root:$("#tab-assets"), dialog:$("#asset-dialog"), request, node, t, copy, confirm, setBusy, isBusy:() => busy, api:API, language:() => locale, prepareImage:item => recipeController.fromImage("asset", item.id), transfer:transferClient, onTransferStarted:() => transferController.open() });
const recipeController = createRecipeController({ root:$("#recipe-view"), dialog:$("#recipe-dialog"), request, node, t, copy, confirm, setBusy, isBusy:() => busy, language:() => locale });
const backupController = createBackupController({ root:$("#creation-backup"), request, t, setBusy, isBusy:() => busy, transfer:transferClient, onTransferStarted:() => transferController.open(),
  imported:async value => { await Promise.all([assetController.load(), recipeController.load(), ...(value.gallery ? [loadGallery()] : [])]); } });
const galleryController = createGalleryController({ root:$("#gallery-view"), request, t, isBusy:() => busy, pageSize:GALLERY_PAGE,
  onPage:(images, number) => {
    gallery = images; galleryPage = number; galleryCache.clear();
    const ids = new Set(images.items.map(item => item.id));
    for (const id of picked) if (!ids.has(id)) picked.delete(id);
  },
  onState:loading => {
    galleryRequest = loading;
    if (view === "gallery") { renderGalleryView(); renderBatch(); }
    setBusy(busy);
  },
});
const comparisonController = createComparisonController({ dialog:$("#comparison-dialog"), request, node, t, copy, api:API,
  isBusy:() => busy || Boolean(galleryRequest), language:() => locale });
const taskController = createTaskController({ request, confirm, language:() => locale, isBusy:() => busy,
  onState:(value, phase) => { if (phase !== "confirm") setBusy(value); renderTasks(); },
  onResult:message => toast(message), reload:() => loadTasks(),
});
const maskController = createMaskController({ request, api:API, prepare:sendSentence,
  isBusy:() => busy || Boolean(galleryRequest) });
const transferController = createTransferController({
  root:document, dialog:$("#transfer-dialog"), client:transferClient, t, confirm, toast,
  onChanged:records => backupController.transferChanged(records),
  onCompleted:async records => {
    for (const record of records) {
      if (record.type !== "upload") continue;
      if (record.kind === "presets") {
        query = ""; page = 1; $("#search").value = ""; category = "all";
        await load();
        toast(t("transferImportDone"));
      } else if (record.kind === "asset") {
        await assetController.load();
        toast(t("transferAssetDone"));
      } else if (record.kind === "backup") {
        await backupController.completeTransfer(record);
      }
    }
  },
});
window.addEventListener("pagehide", () => maskController.destroy());
function openMask(item) {
  try {
    if (!maskController.open(item)) error("页面忙或没有可用的图库原图，请稍后再试");
  } catch (exc) { error(exc.message); }
}
let recipeView = false;

const QUALITY_TAGS = {
  nai4: "location, very aesthetic, masterpiece, no text",
  nai4c: "location, masterpiece, no text, -0.8::feet::, rating:general",
  nai5: "very aesthetic, masterpiece, no text",
  nai5c: "very aesthetic, masterpiece, no text",
};
const qualityTags = model => QUALITY_TAGS[model] || QUALITY_TAGS.nai4;
const builtinId = model => `builtin-quality-${model}`;
let defaultChoices = { revision:null, items:[] }, defaultChoicesRequest = null;
const defaultEntry = () => {
  const id = data.defaults[filter];
  if (!id) return null;
  if (id === builtinId(filter)) return {
    id, name: t("builtinPreset"), model: filter, artist_prompt: qualityTags(filter),
    negative_prompt: null, default_only: true, append_quality: true, builtin: true,
  };
  // Page mode carries the selected default in fast, so the panel can show it
  // without holding the whole preset document.
  entries();
  const stored = entryIndex.get(id);
  if (stored && inModel(stored, filter)) return stored;
  return (fast?.default_items ?? []).find(item => item.id === id && inModel(item, filter))
    ?? (fast?.items ?? []).find(item => item.id === id && inModel(item, filter))
    ?? defaultChoices.items.find(item => item.id === id && inModel(item, filter))
    ?? null;
};
function defaultDirty() {
  if (!(loaded || fast)) return false;
  const item = defaultEntry(), name = $("#default-name").value.trim();
  const artist = $("#default-artist").value, negative = $("#default-negative").value;
  const append = $("#default-append").checked;
  if (!item) return Boolean(name || artist.trim() || negative.trim());
  return name !== item.name || artist !== (item.artist_prompt ?? "")
    || negative !== (item.negative_prompt ?? "") || append !== Boolean(item.append_quality);
}
function renderDefaultsPanel() {
  const item = defaultEntry();
  const builtin = Boolean(item && item.builtin);
  $("#defaults-model").textContent = t(filter);
  $("#default-delete").hidden = !item || builtin;
  const pick = $("#default-pick"), name = $("#default-name");
  const draft = defaultDrafts.get(filter);
  if (document.activeElement !== pick) pick.value = item ? item.name : "";
  name.value = draft?.name ?? item?.name ?? "";
  name.disabled = builtin;
  const artist = $("#default-artist"), negative = $("#default-negative");
  artist.readOnly = builtin; negative.readOnly = builtin;
  artist.value = draft?.artist_prompt ?? item?.artist_prompt ?? "";
  negative.value = draft?.negative_prompt ?? item?.negative_prompt ?? "";
  const append = $("#default-append");
  append.disabled = busy || builtin;
  append.checked = draft?.append_quality ?? (item ? Boolean(item.append_quality) : true);
  $("#default-save").disabled = busy || builtin || !defaultDirty();
}
function renderDefaultChoices(text = "") {
  const list = $("#default-list"), needle = text.trim().toLocaleLowerCase();
  const rows = (loaded ? data.presets : defaultChoices.items)
    .filter(item => item.default_only && inModel(item, filter) && (!needle || item.name.toLocaleLowerCase().includes(needle)))
    .slice(0, 30);
  const builtin = { id:builtinId(filter), name:t("builtinPreset") };
  const showBuiltin = !needle || builtin.name.toLocaleLowerCase().includes(needle);
  list.replaceChildren(
    ...(rows.length || showBuiltin ? [] : [node("div", { class:"combo-empty", text: needle ? t("noMatch") : t("noDefaultPresets") })]),
    node("button", { type:"button", class:"combo-option", data:{ defaultNone:"1" }, text:t("none") }),
    ...(showBuiltin ? [node("button", { type:"button", class:"combo-option", data:{ defaultPick:builtin.id }, title:qualityTags(filter) }, [
      node("span", { text:builtin.name }),
      ...(data.defaults[filter] === builtin.id ? [icon("check")] : []),
    ])] : []),
    ...rows.map(item => node("button", { type:"button", class:"combo-option", data:{ defaultPick:item.id }, title:item.artist_prompt ?? "" }, [
      node("span", { text:item.name }),
      ...(data.defaults[filter] === item.id ? [icon("check")] : []),
    ])),
  );
  list.hidden = false;
  icons($("#default-list"));
}
// The sidebar is built once per locale; after that a category change or a
// search keystroke only patches the count text and the aria-current marker. The
// old implementation rebuilt ten buttons (and repainted ten icons) every time
// the query changed, which was the third most expensive thing a keystroke did.
const CATEGORY_ICONS = { all:"layers", style:"images", unclassified:"folder", character:"user-round", clothing:"shirt", scene:"mountain", action:"person-standing", item:"box" };
let categoryButtons = null, categoryLocale = "", categoryCountKey = "", categoryTally = null;
function buildCategories() {
  categoryLocale = locale;
  categoryButtons = ["all", "style", ...CATEGORIES].map(name => {
    const count = node("span", { class:"category-count", text:"0" });
    const element = node("button", { type:"button", "aria-current":"false", data:{ category:name } }, [
      icon(CATEGORY_ICONS[name]), node("span", { text:t(name) }), count,
    ]);
    return { name, element, count };
  });
  $("#categories").replaceChildren(...categoryButtons.map(entry => entry.element));
  const target = $("#bulk-category").value;
  $("#bulk-category").replaceChildren(...CATEGORIES.map(name => node("option", { value:name, text:t(name) })));
  if (CATEGORIES.includes(target)) $("#bulk-category").value = target;
  icons($("#categories"));
}
// Counts are taken over the model pool (not over the visible rows), so they only
// change when the model, the query or the favourites toggle change. Memoising
// them keeps the 28k tally out of the plain category-switch path.
function categoryCounts() {
  if (fast) return fast.counts ?? null;
  const key = `${dataEpoch}:${filter}:${query}:${favoritesOnly ? 1 : 0}`;
  if (key === categoryCountKey) return categoryTally;
  const tally = {};
  for (const item of modelEntries()) {
    tally.all = (tally.all ?? 0) + 1;
    tally[item.category] = (tally[item.category] ?? 0) + 1;
  }
  categoryCountKey = key;
  categoryTally = tally;
  return tally;
}
function renderCategories() {
  if (!categoryButtons || categoryLocale !== locale) buildCategories();
  const counts = categoryCounts();
  for (const { name, element, count } of categoryButtons) {
    setText(count, String(counts ? (counts[name] ?? 0) : 0));
    setAttr(element, "aria-current", String(category === name));
  }
}
function selectionCheckbox(item) {
  return node("input", { type:"checkbox", checked:selected.has(item.id), "aria-label":`${t("selection")} ${item.name}`, data:{ select:item.id } });
}
// Children whose state changes when a cached node is reused. Built once with the
// node, they turn a warm page render into one WeakMap lookup per card instead of
// six selector queries (60 cards x 6 = 360 document walks per render at 28k).
const refs = new WeakMap();
function row(item) {
  const box = selectionCheckbox(item), subtitle = node("span", { class:"row-subtitle" });
  const hasImage = previews().has(item.id);
  const thumb = node("button", {
    type:"button", class:`row-thumb${hasImage ? "" : " empty"}`, tabindex:hasImage ? "0" : "-1",
    "aria-label":hasImage ? `${t("zoom")} ${item.name}` : t("noImage"),
    title:hasImage ? t("zoom") : t("noImage"),
    ...(hasImage ? { data:{ action:"zoom", id:item.id } } : {}),
  });
  let image = null;
  if (hasImage) {
    image = lazyImage(`${API}/presets/${encodeURIComponent(item.id)}/thumbnail?v=${stamp}`, { alt:item.name });
    thumb.append(image);
  }
  const article = node("article", { class:`preset-row${selected.has(item.id) ? " selected" : ""}`, data:{ id:item.id } }, [
    box,
    thumb,
    node("button", { type:"button", class:"name-button", data:{ action:"edit", id:item.id } }, [
      node("span", {}, [node("strong", { text:item.name }), subtitle]),
    ]),
    node("code", { class:"row-prompt", text:item.prompt ?? item.artist_prompt, title:item.prompt ?? item.artist_prompt }),
    node("div", { class:"row-actions" }, [button("copy", "clipboard", item.id), button("edit", "pencil", item.id), button("duplicate", "copy", item.id), ...(item.shared ? [] : [button("copyTo", "arrow-right-left", item.id)]), button("delete", "trash-2", item.id, true)]),
  ]);
  refs.set(article, { box, subtitle, image });
  return article;
}
const thumbnails = createThumbnailQueue();
function lazyImage(src, attrs) {
  const image = node("img", { ...attrs, decoding:"async", fetchpriority:"low" });
  image.dataset.src = src;
  return image;
}
function watchImages(tab, nodes) {
  if (activeTab !== tab || (tab === "presets" && recipeView)) return;
  thumbnails.watch(document.hidden ? [] : nodes.map(element => refs.get(element)?.image).filter(Boolean));
}
function card(item) {
  const hasImage = previews().has(item.id);
  const media = node(hasImage ? "button" : "div", { class:"card-media", ...(hasImage ? { type:"button", title:t("zoom"), "aria-label":`${t("zoom")} ${item.name}`, data:{ action:"zoom", id:item.id } } : {}) });
  let image = null;
  if (hasImage) {
    image = lazyImage(`${API}/presets/${encodeURIComponent(item.id)}/thumbnail?v=${stamp}`, { alt:item.name });
    image.addEventListener("error", () => {
      if (image.hasAttribute("src")) media.replaceChildren(node("span", { class:"missing-image", text:t("noImage") }));
    });
    media.append(image);
  } else media.append(node("span", { class:"missing-image" }, [icon("image"), document.createTextNode(t("noImage"))]));
  const box = selectionCheckbox(item), favorite = button("favorite", item.favorite ? "star" : "star", item.id);
  const badge = node("span", { class:"default-label", hidden:data.defaults[filter] !== item.id, text:t("default") });
  const article = node("article", { class:"style-card", data:{ id:item.id } }, [
    media,
    node("div", { class:"card-body" }, [
      node("div", { class:"card-top" }, [box, node("h3", { text:item.name }), favorite]),
      node("span", { class:"model-label", text:t(item.category) + " · " + (item.shared ? t("bothModels") : t(item.model)) }),
      badge,
      node("p", { class:"prompt-summary", text:item.prompt ?? item.artist_prompt, title:item.prompt ?? item.artist_prompt }),
      node("div", { class:"card-footer" }, [button("copy", "clipboard", item.id), button("edit", "pencil", item.id), button("duplicate", "copy", item.id), ...(item.shared ? [] : [button("copyTo", "arrow-right-left", item.id)]), button("delete", "trash-2", item.id, true)]),
    ]),
  ]);
  refs.set(article, { box, badge, favorite, image });
  return article;
}
// Re-applied to every node inserted into #list, so cached cards can be reused
// without rebuilding: selection, default badge and favorite state stay correct
// even when the page was built under a different filter or default preset.
// Every write is guarded, so a re-used page touches no style or layout.
function applyCardState(element, item) {
  const on = selected.has(item.id);
  if (element.classList.contains("selected") !== on) element.classList.toggle("selected", on);
  const state = refs.get(element);
  if (!state) return;
  if (state.box && state.box.checked !== on) state.box.checked = on;
  const isDefault = data.defaults[filter] === item.id;
  if (state.badge && state.badge.hidden !== !isDefault) state.badge.hidden = !isDefault;
  if (state.subtitle) {
    const label = t(item.category) + (isDefault ? ` · ${t("default")}` : "");
    if (state.subtitleText !== label) { state.subtitle.textContent = label; state.subtitleText = label; }
  }
  if (state.favorite) {
    const starred = Boolean(item.favorite);
    if (state.favorite.classList.contains("favorited") !== starred) state.favorite.classList.toggle("favorited", starred);
    const pressed = String(starred);
    if (state.favorite.getAttribute("aria-pressed") !== pressed) state.favorite.setAttribute("aria-pressed", pressed);
  }
}
// Toolbar toggles never change identity, so resolving them once keeps the render
// pass from re-querying the document for four buttons on every keystroke.
const filterButtons = [...document.querySelectorAll("[data-filter]")];
const layoutButtons = [...document.querySelectorAll("[data-layout]")];
const pageCount = () => fast ? Math.max(1, Math.ceil(fast.total / PAGE)) : Math.max(1, Math.ceil(visible().length / PAGE));
// The pager is written from one place: the page number it shows, its input and
// the four controls around it. `forceValue` repaints the input after a jump even
// while it holds focus, so a clamped entry visibly snaps back.
function syncPager(pages = pageCount(), forceValue = false) {
  const total = Math.max(1, pages);
  setText($("#page-total"), `/ ${total}`);
  const input = $("#page-input");
  if (input) {
    const value = String(Math.min(page, total));
    if ((forceValue || document.activeElement !== input) && input.value !== value) input.value = value;
    setAttr(input, "max", String(total));
    setDisabled(input, busy || total <= 1);
  }
  setHidden($("#pager"), total <= 1);
  setDisabled($("#page-prev"), busy || page <= 1);
  setDisabled($("#page-next"), busy || page >= total);
}
// A render that would put the exact same nodes back in the exact same order is a
// no-op for the DOM. Skipping that swap keeps keyboard focus where it was and
// keeps the lazy-image observer attached instead of re-arming 60 images.
function sameNodes(list, nodes) {
  if (list.childElementCount !== nodes.length) return false;
  for (let index = 0; index < nodes.length; index += 1) if (list.children[index] !== nodes[index]) return false;
  return true;
}
function renderLibrary() {
  const rows = fast ? fast.items : visible(), gallery = layout === "gallery";
  const pages = pageCount();
  if (page > pages) page = pages;
  const slice = fast ? rows : rows.slice((page - 1) * PAGE, page * PAGE);
  // One pass builds/reuses the nodes off-DOM, then a single replaceChildren()
  // swaps the page in. Re-visited pages reuse their articles, so a flip neither
  // creates elements nor re-requests a single thumbnail.
  const cache = gallery ? cardCache : rowCache;
  const nodes = new Array(slice.length);
  let created = 0;
  for (let index = 0; index < slice.length; index += 1) {
    const item = slice[index];
    let element = cache.get(item.id);
    if (element === undefined) { element = gallery ? card(item) : row(item); cache.set(item.id, element); created += 1; }
    applyCardState(element, item);
    nodes[index] = element;
  }
  trimCache(cache);
  setText($("#model-label"), t(filter)); setText($("#category-title"), t(category));
  const list = $("#list");
  list.classList.toggle("gallery", gallery);
  if (!sameNodes(list, nodes)) {
    list.replaceChildren(...nodes);
    // Nodes created while a request is already running are disabled here: the
    // busy sweep only runs when the state flips, so it cannot reach them.
    if (busy) for (const element of nodes) for (const control of element.querySelectorAll("button, input")) control.disabled = true;
  }
  watchImages("presets", nodes);
  if (created) icons(list);
  syncPager(pages);
  setHidden($("#empty"), rows.length > 0 || !(fast || loaded));
  setText($("#empty-label"), t(query ? "noMatch" : "empty"));
  const bulk = $("#bulk-bar");
  bulk.classList.toggle("idle", !selected.size);
  setText($("#selection-count"), `${t("selection")} ${selected.size}`);
  // With nothing selected the "all visible" box is simply unchecked, so the
  // some-check is skipped instead of scanning 28k rows to find out.
  const all = $("#select-visible");
  const every = rows.length > 0 && rows.every(item => selected.has(item.id));
  if (all.checked !== every) all.checked = every;
  const some = !every && selected.size > 0 && rows.some(item => selected.has(item.id));
  if (all.indeterminate !== some) all.indeterminate = some;
  setText($("#count"), fast ? `${fast.total} ${t("total")}` : `${rows.length} / ${modelEntries().length} ${t("total")}`);
  for (const element of filterButtons) setAttr(element, "aria-pressed", String(element.dataset.filter === filter));
  for (const element of layoutButtons) setAttr(element, "aria-pressed", String(element.dataset.layout === layout));
  renderCategories(); renderDefaultsPanel();
}
// The static chrome (toolbar, pager, sidebar headers) is painted once; every
// later render scopes its icon pass to the subtree it just rebuilt instead of
// walking the whole document.
let chromePainted = false;
function render() {
  if (activeTab === "presets" && recipeView) { recipeController.render(); backupController.render(); }
  else if (view === "gallery") renderGalleryView(); else renderLibrary();
  refreshText();
  if (!chromePainted) { chromePainted = true; icons(); }
  setBusy(busy); renderBatch();
  if (activeTab === "assets") assetController.render();
  if (activeTab === "overview") renderOverview();
  else if (activeTab === "tasks") loadTasks();
}
// The list nodes already hold every child reference, so a default-preset change
// re-applies state per cached node instead of scanning the DOM and then scanning
// the row list once per node.
function syncDefaultMarks() {
  const rows = fast ? fast.items : visible();
  const byId = new Map(rows.map(entry => [entry.id, entry]));
  for (const element of $("#list").children) {
    const item = byId.get(element.dataset.id);
    if (item) applyCardState(element, item);
  }
}
function syncSelection() {
  const rows = fast ? fast.items : visible();
  const count = selected.size;
  $("#bulk-bar").classList.toggle("idle", !count);
  setText($("#selection-count"), `${t("selection")} ${count}`);
  const all = $("#select-visible");
  const every = rows.length > 0 && rows.every(item => selected.has(item.id));
  if (all.checked !== every) all.checked = every;
  const some = !every && count > 0 && rows.some(item => selected.has(item.id));
  if (all.indeterminate !== some) all.indeterminate = some;
  setDisabled($("#bulk-delete"), busy || !count);
  setDisabled($("#bulk-export"), busy || !count);
  setDisabled($("#bulk-category"), busy || [...selected.values()].includes("presets"));
  setDisabled($("#bulk-move"), $("#bulk-category").disabled || !count);
  const index = count === 1 ? rows.findIndex(item => selected.has(item.id)) : -1;
  setDisabled($("#move-up"), busy || index <= 0);
  setDisabled($("#move-down"), busy || index < 0 || index >= rows.length - 1);
  for (const element of $("#list").children) {
    const on = selected.has(element.dataset.id);
    element.classList.toggle("selected", on);
    const box = refs.get(element)?.box;
    if (box && box.checked !== on) box.checked = on;
  }
}
function goToPage(target) {
  if (busy) { syncPager(); return false; }
  const pages = pageCount();
  const next = Math.min(Math.max(1, Math.trunc(target)), pages);
  if (next === page) { syncPager(pages, true); return true; }
  page = next;
  const settle = () => { if (page === next) render(); prefetchSoon(); };
  if (fast) loadPage(next).then(settle).catch(exc => { if (exc.name !== "AbortError") error(exc.message); });
  else if (loaded) renderLibrary();
  else refresh();
  $("#list").scrollIntoView({ block: "start" });
  syncPager(pages, true);
  return true;
}
const flip = delta => goToPage(page + delta);
// A typed page number is clamped to the real range; anything unreadable puts the
// number already on screen back into the field instead of navigating.
function jumpToPage() {
  const pages = pageCount();
  const { page: target } = pageTarget($("#page-input").value, pages, page);
  $("#page-input").value = String(target);
  if (target === page || !goToPage(target)) syncPager(pages, true);
}
$("#page-prev").onclick = () => flip(-1);
$("#page-next").onclick = () => flip(1);
const pageInput = $("#page-input");
pageInput.addEventListener("keydown", event => {
  if (event.key === "Enter") { event.preventDefault(); jumpToPage(); }
  else if (event.key === "Escape") { event.stopPropagation(); pageInput.value = String(page); pageInput.blur(); }
});
// `change` catches a number that was typed and then left with a click, so the
// field never keeps a value the list is not showing.
pageInput.addEventListener("change", jumpToPage);
pageInput.addEventListener("focus", () => pageInput.select());
// Hovering or focusing the pager is a strong signal of intent: fetch that page
// before the click lands. The click then finds it in pageCache.
for (const type of ["pointerenter", "focusin", "mousedown"]) {
  $("#page-next").addEventListener(type, () => prefetchPage(page + 1), { passive:true });
  $("#page-prev").addEventListener(type, () => prefetchPage(page - 1), { passive:true });
}
// Scrolling toward the end of the list warms the next page without waiting for
// the pager, so the preview thumbnails are the only thing left to arrive.
{
  const scroller = $(".library-content");
  let scrollFrame = 0;
  scroller.addEventListener("scroll", () => {
    if (scrollFrame || view !== "presets") return;
    scrollFrame = requestAnimationFrame(() => {
      scrollFrame = 0;
      if (loaded || busy) return;
      if (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 700) prefetchPage(page + 1);
    });
  }, { passive:true });
}

function galleryRows() {
  // The preset tab owns its own model switch, favourites and search; the
  // gallery keeps only its own two segments and model picker.
  return filterGallery(gallery.items, {
    mode:galleryMode, model:galleryModelValue, query:"",
  });
}
function galleryCard(item) {
  const image = lazyImage(`${API}/gallery/${encodeURIComponent(item.id)}/thumbnail?v=${stamp}`, { alt:item.prompt });
  const mark = node("span", { class:"pick-mark", hidden:true }, [icon("check-square")]);
  const box = node("input", { type:"checkbox", "aria-label":`${t("pick")} ${item.prompt}`, data:{ pick:item.id } });
  // The star is its own fixed-size button on top of the image: the prompt text
  // can never squeeze it, and toggling only flips a class instead of touching
  // the icon node, which is what made the old in-title star look broken.
  const favorite = node("button", {
    type:"button",
    class:"gallery-favorite",
    title:t("galleryFavorite"),
    "aria-label":`${t("galleryFavorite")} ${item.prompt}`,
    "aria-pressed":"false",
    data:{ action:"gallery-favorite", id:item.id },
  }, [icon("star")]);
  const summary = [t("gallerySteps"), item.steps, "CFG", item.scale, item.sampler].filter(value => value !== undefined && value !== null && value !== "");
  const card = node("article", { class:"gallery-card", data:{ id:item.id, action:"gallery-zoom" } }, [
    node("div", { class:"gallery-media" }, [
      node("button", { type:"button", class:"gallery-zoom", title:t("zoom"), "aria-label":`${t("zoom")} ${item.prompt}`, data:{ action:"gallery-zoom", id:item.id } }, [image, mark]),
      favorite,
    ]),
    node("div", { class:"gallery-meta" }, [
      node("label", { class:"gallery-pick" }, [box, node("span", { text:t("pick") })]),
      node("div", { class:"gallery-title" }, [node("strong", { text:item.prompt, title:item.prompt })]),
      node("div", { class:"gallery-actions" }, [
        node("button", { type:"button", class:"gallery-ref", title:"当参考（复制一句可以直接粘到聊天里的话）",
          "aria-label":`当参考 ${item.prompt}`, data:{ action:"gallery-reference", id:item.id } }, [icon("sparkles"), node("span", { text:"当参考" })]),
        node("button", {
          type:"button", class:"gallery-ref", title:"发送到重画：只准备一句用编号重画的话，不会自动生成",
          "aria-label":`发送到重画 ${item.prompt}`, data:{ action:"gallery-reroll", id:item.id },
        }, [icon("rotate-cw"), node("span", { text:"发送到重画" })]),
        node("button", {
          type:"button", class:"gallery-ref", title:"发送到精准参考：只准备一句当精准参考的话，不会自动生成",
          "aria-label":`发送到精准参考 ${item.prompt}`, data:{ action:"gallery-precise", id:item.id },
        }, [icon("layers"), node("span", { text:"发送到精准参考" })]),
        node("button", {
          type:"button", class:"gallery-ref", title:"画蒙版：只保存素材并准备话术，不会自动出图",
          "aria-label":`画蒙版 ${item.prompt}`, data:{ action:"gallery-mask", id:item.id },
        }, [node("span", { text:"画蒙版" })]),
        node("button", { type:"button", class:"gallery-ref", title:t("picturePrepare"), data:{ action:"gallery-parameters", id:item.id } }, [icon("clipboard"), node("span", { text:t("picturePrepare") })]),
        node("button", { type:"button", class:"gallery-ref", title:t("assetNew"), data:{ action:"gallery-asset", id:item.id } }, [icon("image-plus"), node("span", { text:t("assets") })]),
        node("button", { type:"button", class:"gallery-ref", title:"调整参考方式",
          "aria-label":"调整参考方式", data:{ action:"gallery-reference-edit", id:item.id } }, [icon("sliders-horizontal")]),
      ]),
      node("small", { text:`${t("galleryModel")}: ${galleryModelName(item.model)}`, title:String(item.model || "") }),
      node("small", { text:`${t("gallerySize")}: ${item.width}x${item.height}` }),
      summary.length ? node("small", { class:"gallery-params", text:summary.join(" · "), title:summary.join(" · ") }) : "",
      item.seed ? node("small", { text:`${t("gallerySeed")}: ${item.seed}` }) : "",
      node("small", { text:`${t("galleryTime")}: ${new Date(item.created * 1000).toLocaleString()}` }),
    ]),
  ]);
  refs.set(card, { box, mark, favorite, image });
  return card;
}
function applyGalleryState(card, item) {
  const on = picked.has(item.id);
  if (card.classList.contains("picked") !== on) card.classList.toggle("picked", on);
  const state = refs.get(card);
  if (!state) return;
  if (state.box && state.box.checked !== on) state.box.checked = on;
  if (state.mark && state.mark.hidden !== !on) state.mark.hidden = !on;
  if (state.favorite) {
    const starred = Boolean(item.favorite);
    if (state.favorite.classList.contains("favorited") !== starred) state.favorite.classList.toggle("favorited", starred);
    const pressed = String(starred);
    if (state.favorite.getAttribute("aria-pressed") !== pressed) state.favorite.setAttribute("aria-pressed", pressed);
  }
}
function syncGalleryFilters() {
  const models = galleryModels(gallery.items);
  const wrap = $("#gallery-model-wrap"), list = $("#gallery-model-list");
  // A page flip can remove the model the picker was on; falling back to "all"
  // is better than showing an empty grid.
  if (!models.includes(galleryModelValue)) galleryModelValue = "";
  if (models.length > 1) {
    const options = ["", ...models];
    const key = `${locale}\n${options.join("\n")}`;
    if (list.dataset.models !== key) {
      list.replaceChildren(...options.map(value => node("button", {
        type:"button", role:"option", class:"model-menu-item", value:value || "all",
        "aria-selected":"false",
      }, [node("span", { text:value || t("galleryAllModels") })])));
      list.dataset.models = key;
    }
    for (const item of list.children) {
      const value = item.getAttribute("value") === "all" ? "" : item.getAttribute("value");
      item.setAttribute("aria-selected", String(value === galleryModelValue));
    }
    setText($("#gallery-model-label"), galleryModelValue || t("galleryAllModels"));
    setHidden(wrap, false);
  } else {
    setHidden(wrap, true);
    closeModelMenu();
  }
  for (const button of $("#gallery-filter-segments").children) {
    setAttr(button, "aria-pressed", String(button.dataset.galleryMode === galleryMode));
  }
}
function openModelMenu() {
  setHidden($("#gallery-model-list"), false);
  setAttr($("#gallery-model"), "aria-expanded", "true");
}
function closeModelMenu() {
  setHidden($("#gallery-model-list"), true);
  setAttr($("#gallery-model"), "aria-expanded", "false");
}
function pickModel(value) {
  galleryModelValue = value;
  closeModelMenu();
  if (view === "gallery") renderGalleryView();
}
function renderGalleryView() {
  setHidden($("#library-view"), true);
  setHidden($("#gallery-view"), false);
  const rows = galleryRows(), nodes = new Array(rows.length);
  let created = 0;
  for (let index = 0; index < rows.length; index += 1) {
    const item = rows[index];
    let card = galleryCache.get(item.id);
    if (card === undefined) { card = galleryCard(item); galleryCache.set(item.id, card); created += 1; }
    applyGalleryState(card, item);
    nodes[index] = card;
  }
  trimCache(galleryCache);
  syncGalleryFilters();
  const count = `${rows.length} / ${gallery.total} ${t("totalImages")}`;
  setText($("#gallery-head-note"), `生成的图片留档，收藏的不会被清理 · ${count}`);
  syncGalleryPager();
  const list = $("#gallery-list");
  if (!sameNodes(list, nodes)) list.replaceChildren(...nodes);
  watchImages("gallery", nodes);
  setHidden($("#gallery-empty"), rows.length > 0);
  setText($("#gallery-empty p"), t(galleryMode === "all" && !galleryModelValue && !galleryFiltersActive(galleryController.filters()) ? "galleryEmpty" : "galleryNoMatch"));
  if (created) icons(list);
}
// The gallery pages exactly like the preset list: an editable page number in
// front of the total, sixty cards per page.
function syncGalleryPager() {
  const total = galleryPages();
  const input = $("#gallery-input");
  setText($("#gallery-total"), `/ ${total}`);
  const shown = String(Math.min(galleryPage, total));
  if (document.activeElement !== input && input.value !== shown) input.value = shown;
  setDisabled(input, busy || Boolean(galleryRequest) || total <= 1);
  setHidden($("#gallery-pager"), total <= 1);
  setDisabled($("#gallery-prev"), busy || Boolean(galleryRequest) || galleryPage <= 1);
  setDisabled($("#gallery-next"), busy || Boolean(galleryRequest) || galleryPage >= total);
}
async function goToGalleryPage(target) {
  const pages = galleryPages();
  const next = Math.max(1, Math.min(Math.round(target) || 1, pages));
  if (next === galleryPage || busy || galleryRequest) { syncGalleryPager(); return; }
  error();
  try { await loadGallery(next); }
  catch (_) { /* 图库控制器已在专属状态显示失败，原页面与选择不变。 */ }
}
function syncPicks() {
  for (const card of $("#gallery-list").children) {
    const on = picked.has(card.dataset.id);
    if (card.classList.contains("picked") !== on) card.classList.toggle("picked", on);
    const state = refs.get(card);
    if (state?.box && state.box.checked !== on) state.box.checked = on;
    if (state?.mark && state.mark.hidden !== !on) state.mark.hidden = !on;
  }
  renderBatch();
}
function renderBatch() {
  const count = view === "gallery" ? picked.size : selected.size;
  setHidden($("#batch-bar"), view !== "gallery" || !picked.size);
  setText($("#batch-count"), `${t("selection")} ${count}`);
  const blocked = busy || Boolean(galleryRequest);
  setDisabled($("#batch-export"), blocked || !count);
  setDisabled($("#batch-delete"), blocked || !count);
  setDisabled($("#batch-all"), blocked);
  setDisabled($("#batch-compare"), blocked || count < 2 || count > 4);
  comparisonController.sync();
}
const pickInput = $("#default-pick"), pickList = $("#default-list");
async function showDefaultChoices(text = "") {
  if (busy) return;
  if (!loaded && defaultChoices.revision !== data.revision) {
    pickList.hidden = true;
    if (!defaultChoicesRequest) {
      defaultChoicesRequest = request("/presets/defaults").then(result => {
        defaultChoices = result;
      }).finally(() => { defaultChoicesRequest = null; });
    }
    try { await defaultChoicesRequest; }
    catch (exc) { error(exc.message); return; }
  }
  if (document.activeElement === pickInput && !busy) renderDefaultChoices(text);
}
pickInput.onfocus = () => showDefaultChoices();
pickInput.oninput = () => showDefaultChoices(pickInput.value);
pickInput.onblur = () => setTimeout(() => {
  if (document.activeElement === pickInput) return;
  pickInput.value = defaultEntry()?.name ?? "";
  pickList.hidden = true;
}, 160);
pickList.addEventListener("mousedown", async event => {
  const control = event.target.closest("[data-default-pick], [data-default-none]");
  if (!control || busy) return;
  event.preventDefault();
  const model = filter, id = control.dataset.defaultPick ?? "";
  pickList.hidden = true;
  pickInput.blur();
  setBusy(true); error();
  try {
    const saved = await request("/presets/defaults", {
      method:"PUT", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ model, id }),
    });
    data.defaults = { ...data.defaults, [model]:id };
    data.revision = saved.revision;
    defaultDrafts.clear(model);
    invalidateAll();
  } catch (exc) { error(exc.message); }
  finally { busy = false; render(); }
});
const defaultDrafts = createDefaultDrafts();
const pageOwnership = createPageOwnership();
function defaultEdited() {
  defaultDrafts.edit(filter, defaultEntry(), { name:$("#default-name").value, artist_prompt:$("#default-artist").value,
    negative_prompt:$("#default-negative").value, append_quality:$("#default-append").checked });
  $("#default-save").disabled = busy || !(loaded || fast) || !defaultDirty();
}
$("#default-name").addEventListener("input", defaultEdited);
$("#default-artist").addEventListener("input", defaultEdited);
$("#default-negative").addEventListener("input", defaultEdited);
$("#default-append").addEventListener("change", defaultEdited);
$("#default-save").onclick = async () => {
  if (busy || !(loaded || fast)) return;
  const current = defaultEntry(), draft = defaultDrafts.get(filter), model = draft?.model ?? filter;
  const identity = draft ? draft.id : current?.id;
  const name = $("#default-name").value.trim();
  const artist = $("#default-artist").value;
  const negative = $("#default-negative").value;
  const append = $("#default-append").checked;
  const status = $("#default-status");
  if (!name) { status.textContent = t("defaultNameRequired"); return; }
  if (!boundedText(name, 120) || !boundedText(artist, 16000) || !boundedText(negative, 16000)) { status.textContent = t("invalid_prompt"); return; }
  const clash = (loaded ? data.presets : fast?.items ?? []).some(item => item.id !== identity && item.name === name && (item.model === model || item.shared));
  if (clash) { status.textContent = t("duplicateName"); return; }
  const entry = { id:identity ?? freshId(), name, model,
    artist_prompt:artist, negative_prompt:negative.trim() ? negative : null, append_quality:append };
  setBusy(true);
  try {
    const saved = await request("/presets/default", {
      method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(entry),
    });
    const value = { shared:false, default_only:true, favorite:false,
      preview_prompt:"a tree by the river, illustration", preview_size:"832x1216", description:"", ...current, ...entry };
    if (loaded) {
      if (current) data.presets = data.presets.map(item => item.id === entry.id ? { ...item, ...value } : item);
      else data.presets.unshift(value);
    } else {
      // Page mode keeps the edited default beside the page rows; the list
      // never renders default-only presets, so they stay out of fast.items.
      const rows = fast?.default_items ?? [];
      const items = current ? rows.map(item => item.id === entry.id ? { ...item, ...value } : item)
        : [value, ...rows];
      fast = { ...fast, default_items: items };
    }
    data.defaults[model] = entry.id;
    data.revision = saved.revision;
    defaultDrafts.clear(model);
    invalidateAll();
    renderDefaultsPanel(); syncDefaultMarks();
    status.textContent = t("defaultSaved");
  } catch (exc) { status.textContent = exc.message; }
  finally { setBusy(false); }
};
$("#default-delete").onclick = async () => {
  const item = defaultEntry();
  if (busy || !item || !await confirm(t("deleteDefault"), t("deleteDefaultMessage"))) return;
  setBusy(true);
  try {
    const saved = await request(`/presets/default/${encodeURIComponent(item.id)}`, { method:"DELETE" });
    if (loaded) data.presets = data.presets.filter(entry => entry.id !== item.id);
    else if (fast) fast = { ...fast, default_items: (fast.default_items ?? []).filter(entry => entry.id !== item.id) };
    if (data.defaults[filter] === item.id) data.defaults[filter] = "";
    defaultDrafts.clear(filter);
    data.revision = saved.revision;
    invalidateAll();
    render();
  } catch (exc) { error(exc.message); }
  finally { setBusy(false); }
};
function formField(key, control, label = t(key), hint = "") {
  const box = node("div", { class:"field-control" }, [control]);
  if (control.tagName === "TEXTAREA") {
    const length = node("span", { class:"field-length", text:`${textLength(control.value)} / 16000` });
    control.addEventListener("input", () => { length.textContent = `${textLength(control.value)} / 16000`; }); box.append(length);
  }
  const field = node("div", { class:"field-row" }, [
    node("label", { class:"field-name", htmlFor:control.id }, [document.createTextNode(label), node("span", { class:"field-key", text:`(${key})` })]), box,
  ]);
  // Text boxes need the whole row; the rest share the settings grid columns.
  if (control.tagName === "TEXTAREA") field.classList.add("field-wide");
  if (hint) {
    const id = `${control.id}-hint`;
    control.setAttribute("aria-describedby", id);
    field.append(node("p", { id, class:"field-hint", text:hint }));
  }
  return field;
}
function editorError(message = "") { $("#editor-error").textContent = message; $("#editor-error").hidden = !message; }
async function openEditor(item = null, duplicate = false, targetModel = null) {
  if (busy) return;
  if (item && (duplicate || !loaded)) {
    try {
      const path = `/presets/${encodeURIComponent(item.id)}`;
      const found = await request(duplicate
        ? `${path}/copy-draft${targetModel ? `?model=${encodeURIComponent(targetModel)}` : ""}`
        : path);
      if (busy || $("#editor-dialog").open) return;
      item = { ...found.item, kind:found.kind };
    } catch (exc) { error(exc.message); return; }
  }
  const kind = item?.kind ?? (category === "style" || category === "all" ? "presets" : "fragments");
  const value = item ? structuredClone(item) : kind === "fragments"
    ? { name:"", model:filter, category:CATEGORIES.includes(category) ? category : "unclassified", prompt:"", description:"", favorite:false, shared:false }
    : { name:"", model:filter, artist_prompt:"", negative_prompt:null, preview_prompt:"a tree by the river, illustration", preview_size:"832x1216", description:"", favorite:false, shared:false };
  delete value.kind;
  if (kind === "presets") delete value.category;
  if (!item || duplicate) value.id = freshId();
  editor = { kind, original:item && !duplicate ? item.id : null, value, baseline:"", pendingFile:null, pendingUrl:null };
  const keys = kind === "fragments" ? ["name", "model", "shared", "category", "prompt", "description"] : ["name", "model", "shared", "artist_prompt", "negative_prompt", "description"];
  $("#editor-fields").replaceChildren(...keys.map(key => {
    let control;
    if (key === "shared") control = node("input", { type:"checkbox", checked:!!value[key] });
    else if (key === "category" || key === "model") {
      control = node("select", {}, (key === "category" ? CATEGORIES : ["nai4", "nai5"]).map(value => node("option", { value, text:t(value) })));
      control.value = value[key];
    } else control = node(["prompt", "artist_prompt", "negative_prompt", "preview_prompt"].includes(key) ? "textarea" : "input",
      { value:value[key] ?? "", maxLength:key === "name" ? 240 : 32000, ...(key === "name" ? { required:true } : {}) });
    control.id = `edit-${key}`; control.dataset.key = key;
    const field = key === "shared" ? formField(key, control, t("shared"), t("sharedHint")) : formField(key, control);
    // The two prompt fields get a chip view over the same textarea; the
    // textarea stays the source of truth so the save path is untouched.
    if (kind === "presets" && (key === "artist_prompt" || key === "negative_prompt")) attachTagEditor(field, control);
    if (key === "negative_prompt") {
      const inherit = node("input", { type:"checkbox", checked:value[key] === null, id:"edit-inherit" });
      control.disabled = inherit.checked; syncTagLock(control);
      inherit.addEventListener("change", () => { control.disabled = inherit.checked; syncTagLock(control); });
      field.querySelector(".field-control").prepend(node("label", { class:"negative-mode" }, [inherit, document.createTextNode(t("inherit"))]));
    }
    return field;
  }));
  if (kind === "fragments") {
    try { editor.fragment = createFragmentEditor({ container:$("#editor-fields"), item:value, node, t, isBusy:() => busy }); }
    catch (exc) { error(t("invalid_" + exc.message)); editor = null; return; }
  }
  $("#editor-title").textContent = t(editor.original ? "edit" : "new");
  $("#editor-preview").hidden = false;
  const hasPreview = !duplicate && previews().has(value.id);
  $("#editor-image").hidden = !hasPreview;
  if (hasPreview) $("#editor-image").src = `${API}/presets/${encodeURIComponent(value.id)}/thumbnail?v=${stamp}`;
  else $("#editor-image").removeAttribute("src");
  editor.baseline = editorValues(); editorError(); icons($("#editor-dialog")); $("#editor-dialog").showModal(); $("#edit-name").focus();
}
function editorValues() {
  return JSON.stringify([...$("#editor-fields").querySelectorAll("[data-key]")].map(element => [element.dataset.key, element.type === "checkbox" ? element.checked : element.value])
    .concat($("#edit-inherit") ? [["inherit", $("#edit-inherit").checked]] : [])
    .concat(editor?.fragment ? [["fragment", editor.fragment.snapshot()]] : []));
}
async function closeEditor() {
  const changed = editorValues() !== editor.baseline || Boolean(editor?.pendingFile);
  if (busy || (changed && !await confirm(t("discard"), t("editorDiscard")))) return;
  if (editor?.pendingUrl) URL.revokeObjectURL(editor.pendingUrl);
  $("#editor-dialog").close(); editor = null;
}
$("#editor-dialog").addEventListener("cancel", event => { event.preventDefault(); closeEditor(); });
$("#close-editor").onclick = closeEditor; $("#cancel-editor").onclick = closeEditor;
$("#editor-form").onsubmit = async event => {
  event.preventDefault(); if (busy || !editor) return;
  const current = editor, value = { ...current.value };
  try {
    $("#editor-fields").querySelectorAll("[data-key]").forEach(element => { value[element.dataset.key] = element.type === "checkbox" ? element.checked : element.value; });
    if (editor.fragment) Object.assign(value, editor.fragment.read());
    if ($("#edit-inherit")?.checked) value.negative_prompt = null;
    validateEntry(value, current.kind); value.name = value.name.trim();
    if (loaded && data[current.kind].some(item => item.id !== current.original && item.name.toLocaleLowerCase() === value.name.toLocaleLowerCase() && (item.model === value.model || item.shared || value.shared))) throw new Error("duplicateName");
  } catch (exc) { editorError(t(exc.message === "duplicateName" ? exc.message : `invalid_${exc.message}`)); return; }
  const pending = current.pendingFile;
  const saved = await patch([{ op:"upsert", kind:current.kind, item:{ ...value } }], () => {
    filter = value.model; category = current.kind === "presets" ? "style" : value.category; selected.clear(); page = 1;
    query = ""; $("#search").value = "";
    if (current.pendingUrl) URL.revokeObjectURL(current.pendingUrl);
    $("#editor-dialog").close(); editor = null;
  });
  if (!saved) { editorError($("#error").textContent || t("failed")); return; }
  if (pending) {
    try {
      await request(`/presets/${encodeURIComponent(value.id)}/preview`, { method:"POST", headers:{ "Content-Type":pending.type }, body:pending });
      if (fast) await loadPage();
      else if (!previews().has(value.id)) { data.preview_ids.push(value.id); previewSource = null; }
      stamp = Date.now(); bumpCache();
    } catch (exc) { error(exc.message); }
  }
  render();
};
async function confirm(title, message) {
  $("#confirm-title").textContent = title; $("#confirm-message").textContent = message;
  const dialog = $("#confirm-dialog"); dialog.returnValue = ""; dialog.showModal();
  return new Promise(resolve => dialog.addEventListener("close", () => resolve(dialog.returnValue === "ok"), { once:true }));
}
async function deleteItems(ids) {
  if (busy || !ids.length || !await confirm(`${t("delete")}: ${ids.length}`, t("deleteMessage"))) return;
  await patch([{ op:"delete", kind:"presets", ids }, { op:"delete", kind:"fragments", ids }], () => ids.forEach(id => selected.delete(id)));
}
function copyFallback(text) {
  const host = document.querySelector("dialog[open]") ?? document.body;
  const area = node("textarea", { value:text, readonly:true, style:"position:fixed;left:-9999px;top:0" });
  host.append(area);
  area.focus();
  area.select();
  area.setSelectionRange(0, area.value.length);
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
  area.remove();
  return ok;
}
async function copy(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      toast(t("copied"));
      return true;
    }
  } catch (_) { /* fall through to the legacy path */ }
  if (copyFallback(text)) { toast(t("copied")); return true; }
  window.prompt(t("copy"), text);
  return false;
}
// 图库单图的两个动作（以及详情弹窗里的同名按钮）只把一句话交给用户：宿主页面
// 有聊天输入框就填进去并聚焦，没有就复制到剪贴板。两条路都不会自动发送。
const CHAT_COMPOSER = "#chat-input, #chat-form textarea, #composer textarea, form[data-chat] textarea, "
  + "textarea[data-chat-input], textarea[data-role=chat]";
const chatComposer = () => pickChatComposer([...document.querySelectorAll(CHAT_COMPOSER)]);
async function sendSentence(text) {
  if (!text) return false;
  const composer = chatComposer();
  if (composer) {
    composer.value = text;
    // 宿主若用框架接管输入框，需要这条 input 事件才会同步过去。
    composer.dispatchEvent(new Event("input", { bubbles:true }));
    composer.focus();
    toast("话术已填进聊天框，检查一下再自己按发送");
    return true;
  }
  if (!await copy(text)) return false;
  // copy() 自己会弹「已复制」，这句补充用途，覆盖那一条。
  toast("话术已复制，粘贴给机器人就能用");
  return true;
}
$("#list").addEventListener("change", event => {
  const id = event.target.dataset.select; if (!id || busy) return;
  if (event.target.checked) {
    const item = find(id);
    if (item) selected.set(id, item.kind);
  } else selected.delete(id);
  syncSelection();
});
$("#list").addEventListener("click", async event => {
  const control = event.target.closest("[data-action]"); if (!control || busy) return;
  const action = control.dataset.action;
  const item = find(control.dataset.id); if (!item) return;
  if (action === "edit" || action === "duplicate") openEditor(item, action === "duplicate");
  if (action === "copyTo") openEditor(item, true, item.model === "nai4" ? "nai5" : "nai4");
  if (action === "favorite") {
    await patch([{ op:"favorite", kind:item.kind, id:item.id, favorite:!item.favorite }]);
  }
  if (action === "delete") await deleteItems([item.id]);
  if (action === "copy") await copy(item.prompt ?? item.artist_prompt);
  if (action === "zoom") {
    renderViewer({
      title: item.name,
      prompt: item.prompt ?? item.artist_prompt ?? "",
      negative: item.negative_prompt || "",
      facts: [["模型", item.model], ["分类", t(item.kind === "presets" ? "style" : item.category)],
              ["通用", item.shared ? t("bothModels") : ""]],
      favorite: item.favorite,
      onFavorite: async () => {
        if (busy) return;
        const next = !item.favorite;
        if (!await patch([{ op:"favorite", kind:item.kind, id:item.id, favorite:next }])) return;
        item.favorite = next;
        return next;
      },
      src: `${API}/presets/${encodeURIComponent(item.id)}/screen?v=${stamp}`,
      download: `${API}/presets/${encodeURIComponent(item.id)}/preview`,
      filename: `${item.name}.png`,
    });
  }
});
$("#close-image").onclick = () => $("#image-dialog").close();
$("#categories").onclick = event => { const control = event.target.closest("[data-category]"); if (control && !busy) { category = control.dataset.category; page = 1; refresh(); } };
// Arrow keys walk the page card by card and Home/End jump to the ends. Tabbing
// keeps its existing order; this only adds a shortcut on top of it.
$("#list").addEventListener("keydown", event => {
  if (event.metaKey || event.ctrlKey || event.altKey || event.isComposing) return;
  const key = event.key;
  if (key !== "ArrowDown" && key !== "ArrowUp" && key !== "Home" && key !== "End") return;
  const field = event.target.closest?.("input, textarea, select, [contenteditable]");
  if (field && field.type !== "checkbox") return;
  const items = [...$("#list").children].filter(element => element.dataset.id);
  if (!items.length) return;
  const current = items.findIndex(element => element.contains(document.activeElement));
  const step = key === "ArrowDown" ? 1 : key === "ArrowUp" ? -1 : 0;
  const index = key === "Home" ? 0 : key === "End" ? items.length - 1
    : current < 0 ? (step > 0 ? 0 : items.length - 1)
    : Math.min(Math.max(current + step, 0), items.length - 1);
  const control = items[index].querySelector('.card-media[data-action], .name-button, [data-action="edit"]');
  if (!control) return;
  event.preventDefault();
  control.focus({ preventScroll:true });
  items[index].scrollIntoView({ block:"nearest" });
});
$("#select-visible").onchange = event => {
  const rows = fast ? fast.items : visible();
  const on = event.target.checked;
  for (const item of rows) { if (on) selected.set(item.id, item.kind); else selected.delete(item.id); }
  for (const element of $("#list").children) {
    const box = refs.get(element)?.box;
    if (box && box.checked !== on) box.checked = on;
  }
  syncSelection();
};
$("#bulk-delete").onclick = () => deleteItems([...selected.keys()]);
$("#bulk-export").onclick = () => openExportMenu($("#bulk-export"), [...selected.keys()]);
$("#bulk-move").onclick = async () => {
  const ids = [...selected.keys()];
  if (!ids.length || [...selected.values()].some(kind => kind !== "fragments")) return;
  await patch([{ op:"move", kind:"fragments", ids, category:$("#bulk-category").value }]);
};
async function reorder(offset) {
  const rows = fast?.items ?? visible(), index = rows.findIndex(item => selected.has(item.id));
  const item = rows[index];
  if (selected.size !== 1 || !item || !rows[index + offset]) return;
  const other = rows[index + offset];
  if (item.kind !== other.kind) return;
  await patch([{ op:"place", kind:item.kind, id:item.id, relative_id:other.id }]);
}
$("#move-up").onclick = () => reorder(-1); $("#move-down").onclick = () => reorder(1);
$("#upload-preview").onclick = () => {
  if (!editor || busy) return;
  if (editor.original && !find(editor.original)) { editorError(t("saveFirst")); return; }
  $("#preview-file").click();
};
$("#preview-file").onchange = async event => {
  const file = event.target.files[0]; if (!file || !editor) return;
  if (file.size > 24 * 1024 * 1024) { event.target.value = ""; editorError(t("imageLarge")); return; }
  if (!editor.original) {
    if (editor.pendingUrl) URL.revokeObjectURL(editor.pendingUrl);
    editor.pendingFile = file; editor.pendingUrl = URL.createObjectURL(file);
    $("#editor-image").src = editor.pendingUrl; $("#editor-image").hidden = false;
    event.target.value = ""; editorError(); toast(t("imageQueued")); return;
  }
  setBusy(true); editorError();
  try {
    await request(`/presets/${encodeURIComponent(editor.original)}/preview`, { method:"POST", headers:{ "Content-Type":file.type }, body:file });
    data.preview_ids ??= [];
    if (!data.preview_ids.includes(editor.original)) data.preview_ids.push(editor.original);
    if (fast) fast = { ...fast, previews:[...new Set([...(fast.previews ?? []), editor.original])] };
    previewSource = null; invalidateAll();
    stamp = Date.now(); $("#editor-image").src = `${API}/presets/${encodeURIComponent(editor.original)}/thumbnail?v=${stamp}`;
    $("#editor-image").hidden = false; toast(t("uploadDone")); renderLibrary();
  } catch (exc) { editorError(exc.message); }
  finally { event.target.value = ""; setBusy(false); }
};
// --- Paged loading -------------------------------------------------------
// pageRequests dedupes concurrent fetches for the same page (a background
// prefetch and the user's click on "next" share one request); pageCache keeps
// the last few pages so paging back and forth never touches the network twice.
let pageEpoch = 0;
const pageCache = new Map(), pageRequests = new Map();
const pageKeyFor = target => {
  const params = new URLSearchParams({
    kind:"all", category, model:filter, limit:String(PAGE), offset:String((target - 1) * PAGE),
  });
  if (query.trim()) params.set("query", query.trim());
  if (favoritesOnly) params.set("favorites", "1");
  return params.toString();
};
const rememberPage = (key, result) => {
  if (pageCache.size >= PAGE_CACHE_LIMIT) pageCache.delete(pageCache.keys().next().value);
  pageCache.set(key, result);
};
const dropPageCache = () => {
  pageEpoch += 1;
  pageOwnership.invalidate();
  pageCache.clear(); cancelPageReads();
};
// Anything that changes the document invalidates the derived entry arrays and
// the cached article nodes together: names, categories, default badges and
// preview stamps are baked into a card at build time.
const invalidateAll = () => { invalidateEntries(); bumpCache(); dropPageCache(); };
// Page rows are raw document entries: presets arrive without a kind/category,
// so derive both once here instead of every consumer guessing (the card label,
// the favorite patch and the editor all read item.kind/item.category).
const pageRow = item => item.kind
  ? item
  : { ...item, kind: item.category ? "fragments" : "presets", category: item.category ?? "style" };
function adoptPage(result) {
  fast = result.items.some(item => !item.kind) ? { ...result, items: result.items.map(pageRow) } : result;
  data.defaults = { ...data.defaults, ...result.defaults };
  // The page payload carries the revision too; without it the first
  // patch() from page mode would post a stale/undefined revision.
  if (result.revision != null) data.revision = result.revision;
}
function cancelPageReads(keep = null, backgroundOnly = false) {
  for (const [key, pending] of pageRequests) {
    if (key === keep || (backgroundOnly && pending.foreground)) continue;
    pageRequests.delete(key);
    pending.controller.abort();
  }
}
function startPageRead(key) {
  const pending = { controller:new AbortController(), foreground:false, promise:null };
  const epoch = pageEpoch;
  pending.promise = request(`/presets/page?${key}`, { signal:pending.controller.signal }).then(result => {
    if (epoch === pageEpoch && !pending.controller.signal.aborted) rememberPage(key, result);
    return result;
  }).finally(() => {
    if (pageRequests.get(key) === pending) pageRequests.delete(key);
    if (pending.foreground) { pendingPages -= 1; syncListBusy(); }
  });
  pageRequests.set(key, pending);
  return pending;
}
async function loadPage(target = page) {
  const key = pageKeyFor(target), epoch = pageEpoch, token = pageOwnership.next();
  const owns = () => epoch === pageEpoch && pageOwnership.owns(token, key, pageKeyFor(page));
  cancelPageReads(key);
  const cached = pageCache.get(key);
  if (cached) { if (owns()) adoptPage(cached); return cached; }
  let pending = pageRequests.get(key);
  let retry = Boolean(pending && !pending.foreground);
  for (;;) {
    pending ??= startPageRead(key);
    if (!pending.foreground) { pending.foreground = true; pendingPages += 1; syncListBusy(); }
    try {
      const result = await pending.promise;
      if (owns() && !pending.controller.signal.aborted) adoptPage(result);
      return result;
    } catch (exc) {
      if (pending.controller.signal.aborted || !owns()) return null;
      if (!retry) throw exc;
      // 保留原行为：接手的预取失败时只补读一次，不重试失效视图。
      retry = false;
      pending = pageRequests.get(key);
    }
  }
}
// 邻页只在预设列表可见时预取；点击已预取的页直接接手同一个请求。
let prefetchTimer = 0;
const canPrefetch = () => activeTab === "presets" && !recipeView && !document.hidden && !busy && fast;
function stopPagePrefetch() {
  clearTimeout(prefetchTimer); prefetchTimer = 0;
  cancelPageReads(null, true);
}
function prefetchPage(target) {
  if (!canPrefetch()) return;
  const pages = Math.max(1, Math.ceil(fast.total / PAGE));
  if (target < 1 || target > pages || target === page) return;
  const key = pageKeyFor(target);
  if (pageCache.has(key) || pageRequests.has(key)) return;
  void startPageRead(key).promise.catch(() => null);
}
function prefetchSoon() {
  if (prefetchTimer || !canPrefetch()) return;
  prefetchTimer = setTimeout(() => {
    prefetchTimer = 0;
    prefetchPage(page + 1); prefetchPage(page - 1);
  }, 220);
}
function refresh() {
  if (loaded || view === "gallery") { render(); return; }
  loadPage().then(render).catch(exc => { if (exc.name !== "AbortError") error(exc.message); });
}
async function load() {
  if (busy) return;
  setBusy(true); error(); loaded = false; fast = null;
  try {
    selected.clear(); picked.clear(); page = 1; invalidateAll();
    await loadPage(); setBusy(false); render();
    const [, settings] = await Promise.all([
      loadGallery(),
      config ? Promise.resolve(config) : request("/config"),
      // The overview card counts healthy connections on first paint; without
      // this the card stayed on "暂不可用" until the settings tab ran its own
      // fetch.
      refreshProviders(),
    ]);
    config = settings;
  }
  catch (exc) { error(exc.message); }
  finally { busy = false; render(); prefetchSoon(); }
}

function loadGallery(target = galleryPage) {
  return galleryController.load(target);
}
$("#gallery-prev").onclick = () => goToGalleryPage(galleryPage - 1);
$("#gallery-next").onclick = () => goToGalleryPage(galleryPage + 1);
(() => {
  const field = $("#gallery-input");
  const jump = () => goToGalleryPage(Number.parseInt(field.value, 10) || galleryPage);
  field.addEventListener("keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); jump(); }
    else if (event.key === "Escape") { event.stopPropagation(); field.value = String(galleryPage); field.blur(); }
  });
  field.addEventListener("change", jump);
  field.addEventListener("focus", () => field.select());
})();
$("#gallery-refresh").onclick = async () => {
  if (busy || galleryRequest) return;
  error();
  try { if (await loadGallery(1)) toast(t("galleryRefreshed")); }
  catch (_) { /* 图库控制器负责显示读取错误。 */ }
};
$("#batch-compare").onclick = () => comparisonController.open([...picked]);
$("#batch-cancel").onclick = () => { picked.clear(); render(); };
$("#batch-all").onclick = () => {
  const rows = galleryRows(), all = rows.length > 0 && rows.every(item => picked.has(item.id));
  picked.clear(); if (!all) rows.forEach(item => picked.add(item.id));
  syncPicks();
};
$("#batch-export").onclick = () => {
  const ids = [...(view === "gallery" ? picked : selected)];
  if (!ids.length) { toast(t("exportEmpty")); return; }
  const kind = view === "gallery" ? "gallery" : "presets";
  void beginExport(kind, `nai-studio-${kind}.zip`, { ids });
};
$("#gallery-export").onclick = () => void beginExport("gallery", "nai-studio-gallery.zip", {});
$("#gallery-filter-segments").onclick = event => {
  const button = event.target.closest("[data-gallery-mode]");
  if (!button || busy || galleryRequest) return;
  galleryMode = button.dataset.galleryMode;
  // The header star and this segment are one switch: whichever is used, both
  // must read the same state, and neither may fetch a new page.
  favoritesOnly = galleryMode === "favorites";
  $("#favorites-only").setAttribute("aria-pressed", String(favoritesOnly));
  if (view === "gallery") renderGalleryView();
};
$("#gallery-model").onclick = event => {
  event.stopPropagation();
  if ($("#gallery-model-list").hidden) openModelMenu();
  else closeModelMenu();
};
$("#gallery-model-list").onclick = event => {
  const item = event.target.closest(".model-menu-item");
  if (!item) return;
  const value = item.getAttribute("value");
  pickModel(value === "all" ? "" : value);
};
document.addEventListener("click", event => {
  if (!$("#gallery-model-wrap").contains(event.target)) closeModelMenu();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") closeModelMenu();
});
$("#batch-delete").onclick = async () => {
  const ids = [...picked];
  if (busy || galleryRequest || !ids.length || !await confirm(`${t("deleteImages")}: ${ids.length}`, t("deleteImagesMessage"))) return;
  if (busy || galleryRequest) return;
  setBusy(true);
  try {
    const result = await request("/gallery/delete", {
      method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify({ ids }),
    });
    ids.forEach(id => picked.delete(id));
    gallery.items = gallery.items.filter(item => !result.ids.includes(item.id));
    gallery.total = Math.max(0, gallery.total - result.deleted);
    toast(`${t("deleted")} ${result.deleted}`);
    render();
  } catch (exc) { error(exc.message); }
  finally { setBusy(false); }
};
function download(path) {
  const link = node("a", { href:`${API}${path}`, hidden:true });
  document.body.append(link); link.click(); link.remove();
}
async function beginExport(kind, filename, options) {
  transferController.open();
  try {
    await transferClient.startExport({ kind, filename, options });
    toast(t("transferExportStarted"));
  } catch (exc) { toast(`${t("transferFailed")}: ${exc.message}`); }
}

$("#gallery-list").onchange = event => {
  const box = event.target.closest("[data-pick]"); if (!box) return;
  if (box.checked) picked.add(box.dataset.pick); else picked.delete(box.dataset.pick);
  syncPicks();
};
$("#gallery-list").onclick = async event => {
  if (event.target.closest("input, select, textarea, label.gallery-pick")) return;
  const control = event.target.closest("[data-action]"); if (!control || busy || galleryRequest) return;
  const item = gallery.items.find(entry => entry.id === control.dataset.id); if (!item) return;
  if (control.dataset.action === "gallery-parameters") { recipeController.fromImage("gallery", item.id); return; }
  if (control.dataset.action === "gallery-asset") { assetController.fromGallery(item); return; }
  if (control.dataset.action === "gallery-reference") { openReference(item, false); return; }
  if (control.dataset.action === "gallery-reference-edit") { openReference(item, true); return; }
  if (control.dataset.action === "gallery-mask") { openMask(item); return; }
  // 两个「发送」动作共用一条路径：编号来自卡片，点完只准备一句话，不发请求。
  const sendKind = { "gallery-reroll":"reroll", "gallery-precise":"precise" }[control.dataset.action];
  if (sendKind) { sendSentence(gallerySendLine(sendKind, item)); return; }
  if (control.dataset.action === "gallery-favorite") {
    setBusy(true);
    try {
      const result = await request(`/gallery/${encodeURIComponent(item.id)}/favorite`, {
        method:"PUT",
        headers:{ "Content-Type":"application/json" },
        body:JSON.stringify({ favorite:!item.favorite }),
      });
      item.favorite = result.favorite;
      const card = control.closest(".gallery-card");
      // Repaint the one card instead of the whole grid: re-rendering replaces
      // the nodes and, before this fix, dropped the icon the user just clicked.
      if (card) applyGalleryState(card, item);
      if (galleryMode === "favorites" || favoritesOnly) renderGalleryView();
    } finally {
      setBusy(false);
    }
    return;
  }
  if (control.dataset.action !== "gallery-zoom") return;
  // The exporter and the facts list read `*_name` when the API sends it; older
  // payloads only carry ids, so resolve those once through the loaded config.
  const named = {
    ...item,
    provider_name: item.provider_name || connName(item.provider),
    fallback_from_name: item.fallback_from_name || (item.fallback_from ? connName(item.fallback_from) : ""),
  };
  renderViewer({
    title: item.prompt || t("historyImages"),
    prompt: item.prompt || "",
    negative: item.negative_prompt || "",
    facts: [
      // galleryParams speaks connection ids and raw model keys; the panel shows
      // what the settings card shows, so both are translated here.
      ...galleryParams(named)
        .filter(pair => !["gallerySeed", "galleryProvider", "galleryFallback"].includes(pair[0]))
        .map(pair => [t(pair[0]), pair[0] === "galleryModel" ? galleryModelName(pair[1]) : pair[1]]),
      [t("galleryProvider"), named.provider_name],
      [t("galleryFallback"), named.fallback_from_name ? `${named.fallback_from_name} → ${named.provider_name}` : ""],
      [t("galleryTime"), fmtTime(item.created)],
    ],
    seed: item.seed ? String(item.seed) : "",
    paramLine: galleryParamLine(named),
    reference: item,
    favorite: item.favorite,
    onFavorite: async () => {
      if (busy || galleryRequest) return;
      const result = await request(`/gallery/${encodeURIComponent(item.id)}/favorite`, {
        method:"PUT", headers:{ "Content-Type":"application/json" },
        body:JSON.stringify({ favorite:!item.favorite }),
      });
      if (typeof result?.favorite !== "boolean") throw new Error(t("failed"));
      item.favorite = result.favorite;
      const card = galleryCache.get(item.id);
      if (card) applyGalleryState(card, item);
      return item.favorite;
    },
    src: `${API}/gallery/${encodeURIComponent(item.id)}/preview?v=${stamp}`,
    download: `${API}/gallery/${encodeURIComponent(item.id)}/image`,
    filename: `${item.id}.png`,
  });
};
let viewer = null;
const viewerState = createViewerState({ dialog:$("#image-dialog"), image:$("#large-image"), favorite:$("#image-favorite"),
  loadImage:() => new Image(), missing:() => toast(t("noImage")), failed:exc => error(exc.message) });
$("#image-dialog").addEventListener("close", () => { if (!$("#image-dialog").open) viewer = null; });
function fmtTime(value) { return value ? new Date(value * 1000).toLocaleString() : ""; }
function downloadUrl(url, name = "") {
  const link = node("a", { href:url, download:name, hidden:true });
  document.body.append(link); link.click(); link.remove();
}
function renderViewer(info) {
  viewer = info;
  $("#image-title").textContent = info.title || "";
  $("#image-prompt").value = info.prompt || "";
  const negative = $("#image-negative");
  const hasNegative = Boolean(info.negative);
  negative.hidden = !hasNegative;
  const negativeLabelNode = $("#image-negative-label");
  negativeLabelNode.hidden = !hasNegative;
  negativeLabelNode.textContent = t("negativePrompt");
  negative.value = info.negative || "";
  $("#image-facts").replaceChildren(...(info.facts || []).filter(pair => pair[1]).map(pair =>
    node("div", {}, [node("dt", { text:pair[0] }), node("dd", { text:String(pair[1]) })])));
  // The seed gets its own row with a copy button: it is the value people paste
  // into the next request, so it is a control, not another fact line.
  const seed = info.seed || "";
  $("#image-seed").textContent = seed;
  setHidden($("#image-seed-row"), !seed);
  setHidden($("#image-copy-params"), !info.paramLine);
  setHidden($("#image-copy-negative"), !hasNegative);
  // Both prompts empty is the only case that hides the combined copy: one
  // surviving prompt still makes a useful pasteable block.
  setHidden($("#image-copy-full"), !info.prompt && !hasNegative);
  $("#image-favorite").hidden = !info.onFavorite;
  setHidden($("#image-reference"), !info.reference);
  // 两个「发送」按钮只对图库来的图有意义：只有图库项才有 nai- 编号。
  const reference = info.reference || null;
  setHidden($("#image-reroll"), !gallerySendRef(reference));
  setHidden($("#image-precise"), !gallerySendRef(reference));
  setHidden($("#image-mask"), !gallerySendRef(reference));
  setDisabled($("#image-mask"), busy || Boolean(galleryRequest));
  $("#image-favorite").setAttribute("aria-pressed", String(Boolean(info.favorite)));
  const image = $("#large-image");
  image.removeAttribute("src");
  image.classList.add("loading");
  $("#image-dialog").showModal();
  viewerState.open(info);
  icons($("#image-dialog"));
}
$("#image-copy").onclick = () => { if (viewer) copy(viewer.prompt || ""); };
$("#image-copy-negative").onclick = () => { if (viewer?.negative) copy(viewer.negative); };
$("#image-copy-full").onclick = () => {
  if (viewer) copy(fullPromptText(viewer.prompt, viewer.negative));
};
$("#image-copy-params").onclick = () => { if (viewer?.paramLine) copy(viewer.paramLine); };
$("#image-seed-copy").onclick = () => { if (viewer?.seed) copy(viewer.seed); };
$("#image-download").onclick = () => { if (viewer?.download) downloadUrl(viewer.download, viewer.filename || ""); };
$("#image-favorite").onclick = viewerState.toggleFavorite;
async function patch(ops, afterCommit = () => {}) {
  if (busy || (!loaded && !fast)) return false;
  setBusy(true); error();
  try {
    const saved = await request("/presets/patch", {
      method:"POST", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ revision:data.revision, ops }),
    });
    data = applyPresetPatch(data, ops, saved.revision);
    // 收藏不改卡片结构，其他成功操作才清理派生卡片；拒绝请求不动旧缓存。
    if (ops.every(op => op.op === "favorite")) { invalidateEntries(); dropPageCache(); }
    else invalidateAll();
    afterCommit();
    if (fast) {
      try { await loadPage(); } catch (exc) { error(exc.message); }
    }
    toast(t("saved"));
    return true;
  } catch (exc) { error(exc.message); return false; }
  finally { busy = false; render(); }
}
async function persist() {
  if (busy || !loaded) return false;
  invalidateAll(); // entries may have changed in place since the last render
  setBusy(true); error();
  try {
    const saved = await request("/presets", { method:"PUT", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(data) });
    data.revision = saved.revision;
    if (fast) await loadPage();
    toast(t("saved"));
    return true;
  } catch (exc) { error(exc.message); return false; }
  finally { busy = false; render(); }
}
// Connection manager state. The schema still describes connections/chain as
// strings, so every mutation serialises straight back into config.config the
// moment it happens; renderSettings() re-reads that string on each pass and the
// generic field handler keeps owning the plain breaker/timeout fields.
const MAX_CONNECTIONS = 12;
const MAX_KEYS = 8;
// One prompt row only: the result. PROMPT_ROWS is the single source for the
// settings form, and accessFields skips keys that are not listed here.
const PROMPT_ROWS = [
  ["result_prompt", { name:"结果提示词", locales:{ en:{ name:"Result prompt" } } }],
];
let connections = [], chainIds = [], allowIds = [];
let health = { now:0, map:{} }, providersOk = false;
let openConnection = "";
// Every block inside a section also starts closed; the map only survives
// re-renders while the dialog stays open.
const blockOpen = new Map();
let allowDraft = null, bulkOpen = false;
const say = (zh, en) => locale === "zh" ? zh : en;

function syncSettingsState() {
  const connection = config?.config?.connection ?? {};
  connections = loadConnections(connection.connections);
  chainIds = loadChain(connection.chain, connections.map(item => item.id));
  const allow = config?.config?.access?.allowlist;
  allowIds = splitIds(Array.isArray(allow) ? allow.join("\n") : String(allow || ""));
}
function writeChain() {
  config.config.connection.chain = dumpChain(chainIds, connections.map(item => item.id));
  configDirty = true; setBusy(false);
}
function writeConnections() {
  config.config.connection.connections = dumpConnections(connections);
  writeChain();
}
// Third-party addresses name their wire shape in the last path segment, the
// same way the launcher asks for them. A bare domain names nothing.
function relayKind(baseUrl) {
  const text = String(baseUrl || "").trim().replace(/\/+$/, "").toLowerCase();
  if (text.endsWith("/v1")) return "openai";
  if (text.endsWith("/native") || text.endsWith("/ai")) return "native";
  return "";
}
// The backend keeps reading old bare-domain rows, but nothing new is saved
// without the suffix: a bare domain cannot say whether it speaks /v1 or the
// NovelAI-native shape, and guessing is what used to break relays.
function badAddress(entry) {
  return entry.protocol !== "novelai" && !relayKind(entry.base_url);
}
function protocolLabel(entry) {
  if (entry.protocol === "novelai") return say("官方 NovelAI", "NovelAI official");
  const tail = String(entry.base_url || "").trim().replace(/\/+$/, "").toLowerCase();
  if (tail.endsWith("/v1")) return say("第三方 /v1", "Third-party /v1");
  if (tail.endsWith("/ai")) return say("第三方 /ai", "Third-party /ai");
  if (tail.endsWith("/native")) return say("第三方 /native", "Third-party /native");
  return say("第三方接口", "Third-party");
}
function hostOf(entry) {
  if (!entry.base_url) return entry.protocol === "novelai" ? "image.novelai.net" : "";
  try {
    const url = new URL(entry.base_url);
    return url.host + url.pathname.replace(/\/+$/, "");
  } catch (_) { return entry.base_url; }
}
// /providers answers `{now, health}` with health keyed by connection id. An
// array of [id, entry] pairs is folded too, so a backend that changes the
// envelope does not blank the panel on the next release.
function healthMap(raw) {
  if (Array.isArray(raw)) return Object.fromEntries(raw.filter(pair => Array.isArray(pair) && pair[0]));
  return raw && typeof raw === "object" ? raw : {};
}
function healthFor(id) { return health.map[id] || null; }
// Health rows and gallery records only carry the connection id. People named
// their connection, so every user-facing line resolves that id to the display
// name and falls back to the id once the entry has left the config. The API may
// already send a `*_name` next to the id; that wins and avoids the lookup.
function connName(id, explicit = "") {
  const named = String(explicit || "").trim();
  if (named) return named;
  if (!id) return "";
  const entry = loadConnections(config?.config?.connection?.connections).find(item => item.id === id);
  return String(entry?.name || "").trim() || String(id);
}
function clock(seconds) {
  if (!seconds) return "—";
  const date = new Date(Number(seconds) * 1000);
  return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
}
// A failure from yesterday should not read like one from an hour ago, so an
// older stamp also carries its month and day.
function when(seconds) {
  if (!seconds) return "";
  const date = new Date(Number(seconds) * 1000);
  const today = new Date();
  const time = clock(seconds);
  if (date.toDateString() === today.toDateString()) return time;
  return `${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")} ${time}`;
}
function healthState(entry) {
  const item = healthFor(entry.id);
  const now = health.now || Math.floor(Date.now() / 1000);
  const kind = healthTone(item, now);
  if (kind === "off") return { kind, tip:say("还没有出图记录", "No generations yet") };
  const cooling = item.cooling_until > now ? Math.ceil(item.cooling_until - now) : 0;
  const consecutive = Number(item.consecutive) || 0;
  const rate = Math.round((item.successes || 0) / item.attempts * 100);
  if (cooling) return { kind, cooling, consecutive, tip:say(`冷却中，剩余 ${cooling} 秒`, `Cooling down, ${cooling}s left`) };
  if (!item.successes) return { kind, consecutive, tip:say(`连续失败 ${consecutive} 次`, `${consecutive} failures in a row`) };
  const suffix = consecutive ? say(` · 连续失败 ${consecutive} 次`, ` · ${consecutive} failures in a row`) : "";
  if (kind === "warn") return { kind, consecutive, tip:say(`成功率 ${rate}%`, `Success rate ${rate}%`) + suffix };
  return { kind, tip:say(`成功率 ${rate}%`, `Success rate ${rate}%`) };
}
function statsOf(entry) {
  const item = healthFor(entry.id);
  const attempts = Number(item?.attempts) || 0;
  const successes = Number(item?.successes) || 0;
  // A connection that has never run has no entry in the snapshot at all, and an
  // entry with zero attempts is the same story told differently. Both read as
  // "no generations yet" instead of a row of dashes that looks like a failure.
  if (!item || !attempts) return {
    known:false, attempts, successes, consecutive:0, rate:"—", p50:"—", last:"—",
    lastError:"", lastAt:0, updated:0,
  };
  return {
    known:true, attempts, successes,
    consecutive:Number(item.consecutive) || 0,
    rate:`${Math.round(successes / attempts * 100)}%`,
    p50:item.latency?.length ? `${(latencyPercentile(item.latency, 50) / 1000).toFixed(1)} 秒` : "—",
    last:item.last_error ? when(item.last_at) : "—",
    lastError:item.last_error || "",
    lastAt:Number(item.last_at) || 0,
    updated:Number(item.last_at) || 0,
  };
}
// The status panel can be painted before /providers answers (the first paint is
// synchronous). Refreshing therefore repaints the block itself: whichever
// surface is on screen, its counters match the payload the fetch just returned.
function repaintHealth() {
  if (!config) return;
  if (activeTab === "overview") { renderOverview(); return; }
  // Never rebuild a form that is being edited or saved: a remount mid-click
  // swallows the click, and a save in flight restores the pre-edit values.
  if (busy || configDirty) return;
  const hosts = [$("#settings-host"), $("#config-view")].filter(Boolean);
  // A field with focus belongs to the person typing in it; rebuilding the tree
  // would drop the caret and the half-typed value.
  const focused = document.activeElement;
  if (focused && hosts.some(host => host.contains(focused)) && focused.matches("input, textarea, select")) return;
  if (activeTab === "settings" || $("#config-dialog").open) mountSettings();
}
async function refreshProviders() {
  try {
    const payload = await request("/providers");
    health = { now:Number(payload?.now) || Math.floor(Date.now() / 1000), map:healthMap(payload?.health) };
    providersOk = true;
  } catch (_) {
    health = { now:Math.floor(Date.now() / 1000), map:{} };
    providersOk = false;
  }
  repaintHealth();
}
function iconButton(name, label, action, options = {}) {
  const element = node("button", { type:"button", class:`icon-button${options.danger ? " danger" : ""}` }, [icon(name)]);
  element.title = label; element.setAttribute("aria-label", label);
  element.disabled = Boolean(options.disabled);
  element.onclick = action;
  return element;
}
// One retry affordance for the status endpoint, the same shape wherever it
// shows up. It disables itself while the request runs so a double click cannot
// stack two reads of the same snapshot.
function retryControl(label, className = "icon-button") {
  const button = node("button", { type:"button", class:className, title:label, "aria-label":label }, [icon("rotate-cw")]);
  button.onclick = async () => {
    button.disabled = true;
    try { await refreshProviders(); } finally { button.disabled = false; }
    if (providersOk) toast(say("接口状态已更新", "Provider status refreshed"));
  };
  return button;
}
function settingLabel(section, key, definition) {
  const translated = key === "model" ? "modelName" : key;
  return locale === "zh" ? definition.name : definition.locales?.[locale]?.name
    || words[locale][`${section}_${key}`] || words[locale][translated] || definition.name || key;
}
function settingsHint(definition) {
  return definition.locales?.[locale]?.hint || definition.hint || "";
}
function settingsField(section, key, definition) {
  if (definition.show_if && Object.entries(definition.show_if).some(([field, expected]) => config.config[section][field] !== expected)) return null;
  const value = config.config[section][key], type = definition.type;
  let control;
  if (type === "switch") control = node("input", { type:"checkbox", checked:value });
  else if (definition.options) {
    control = node("select", {}, definition.options.map(option => node("option", {
      value:option,
      text:definition.option_labels?.[option] || option,
    })));
    control.value = value;
  }
  else if (type === "list" || type === "textarea") control = node("textarea", { rows:3, value:type === "list" ? value.join("\n") : value });
  else control = node("input", { type:type === "sensitive" ? "password" : ["integer", "float"].includes(type) ? "number" : "text", value,
    ...(type === "sensitive" ? { autocomplete:"new-password" } : {}), ...(type === "integer" ? { step:"1" } : type === "float" ? { step:"any" } : {}) });
  if (definition.minimum !== undefined) control.min = definition.minimum;
  if (definition.maximum !== undefined) control.max = definition.maximum;
  control.id = `config-${section}-${key}`;
  control.dataset.section = section; control.dataset.setting = key; control.dataset.type = type;
  // Read-only values are shown, never edited: the backend owns them, and the
  // input handler ignores the flag even if a browser lets the field change.
  if (definition.readonly) {
    control.dataset.readonly = "1"; control.readOnly = true;
    if (type === "switch" || definition.options) control.disabled = true;
  }
  const field = formField(key, control, settingLabel(section, key, definition), settingsHint(definition));
  if (type === "sensitive" && !definition.readonly) {
    const box = field.querySelector(".field-control"); box.classList.add("setting-secret");
    const reveal = button("reveal", "eye", "");
    reveal.onclick = () => { control.type = control.type === "password" ? "text" : "password"; };
    box.append(reveal);
  }
  return field;
}
function settingsBlock(key, title, note, body, extra, flat = false) {
  if (flat) {
    // The providers page and the Kira dialog show every block at once, so a
    // heading row replaces the collapsible header.
    return node("section", { class:"settings-block flat" }, [
      node("div", { class:"settings-block-head" }, [
        node("h3", { text:title }),
        note ? node("span", { class:"settings-block-note", text:note }) : null,
        node("span", { class:"grow" }),
        extra || null,
      ].filter(Boolean)),
      body,
    ]);
  }
  const open = blockOpen.get(key) ?? false;
  const toggle = node("button", { type:"button", class:"settings-block-toggle" }, [
    icon("chevron-down"),
    node("h3", { text:title }),
  ]);
  toggle.setAttribute("aria-expanded", String(open));
  body.hidden = !open;
  toggle.onclick = () => {
    body.hidden = !body.hidden;
    blockOpen.set(key, !body.hidden);
    toggle.setAttribute("aria-expanded", String(!body.hidden));
  };
  return node("section", { class:"settings-block" }, [
    node("div", { class:"settings-block-head" }, [
      toggle,
      note ? node("span", { class:"settings-block-note", text:note }) : null,
      node("span", { class:"grow" }),
      extra || null,
    ].filter(Boolean)),
    body,
  ]);
}
function connField(label, control, hint = "", wide = false, tag = "label") {
  // A select must not sit inside a label: clicking an option would forward the
  // click back to the select and reopen the popup.
  return node(tag, { class:"conn-field" + (wide ? " wide" : "") }, [
    node("span", { class:"conn-label", text:label }),
    control,
    hint ? (typeof hint === "string" ? node("span", { class:"conn-hint", text:hint }) : hint) : null,
  ].filter(Boolean));
}
function statsStrip(entry) {
  const stats = statsOf(entry);
  // "Unreadable" and "never used" are different stories; the card tells the one
  // that is true and the retry button sits next to the note in the header.
  if (!providersOk) {
    return node("p", { class:"stats-empty", text:say("暂时读不到接口状态", "Provider status is unavailable right now") });
  }
  if (!stats.known) {
    return node("p", { class:"stats-empty", text:say("还没有出图记录", "No generations yet") });
  }
  const cells = [
    [say("尝试", "Attempts"), String(stats.attempts)],
    [say("成功", "Successes"), String(stats.successes)],
    [say("成功率", "Success rate"), stats.rate],
    ["P50", stats.p50],
    [say("连续失败", "Failures in a row"), String(stats.consecutive)],
    [say("最近失败", "Last failure"), stats.last],
  ];
  return node("div", { class:"stats" }, cells.map(([label, value]) => node("div", { class:"stat" }, [
    node("b", { text:value }), node("span", { text:label }),
  ])));
}
function healthLine(entry) {
  const stats = statsOf(entry);
  if (!stats.lastError) return null;
  const text = `${say("最近失败：", "Last error: ")}${stats.lastError}${stats.lastAt ? ` · ${when(stats.lastAt)}` : ""}`;
  // The full message stays reachable: the row clips it so one long provider
  // error cannot push the buttons out of the card.
  return node("p", { class:"probe", text, title:text });
}
function connActions(entry) {
  const save = node("button", { type:"button", class:"btn primary" }, [icon("save"), node("span", { text:say("保存", "Save") })]);
  save.onclick = () => saveConnections();
  const reset = node("button", { type:"button", class:"btn" }, [icon("rotate-cw"), node("span", { text:say("清除健康记录", "Clear health") })]);
  reset.disabled = !statsOf(entry).known;
  reset.title = reset.disabled ? say("还没有出图记录", "No generations yet") : say("清除这条连接的统计", "Clear this connection's stats");
  reset.onclick = () => resetHealth(entry);
  const remove = node("button", { type:"button", class:"btn ghost danger" }, [icon("trash-2"), node("span", { text:say("删除", "Delete") })]);
  remove.onclick = () => deleteConnection(entry);
  return node("div", { class:"conn-acts" }, [save, reset, node("span", { class:"grow" }), remove]);
}
function connectionEditor(entry) {
  const grid = node("div", { class:"conn-grid" });

  const name = node("input", { type:"text", autocomplete:"off", value:entry.name });
  name.oninput = () => { entry.name = name.value; writeConnections(); };
  grid.append(connField(say("名称", "Name"), name));

  const protocol = node("select", {}, [
    node("option", { value:"novelai", text:say("官方 NovelAI", "NovelAI official") }),
    node("option", { value:"third", text:say("第三方接口", "Third-party API") }),
  ]);
  protocol.value = entry.protocol === "novelai" ? "novelai" : "third";
  protocol.dataset.role = "protocol";
  protocol.setAttribute("aria-label", say("接口来源", "API source"));

  // readOnly (not disabled) keeps the endpoint locked without the busy sweep
  // re-enabling it after a save.
  const address = node("input", { type:"text", autocomplete:"off", value:entry.base_url });
  address.dataset.role = "endpoint";
  address.oninput = () => {
    entry.base_url = address.value.trim();
    if (entry.protocol !== "novelai") entry.protocol = relayKind(entry.base_url) || "native";
    writeConnections();
    syncProtocol();
    paintConnectionRow(entry);
  };
  const addressHint = node("span", { class:"conn-hint" });
  // The official endpoint is fixed, so the row is not drawn at all; it comes
  // back as soon as the entry points at a relay.
  const addressField = connField(say("接口地址", "Endpoint"), address, addressHint, true);
  grid.append(addressField);

  const keyList = node("div", { class:"key-list" });
  const keyCount = node("span", { class:"conn-hint" });
  const paintKeys = () => {
    keyList.replaceChildren(...entry.keys.map((value, index) => {
      const input = node("input", { type:"password", autocomplete:"new-password", value });
      input.oninput = () => { entry.keys[index] = input.value; writeConnections(); };
      const reveal = button("reveal", "eye", "");
      reveal.onclick = () => { input.type = input.type === "password" ? "text" : "password"; };
      const drop = iconButton("x", say("移除这把密钥", "Remove this key"), () => {
        entry.keys = entry.keys.filter((_, at) => at !== index);
        writeConnections(); paintKeys();
        draft.focus();
      }, { danger:true });
      return node("div", { class:"key-row" }, [input, reveal, drop]);
    }));
    // The rows are built here, after the panel-wide icon pass has already run,
    // so every rebuilt row needs its own pass or the buttons stay blank.
    icons(keyList);
    // The counter states the cap outright: a hint that only counts the keys in
    // use reads like "you may only have this many".
    setText(keyCount, entry.keys.length > 1
      ? say(`${entry.keys.length} / ${MAX_KEYS} 把轮流使用，失效的会自动换下一把`,
        `${entry.keys.length} of ${MAX_KEYS} keys rotate; a failing key hands over to the next`)
      : say(`最多可以填 ${MAX_KEYS} 把，失效的会自动换下一把`,
        `Up to ${MAX_KEYS} keys; a failing key hands over to the next`));
    add.disabled = entry.keys.length >= MAX_KEYS;
    setText(add, entry.keys.length >= MAX_KEYS ? say(`已满 ${MAX_KEYS} 把`, `${MAX_KEYS} keys is the limit`) : say("加入", "Add"));
  };
  const draft = node("input", { type:"text", autocomplete:"off", placeholder:say("粘贴密钥后回车加入", "Paste a key and press Enter") });
  const add = node("button", { type:"button", class:"btn" }, [node("span", { text:say("加入", "Add") })]);
  const commitKey = () => {
    const fresh = draft.value.split(/[\s,]+/).map(item => item.trim()).filter(Boolean);
    if (!fresh.length) return;
    let added = 0;
    let repeated = 0;
    for (const value of fresh) {
      if (entry.keys.length >= MAX_KEYS) break;
      if (entry.keys.includes(value)) { repeated += 1; continue; }
      entry.keys = [...entry.keys, value];
      added += 1;
    }
    draft.value = "";
    if (added) writeConnections();
    paintKeys();
    // The box keeps the focus: adding three keys in a row must not need a click
    // back into it between every attempt.
    draft.focus();
    // A paste that changes nothing says why instead of silently doing nothing.
    if (!added) {
      toast(repeated
        ? say("这把密钥已经在列表里了", "That key is already listed")
        : say(`最多 ${MAX_KEYS} 把密钥`, `At most ${MAX_KEYS} keys`));
    }
  };
  add.onclick = commitKey;
  draft.onkeydown = event => {
    if (event.key === "Enter") { event.preventDefault(); commitKey(); }
  };
  keyList.replaceChildren();
  grid.append(connField(say("密钥", "API keys"), node("div", { class:"key-box" }, [
    keyList,
    node("div", { class:"key-add" }, [draft, add]),
    keyCount,
  ]), "", true));
  paintKeys();

  const stream = node("input", { type:"checkbox", checked:entry.stream });
  stream.onchange = () => { entry.stream = stream.checked; writeConnections(); };
  const streamRow = node("label", { class:"check" }, [stream, node("span", { text:say("流式返回", "Stream responses") })]);
  const streamHint = node("span", { class:"conn-hint", text:say("官方接口不支持流式返回", "The official API has no streaming") });
  grid.append(node("div", { class:"conn-field wide" }, [streamRow, streamHint]));

  const cost = node("input", { type:"checkbox", checked:entry.cost_limit !== false });
  cost.onchange = () => { entry.cost_limit = cost.checked; writeConnections(); };
  const costRow = node("label", { class:"check" }, [cost, node("span", { text:say("成本控制", "Cost control") })]);
  const costHint = node("span", { class:"conn-hint", text:say("只生成小于 1 MP 的图片；超过会自动等比缩小，请求只能请求小于1MP的图片", "Only generate images under 1 MP; larger sizes shrink proportionally, and every request must stay under 1 MP") });
  grid.append(node("div", { class:"conn-field wide" }, [costRow, costHint]));

  const proxy = node("input", { type:"text", autocomplete:"off", value:entry.proxy || "", placeholder:"http://127.0.0.1:7890" });
  proxy.oninput = () => { entry.proxy = proxy.value.trim(); writeConnections(); };
  grid.append(connField(say("代理", "Proxy"), proxy,
    say("留空直连；只给这条连接走，支持 http(s):// 带账号密码", "Leave empty to connect directly; http(s):// with optional credentials"), true));

  // Everything that depends on the protocol updates in place. Rebuilding the
  // panel from the change handler drops the choice while the native popup is
  // still closing on Windows.
  let refreshSave = () => {};
  const syncProtocol = () => {
    const official = entry.protocol === "novelai";
    address.value = entry.base_url;
    address.readOnly = official;
    address.placeholder = official ? "https://image.novelai.net" : "https://nai.rinko.ai/native";
    setHidden(addressField, official);
    const kind = relayKind(entry.base_url);
    const wrong = !official && !kind;
    addressHint.classList.toggle("bad", wrong);
    address.classList.toggle("bad", wrong);
    setText(addressHint, official
      ? say("官方接口地址固定", "Official endpoint is fixed")
      : !entry.base_url
        ? say("第三方接口要填地址，并在结尾写 /v1、/native 或 /ai", "Enter the full address, ending in /v1, /native or /ai")
        : kind === "openai"
          ? say("会用 OpenAI 兼容格式请求", "Requests use the OpenAI-compatible shape")
          : kind === "native"
            ? say("会用 NovelAI 原生格式请求", "Requests use the NovelAI-native shape")
            : say("地址要以 /v1、/native 或 /ai 结尾，不能只填域名", "The address must end in /v1, /native or /ai, not just a domain"));
    setHidden(streamHint, !official);
    streamRow.classList.toggle("locked", official);
    stream.tabIndex = official ? -1 : 0;
    if (official) stream.setAttribute("aria-disabled", "true"); else stream.removeAttribute("aria-disabled");
    refreshSave();
  };
  protocol.onchange = () => {
    if (protocol.value === "novelai") {
      entry.protocol = "novelai";
      entry.base_url = "";
    } else {
      entry.protocol = relayKind(entry.base_url) || "native";
    }
    writeConnections();
    syncProtocol();
    paintConnectionRow(entry);
  };
  syncProtocol();
  grid.append(connField(say("接口来源", "API source"), protocol, "", false, "div"));

  const body = node("div", { class:"conn-body" }, [grid, statsStrip(entry)]);
  const saveButton = () => body.querySelector(".conn-acts .primary");
  refreshSave = () => {
    const button = saveButton();
    if (!button) return;
    const wrong = badAddress(entry);
    button.disabled = wrong;
    button.title = wrong
      ? say("先把接口地址写到 /v1、/native 或 /ai", "End the address with /v1, /native or /ai first")
      : "";
  };
  const line = healthLine(entry);
  if (line) body.append(line);
  body.append(connActions(entry));
  // The button lives in connActions, which is appended last; paint it now that
  // it exists and let syncProtocol keep it in step with the address.
  refreshSave();
  return body;
}
function paintConnectionRow(entry) {
  const wrapper = document.querySelector(`.conn[data-conn="${entry.id}"]`);
  if (!wrapper) return;
  const label = wrapper.querySelector(".conn-protocol");
  if (label) label.textContent = protocolLabel(entry);
  const host = hostOf(entry);
  const hostNode = wrapper.querySelector(".conn-host");
  const hostSep = wrapper.querySelector(".conn-host-sep");
  if (hostNode) { hostNode.textContent = host; hostNode.hidden = !host; }
  if (hostSep) hostSep.hidden = !host;
}
function connectionRow(entry) {
  const open = openConnection === entry.id;
  const state = healthState(entry), stats = statsOf(entry);
  const badges = [];
  if (state.cooling) badges.push(node("span", { class:"tag warn", text:say(`冷却 ${state.cooling} 秒`, `Cooling ${state.cooling}s`) }));
  if (state.consecutive) badges.push(node("span", { class:"tag bad", text:say(`连续失败 ${state.consecutive}`, `${state.consecutive} failed`) }));
  const host = hostOf(entry);
  const hostSep = node("span", { class:"sep conn-host-sep", text:"·" });
  const hostNode = node("span", { class:"conn-host", text:host });
  const meta = [node("span", { class:"conn-protocol", text:protocolLabel(entry) }), hostSep, hostNode];
  if (!host) { hostSep.hidden = true; hostNode.hidden = true; }
  if (healthFor(entry.id)?.attempts) meta.push(node("span", { class:"sep", text:"·" }), node("span", { text:`${say("成功率", "Success")} ${stats.rate}` }));
  else if (providersOk) meta.push(node("span", { class:"sep", text:"·" }), node("span", { text:say("还没有出图记录", "No generations yet") }));
  const chevron = node("span", { class:"chev-s" }, [icon("chevron-right")]);
  const row = node("button", { type:"button", class:`conn-row${open ? " open" : ""}` }, [
    node("span", { class:`dot ${state.kind}`, title:state.tip }),
    node("span", { class:"conn-main" }, [
      node("span", { class:"conn-name" }, [document.createTextNode(entry.name || entry.id), ...badges]),
      node("span", { class:"conn-meta" }, meta),
    ]),
    chevron,
  ]);
  row.setAttribute("aria-expanded", String(open));
  row.onclick = () => { openConnection = open ? "" : entry.id; renderSettings(); };
  const wrapper = node("div", { class:"conn", data:{ conn:entry.id } }, [row]);
  if (open) wrapper.append(connectionEditor(entry));
  return wrapper;
}
function connectionsBlock(flat = false) {
  const list = node("div", { class:"conn-list" }, connections.length
    ? connections.map(connectionRow)
    : [node("p", { class:"empty", text:say("还没有连接，点右侧添加一条。", "No connections yet, add one on the right.") })]);
  const add = node("button", { type:"button", class:"btn" }, [icon("plus"), node("span", { text:say("添加连接", "Add connection") })]);
  add.id = "config-connection-add";
  add.disabled = connections.length >= MAX_CONNECTIONS;
  add.onclick = addConnection;
  // When the status endpoint cannot be read the note says so in plain words and
  // the icon button next to it asks again; no raw field name ever reaches the
  // screen.
  const retry = retryControl(say("重新读取接口状态", "Read provider status again"));
  retry.id = "providers-retry";
  retry.hidden = providersOk;
  return settingsBlock("connections", say(`连接（${connections.length}）`, `Connections (${connections.length})`),
    providersOk ? "" : say("暂时读不到接口状态", "Provider status is unavailable right now"),
    list, node("span", { class:"block-extra" }, [retry, add]), flat);
}
function addConnection() {
  if (connections.length >= MAX_CONNECTIONS) { toast(say(`最多 ${MAX_CONNECTIONS} 条连接`, `At most ${MAX_CONNECTIONS} connections`)); return; }
  const id = nextConnectionId(connections.map(item => item.id));
  connections = [...connections, { id, name:say(`连接 ${id.slice(5)}`, `Connection ${id.slice(5)}`), protocol:"novelai", base_url:"", keys:[], proxy:"", stream:false, cost_limit:true }];
  if (chainIds.length) chainIds = [...chainIds, id];
  openConnection = id;
  blockOpen.set("connections", true);
  writeConnections(); renderSettings();
  scheduleConnectionSave();
  const input = document.querySelector(`.conn[data-conn="${id}"] .conn-grid input`);
  if (input) { input.focus(); input.select(); }
}
async function resetHealth(entry) {
  try {
    await request("/providers/reset", { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify({ id:entry.id }) });
    await refreshProviders();
    if ($("#config-dialog").open) renderSettings();
    toast(say("健康记录已清除", "Health record cleared"));
  } catch (exc) { toast(exc.message); }
}
async function deleteConnection(entry) {
  const label = entry.name || entry.id;
  if (!await confirm(say(`删除连接「${label}」？`, `Delete connection "${label}"?`), say("正在使用它的任务会按连接顺序自动改用下一条。", "Running tasks fall back to the next connection."))) return;
  connections = connections.filter(item => item !== entry);
  chainIds = chainIds.filter(id => id !== entry.id);
  if (openConnection === entry.id) openConnection = "";
  writeConnections(); renderSettings(); toast(say("已删除", "Deleted"));
  scheduleConnectionSave();
}
function compactField(key, label) {
  const definition = config.schema.connection.fields[key];
  const control = node("input", { type:"number", value:config.config.connection[key], step:"1" });
  if (definition.minimum !== undefined) control.min = definition.minimum;
  if (definition.maximum !== undefined) control.max = definition.maximum;
  control.id = `config-connection-${key}`;
  control.dataset.section = "connection"; control.dataset.setting = key; control.dataset.type = definition.type;
  return node("label", { class:"conn-field" }, [node("span", { class:"conn-label", text:label }), control]);
}
function probeSwitch() {
  const control = node("input", { type:"checkbox", checked:Boolean(config.config.connection.probe_relays) });
  control.id = "config-connection-probe_relays";
  control.dataset.section = "connection"; control.dataset.setting = "probe_relays"; control.dataset.type = "switch";
  return node("label", { class:"check" }, [control, node("span", { text:say("出图前先探测", "Probe before drawing") })]);
}
function breakerBlock(flat = false) {
  // The server owns the schema, so a field the backend does not advertise yet
  // simply stays out of the grid instead of rendering an empty control.
  const fields = [
    compactField("breaker_threshold", say("连续失败几次熔断", "Failures before break")),
    compactField("breaker_cooldown", say("冷却秒数", "Cooldown seconds")),
    config.schema.connection.fields.vibe_timeout
      ? compactField("vibe_timeout", say("风格参考等几秒", "Vibe seconds"))
      : null,
    probeSwitch(),
  ].filter(Boolean);
  const grid = node("div", { class:"conn-grid break-grid" }, fields);
  return settingsBlock("breaker", say("熔断与探测", "Breaker and probe"), say("所有连接共用", "Shared by every connection"),
    node("div", { class:"conn-body" }, [grid, settingsField("connection", "timeout", config.schema.connection.fields.timeout)]), null, flat);
}
function chainStep(id, index) {
  const entry = connections.find(item => item.id === id) || { id, name:id, protocol:"novelai", cost_limit:true };
  const state = healthState(entry);
  const meta = protocolLabel(entry) + (state.cooling ? say(` · 冷却 ${state.cooling} 秒`, ` · cooling ${state.cooling}s`) : "");
  return node("div", { class:"step", data:{ conn:id } }, [
    node("span", { class:"idx", text:String(index + 1) }),
    node("span", { class:`dot ${state.kind}`, title:state.tip }),
    node("span", { class:"nm", text:entry.name || entry.id }),
    node("span", { class:"pr", text:meta }),
    node("span", { class:"grow" }),
    iconButton("arrow-up", say("上移", "Move up"), () => moveChain(index, -1), { disabled:index === 0 }),
    iconButton("arrow-down", say("下移", "Move down"), () => moveChain(index, 1), { disabled:index === chainIds.length - 1 }),
    iconButton("x", say("删除", "Remove"), () => removeChain(index), { danger:true }),
  ]);
}
function moveChain(index, offset) {
  const next = moveStep(chainIds, index, offset);
  if (next.every((id, at) => id === chainIds[at])) return;
  chainIds = next; writeChain(); renderSettings(); scheduleConnectionSave();
}
function removeChain(index) {
  chainIds = chainIds.filter((_, at) => at !== index);
  writeChain(); renderSettings(); scheduleConnectionSave();
}
function addToChain(id) {
  if (chainIds.includes(id)) return;
  // Materialising list order here keeps the rows identical to what the backend
  // stores after load_chain() fills the gaps.
  chainIds = chainIds.length ? [...chainIds, id] : [id, ...connections.map(item => item.id).filter(other => other !== id)];
  writeChain(); renderSettings(); scheduleConnectionSave();
}
function chainBlock(flat = false) {
  const steps = chainIds.length
    ? node("div", { class:"chain-steps" }, chainIds.map((id, index) => chainStep(id, index)))
    : node("p", { class:"empty", text:say("按连接列表顺序尝试", "Tries connections in list order") });
  const available = connections.filter(item => !chainIds.includes(item.id));
  const body = node("div", { class:"conn-body chain" }, [steps]);
  if (available.length) {
    const select = node("select", { class:"chain-add", "aria-label":say("添加连接", "Add connection") }, [
      node("option", { value:"", text:say("添加连接…", "Add connection…") }),
      ...available.map(item => node("option", { value:item.id, text:item.name || item.id })),
    ]);
    select.onchange = () => { const value = select.value; if (value) addToChain(value); };
    body.append(node("div", { class:"add-row" }, [select]));
  }
  return settingsBlock("chain", say("连接顺序", "Order"), say("按顺序尝试，失败自动换下一条", "Tried in order, failing over automatically"), body, null, flat);
}
function connectionSection(flat = false) {
  const blocks = [connectionsBlock(flat), breakerBlock(flat), chainBlock(flat)];
  if (!flat) return node("div", { class:"settings-connect" }, blocks);
  return node("div", { class:"settings-connect cards" }, blocks.map(block => node("section", { class:"settings-group flat" }, [block])));
}
function allowlistField(definition) {
  const count = allowIds.length;
  const summary = node("span", { class:"ids-sum", text:count
    ? say(`${count} 个用户 ID`, `${count} user ids`)
    : say("留空时所有人都能用", "Everyone can use it while empty") });
  const control = node("div", { class:"ids-line" }, [summary]);
  if (count) control.append(node("span", { class:"ids-preview", text:allowIds.slice(0, 4).join("、") + (count > 4 ? " …" : "") }));
  control.append(node("span", { class:"grow" }));
  const edit = node("button", { type:"button", class:"btn" }, [icon("pencil"), node("span", { text:say("修改", "Edit") })]);
  edit.id = "config-access-allowlist-edit";
  edit.onclick = openWhitelist;
  control.append(edit);
  const field = node("div", { class:"field-row settings-ids" }, [
    node("span", { class:"field-name" }, [
      document.createTextNode(settingLabel("access", "allowlist", definition)),
      node("span", { class:"field-key", text:"(allowlist)" }),
    ]),
    node("div", { class:"field-control" }, [control]),
  ]);
  const hint = settingsHint(definition);
  if (hint) field.append(node("p", { class:"field-hint", id:"config-access-allowlist-hint", text:hint }));
  return field;
}
function promptField(key, definition) {
  const value = config.config.access[key] ?? "";
  const area = node("textarea", { rows:2, maxlength:300, spellcheck:"false", value, id:`config-access-${key}` });
  area.dataset.section = "access"; area.dataset.setting = key; area.dataset.type = "string";
  const length = node("span", { class:"field-length", text:`${String(value).length} / 300` });
  area.addEventListener("input", () => { length.textContent = `${area.value.length} / 300`; });
  const facts = say("结束之后发一句话给模型让它生成回复。留空则只给模型结构化事实；填了会作为指令；{{facts}} 只能出现一次，写成它就会替换成任务事实。默认留空，可选。",
    "Ask the model to say one line after the job ends. Empty means structured facts only; text here is passed as an instruction. {{facts}} may appear once and is replaced by the task facts.");
  return node("div", { class:"prompt-row" }, [
    node("div", { class:"prompt-top" }, [
      node("span", { class:"prompt-label" }, [
        document.createTextNode(settingLabel("access", key, definition)),
        node("span", { class:"prompt-key", text:`(${key})` }),
      ]),
      node("div", { class:"prompt-control" }, [area, length]),
    ]),
    node("p", { class:"prompt-hint", text:facts }),
  ]);
}
function accessFields(group) {
  const fragment = document.createDocumentFragment();
  for (const [key, definition] of Object.entries(group.fields)) {
    if (key === "allowlist") { fragment.append(allowlistField(definition)); continue; }
    // Prompt rows are rendered once, below, in a fixed order. Never render a
    // retired prompt, even if the loaded schema still lists it.
    if (key.endsWith("_prompt")) continue;
    const field = settingsField("access", key, definition);
    if (field) fragment.append(field);
  }
  for (const [key, definition] of PROMPT_ROWS) fragment.append(promptField(key, group.fields[key] || definition));
  return fragment;
}
function paintWhitelist() {
  if (!allowDraft) return;
  const rows = $("#whitelist-rows");
  if (allowDraft.length) {
    rows.replaceChildren(...allowDraft.map((id, index) => node("div", { class:"idrow" }, [
      node("span", { class:"v", text:id }),
      iconButton("x", say("移除", "Remove"), () => {
        allowDraft = allowDraft.filter((_, at) => at !== index);
        paintWhitelist();
      }, { danger:true }),
    ])));
  } else {
    rows.replaceChildren(node("p", { class:"none" }, [
      node("b", { text:say("还没有添加任何人", "Nobody added yet") }),
      node("span", { text:say("留空时所有人都能用", "Everyone can use it while empty") }),
    ]));
  }
  $("#whitelist-count").textContent = say(`${allowDraft.length} 个`, `${allowDraft.length} ids`);
  $("#whitelist-add").disabled = !splitIds($("#whitelist-input").value).length;
  const pending = splitIds($("#whitelist-bulk").value).length;
  $("#whitelist-import").textContent = say(`导入 ${pending} 个`, `Import ${pending}`);
  $("#whitelist-import").disabled = !pending;
  $("#whitelist-paste").hidden = !bulkOpen;
  $("#whitelist-bulk-toggle").textContent = bulkOpen ? say("收起", "Collapse") : say("批量粘贴", "Paste many");
}
function openWhitelist() {
  if (!config || busy) return;
  allowDraft = allowIds.slice(); bulkOpen = false;
  $("#whitelist-title").textContent = say("白名单列表", "Whitelist");
  $("#whitelist-input").placeholder = say("输入用户 ID，回车加入", "Type a user id, press Enter");
  $("#whitelist-add").textContent = say("加入", "Add");
  $("#whitelist-hint").textContent = say("多个 ID 用逗号或空格隔开也能一次加入", "Separate ids with commas or spaces to add several");
  $("#whitelist-bulk").placeholder = say("一行一个用户 ID", "One user id per line");
  $("#whitelist-bulk-note").textContent = say("空行忽略，重复的自动合并", "Blank lines ignored, duplicates merged");
  $("#whitelist-cancel").textContent = say("取消", "Cancel");
  $("#whitelist-save").textContent = say("保存改动", "Save changes");
  $("#close-whitelist").title = t("close"); $("#close-whitelist").setAttribute("aria-label", t("close"));
  $("#whitelist-input").value = ""; $("#whitelist-bulk").value = "";
  paintWhitelist();
  $("#whitelist-dialog").showModal();
  $("#whitelist-input").focus();
}
function closeWhitelist() {
  allowDraft = null; bulkOpen = false;
  if ($("#whitelist-dialog").open) $("#whitelist-dialog").close();
}
function addWhitelistIds(raw) {
  const next = [...new Set([...allowDraft, ...splitIds(raw)])];
  const added = next.length - allowDraft.length;
  allowDraft = next;
  return added;
}
function saveWhitelist() {
  if (!allowDraft || !config) return;
  allowIds = [...new Set(allowDraft)];
  config.config.access.allowlist = allowIds.slice();
  configDirty = true; setBusy(false);
  closeWhitelist(); renderSettings(); toast(say("白名单已更新", "Whitelist updated"));
}
$("#whitelist-add").onclick = () => {
  if (!allowDraft) return;
  addWhitelistIds($("#whitelist-input").value);
  $("#whitelist-input").value = "";
  paintWhitelist(); $("#whitelist-input").focus();
};
$("#whitelist-input").addEventListener("input", paintWhitelist);
$("#whitelist-input").addEventListener("keydown", event => {
  if (event.key !== "Enter" || event.isComposing) return;
  event.preventDefault();
  $("#whitelist-add").click();
});
$("#whitelist-bulk-toggle").onclick = () => {
  bulkOpen = !bulkOpen; paintWhitelist();
  if (bulkOpen) $("#whitelist-bulk").focus();
};
$("#whitelist-bulk").addEventListener("input", paintWhitelist);
$("#whitelist-import").onclick = () => {
  if (!allowDraft) return;
  const added = addWhitelistIds($("#whitelist-bulk").value);
  $("#whitelist-bulk").value = ""; bulkOpen = false;
  paintWhitelist(); toast(say(`已加入 ${added} 个`, `Added ${added}`));
};
$("#whitelist-cancel").onclick = closeWhitelist;
$("#close-whitelist").onclick = closeWhitelist;
$("#whitelist-save").onclick = saveWhitelist;
$("#whitelist-dialog").addEventListener("click", event => { if (event.target === $("#whitelist-dialog")) closeWhitelist(); });
$("#whitelist-dialog").addEventListener("cancel", () => { allowDraft = null; bulkOpen = false; });
/* The settings DOM is built per mount: the same section nodes go into the config
   dialog when it is open and into the 服务商 / 设置 tabs when it is not. Building
   fresh nodes keeps every listener on its own node and lets each surface own the
   controls it shows. */
function derivedFields(section, group) {
  // Read-only values (vibe defaults, director limits) are notes, not controls:
  // when the backend omits the key the note disappears with it.
  const fragment = document.createDocumentFragment();
  for (const [key, definition] of Object.entries(group.fields || {})) {
    if (!definition.readonly) continue;
    const value = config.config?.[section]?.[key];
    if (value === undefined || value === null || value === "") continue;
    fragment.append(node("p", { class:"field-hint", id:`config-${section}-${key}-note`,
      text:`${settingLabel(section, key, definition)}：${value}` }));
  }
  return fragment;
}
function aiUpscaleSettings() {
  const group = config.schema.ai_upscale;
  const values = config.config.ai_upscale;
  if (!group?.fields || !values) return null;
  const fields = Object.entries(group.fields).map(([key, { show_if, ...definition }]) => {
    const field = settingsField("ai_upscale", key, definition);
    if (show_if?.backend) {
      field.dataset.upscaleBackend = show_if.backend;
      setHidden(field, values.backend !== show_if.backend);
    }
    return field;
  });
  const block = settingsBlock("ai-upscale", say("AI 超分", "AI Upscaling"), null,
    node("div", { class:"settings-body" }, fields));
  block.classList.add("ai-upscale-settings");
  return block;
}
function buildSettings(mode) {
  syncSettingsState();
  // The dialog and the settings tab share one tree: the image interfaces are
  // connection fields, so they render inside the connection section there.
  const groups = [];
  for (const [section, group, storage] of settingGroups(config.schema)) {
    if (group.type !== "section") continue;
    const groupName = locale === "zh" ? group.name : group.locales?.[locale]?.name || t(section);
    const body = [];
    if (section === "connection") body.push(connectionSection(mode !== "settings"));
    else if (section === "access") body.push(accessFields(group));
    else {
      for (const [key, definition] of Object.entries(group.fields)) {
        const field = settingsField(storage, key, definition);
        if (field) body.push(field);
      }
      if (mode === "dialog") body.push(derivedFields(storage, group));
      if (section === "image") {
        const block = aiUpscaleSettings();
        if (block) body.push(block);
      }
    }
    if (mode === "settings") {
      const wasOpen = settingOpen.get(section) ?? false;
      const details = node("details", { class:"settings-group", open:wasOpen, data:{ section } }, [node("summary", {}, [icon("chevron-down"), document.createTextNode(groupName)])]);
      details.addEventListener("toggle", () => { settingOpen.set(section, details.open); });
      // One card per section; the short fields share three columns and long
      // text boxes take the full row.
      details.append(node("div", { class:"settings-body" }, body));
      groups.push(details);
    } else {
      groups.push(node("section", { class:`settings-group flat`, data:{ section } }, [
        node("h3", { class:"settings-title", text:groupName }),
        ...body,
      ]));
    }
  }
  return groups;
}
function mountSettings() {
  if (!config) return;
  const embedded = Boolean($("#config-dialog").open);
  if (embedded) {
    // The Kira dialog and the WebUI settings tab share one renderer, so a field
    // added on either side shows up in both.
    $("#settings-host").replaceChildren();
    $("#config-view").replaceChildren(...buildSettings("dialog"));
  } else {
    $("#config-view").replaceChildren();
    $("#settings-host").replaceChildren(...buildSettings("settings"));
    renderDerivedHints();
  }
  icons($("#config-view")); icons($("#settings-host"));
  renderSettingsStatus();
}
function renderDerivedHints() {
  const hints = [];
  if (config?.schema) for (const [section, group] of Object.entries(config.schema)) {
    if (group.type === "section" && group.fields) hints.push(...derivedFields(section, group).childNodes);
  }
  $("#settings-derived").replaceChildren(...hints);
  setHidden($("#settings-derived"), !hints.length);
}
function renderSettings() { mountSettings(); }
function renderSettingsStatus() {
  if (!config) { setText($("#settings-status"), ""); return; }
  setText($("#settings-status"), configDirty ? say("有未保存的改动", "Unsaved changes") : "");
}
function onSettingInput(event) {
  const control = event.target, { section, setting, type } = control.dataset;
  if (!setting || busy || control.dataset.readonly) return;
  config.config[section][setting] = type === "switch" ? control.checked : type === "list" ? control.value.split("\n").map(item => item.trim()).filter(Boolean)
    : ["float", "integer"].includes(type) ? (control.value === "" ? null : Number(control.value)) : control.value;
  if (section === "upload" && ["backend", "format"].includes(setting)) {
    settingOpen.set("upload", true);
    mountSettings();
  }
  if (section === "ai_upscale" && setting === "backend") {
    for (const field of control.closest(".ai-upscale-settings").querySelectorAll("[data-upscale-backend]")) {
      setHidden(field, field.dataset.upscaleBackend !== control.value);
    }
  }
  configDirty = true; setBusy(false); renderSettingsStatus();
}
for (const host of ["#config-view", "#settings-host"]) $(host).addEventListener("input", onSettingInput);
async function loadSettings() {
  if (busy || (configDirty && !await confirm(t("discard"), t("discardMessage")))) return;
  setBusy(true); configError();
  try {
    const [payload] = await Promise.all([request("/config"), refreshProviders()]);
    config = payload; configDirty = false; mountSettings(); renderOverview();
  } catch (exc) { configError(exc.message); }
  finally { busy = false; render(); }
}
async function saveSettings({ close = true, quiet = false } = {}) {
  if (busy || !config) return false;
  if (!configDirty) { if (!quiet) toast(t("saved")); return true; }
  const wrong = connections.find(badAddress);
  if (wrong) {
    configError(say(`${wrong.name || wrong.id} 的接口地址要以 /v1、/native 或 /ai 结尾`,
      `${wrong.name || wrong.id} needs an address ending in /v1, /native or /ai`));
    return false;
  }
  if (config.active_tasks && !await confirm(t("configReload"), t("configReloadMessage"))) return false;
  const embedded = Boolean($("#config-dialog").open);
  setBusy(true); configError();
  try {
    config = await request("/config", { method:"PUT", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ revision:config.revision, config:config.config, allow_reload:!!config.active_tasks }) });
    configDirty = false; mountSettings(); renderOverview();
    if (embedded && close) $("#config-dialog").close();
    if (!quiet) toast(t("saved"));
    return true;
  } catch (exc) { configError(exc.message); return false; }
  finally { busy = false; render(); }
}
// The save button inside a connection only has to keep the connection fields,
// so it stays where the user is editing instead of closing the dialog.
async function saveConnections() {
  return saveSettings({ close: false });
}
let connectionSaveTimer = 0;
function scheduleConnectionSave() {
  if (!config) return;
  clearTimeout(connectionSaveTimer);
  // Adding, deleting or reordering a connection should stick without walking
  // back to the page-level save, but a config reload would cut a drawing in
  // half, so the quiet save asks the backend to refuse while tasks run.
  connectionSaveTimer = setTimeout(() => { void saveConnectionsQuietly(); }, 600);
}
async function saveConnectionsQuietly() {
  if (busy || !config || !configDirty) return;
  // A background save must not slip a half-typed address past the check the
  // save button makes; the draft stays dirty until the user fixes it.
  if (connections.some(badAddress)) return;
  setBusy(true); configError();
  try {
    config = await request("/config", { method:"PUT", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ revision:config.revision, config:config.config, allow_reload:false }) });
    configDirty = false; mountSettings(); renderOverview();
  } catch (exc) {
    configError(exc.status === 409
      ? say("有任务在画，连接改动等这些任务结束再点保存", "A drawing is running; save the connection changes once it finishes")
      : exc.message);
  } finally { busy = false; render(); }
}
function configError(message = "") {
  $("#config-error").textContent = message; $("#config-error").hidden = !message;
  setText($("#settings-status"), message);
}
// Kira opens the settings inside the host dialog, so the dialog needs its own
// opener once the gear leaves the page header.
function openConfigDialog() {
  settingOpen.clear();
  blockOpen.clear();
  openConnection = "";
  $("#config-dialog").showModal();
  mountSettings();
  return loadSettings();
}
// Kira can still open the dialog from the host, but the page no longer has a
// gear of its own, so the binding is optional.
if ($("#open-config")) $("#open-config").onclick = openConfigDialog;
$("#close-config").onclick = () => { if (!busy) $("#config-dialog").close(); };
$("#config-dialog").addEventListener("cancel", event => { if (busy) event.preventDefault(); });
$("#config-dialog").addEventListener("click", event => {
  if (!busy && event.target === $("#config-dialog")) $("#config-dialog").close();
});
// Leaving the dialog re-mounts the same sections in the two tabs, so an edit
// made here is visible there without another request.
$("#config-dialog").addEventListener("close", () => { if (config) mountSettings(); });
$("#reload-config").onclick = loadSettings; $("#save-config").onclick = saveSettings;
$("#settings-reload").onclick = loadSettings; $("#settings-save").onclick = saveSettings;
for (const control of filterButtons) control.onclick = () => {
  if (busy) return; filter = control.dataset.filter; selected.clear(); query = ""; page = 1; $("#search").value = "";
  for (const item of filterButtons) setAttr(item, "aria-pressed", String(item === control));
  refresh();
};
for (const control of layoutButtons) control.onclick = () => {
  layout = control.dataset.layout;
  for (const item of layoutButtons) setAttr(item, "aria-pressed", String(item === control));
  render();
};
// Typing is debounced (~150 ms) so a word typed at speed costs one request and
// one render instead of eight; Enter applies the pending text immediately, so
// the keyboard path never waits for the timer.
let searchTimer = 0;
function applySearch() {
  clearTimeout(searchTimer); searchTimer = 0;
  const value = $("#search").value;
  if (value === query) return;
  query = value; page = 1; refresh();
}
$("#search").oninput = event => {
  const value = event.target.value;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { searchTimer = 0; query = value; page = 1; refresh(); }, 150);
};
$("#search").addEventListener("keydown", event => {
  if (event.key === "Enter") { event.preventDefault(); applySearch(); }
  else if (event.key === "Escape" && !event.isComposing && event.target.value) {
    event.preventDefault(); event.target.value = ""; applySearch();
  }
});
$("#add").onclick = () => openEditor(); $("#empty-add").onclick = () => openEditor();
$("#favorites-only").onclick = () => {
  favoritesOnly = !favoritesOnly; page = 1;
  galleryMode = favoritesOnly ? "favorites" : "all";
  $("#favorites-only").setAttribute("aria-pressed", String(favoritesOnly));
  refresh();
};
let exportIds = null;
function openExportMenu(anchor, ids) {
  exportIds = ids?.length ? ids : null;
  const menu = $("#export-menu"), box = anchor.getBoundingClientRect();
  menu.hidden = false;
  const width = menu.offsetWidth || 200, height = menu.offsetHeight || 80;
  menu.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - width - 8))}px`;
  menu.style.top = `${Math.max(8, box.top - height - 8)}px`;
}
function closeExportMenu() { $("#export-menu").hidden = true; exportIds = null; }
$("#export").onclick = () => openExportMenu($("#export"), null);
$("#export-menu").addEventListener("click", event => {
  const option = event.target.closest("[data-export]");
  if (!option) return;
  const ids = exportIds;
  const options = { bare: option.dataset.export === "bare" };
  if (ids) options.ids = ids;
  void beginExport("presets", `nai-studio-presets.${options.bare ? "json" : "zip"}`, options);
  closeExportMenu();
});
document.addEventListener("click", event => {
  if (!$("#export-menu").hidden && !event.target.closest("#export-menu") && !event.target.closest("#export, #bulk-export")) closeExportMenu();
});
// "/" focuses search from anywhere outside a field or an open dialog; Escape
// closes the export menu (the search box handles its own Escape while focused).
document.addEventListener("keydown", event => {
  if (event.isComposing) return;
  if (event.key === "Escape") { closeExportMenu(); return; }
  if (event.key !== "/" || event.metaKey || event.ctrlKey || event.altKey) return;
  if (document.querySelector("dialog[open]")) return;
  const active = document.activeElement;
  if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.tagName === "SELECT" || active.isContentEditable)) return;
  event.preventDefault();
  $("#search").focus(); $("#search").select();
});
let importFile = null;
$("#import").onclick = () => {
  importFile = null; $("#import-file-name").textContent = "";
  $("#import-error").textContent = ""; $("#import-dialog").showModal();
};
$("#file-import").onclick = () => $("#import-file").click();
$("#import-file").onchange = event => {
  const file = event.target.files[0]; event.target.value = "";
  if (!file) return;
  if (file.size > 256 * 1024 * 1024) {
    importFile = null; $("#import-file-name").textContent = "";
    $("#import-error").textContent = t("transferPresetFileLarge"); return;
  }
  importFile = file; $("#import-text").value = ""; $("#import-error").textContent = "";
  $("#import-file-name").textContent = file.name;
};
$("#import-text").addEventListener("input", () => {
  if (!importFile) return;
  importFile = null; $("#import-file-name").textContent = "";
});
$("#confirm-import").onclick = async () => {
  if (busy) return;
  $("#import-error").textContent = "";
  if (importFile) {
    const file = importFile;
    try {
      await transferClient.startUpload({
        kind:"presets", file, filename:file.name,
        options:{ replace:false, default_model:$("#import-model").value },
      });
      importFile = null; $("#import-file-name").textContent = "";
      $("#import-dialog").close(); transferController.open();
      toast(t("transferStarted"));
    } catch (exc) { $("#import-error").textContent = exc.message; }
    return;
  }
  try {
    const imported = importDocument(JSON.parse($("#import-text").value), $("#import-model").value);
    setBusy(true);
    await request("/presets/import", {
      method:"POST", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ document: imported }),
    });
    busy = false;
    query = ""; page = 1; $("#search").value = ""; category = "all";
    $("#import-dialog").close(); toast(t("importDone"));
    await load();
  } catch (exc) { $("#import-error").textContent = words[locale][`invalid_${exc.message}`] || t("invalid_import"); }
  finally { setBusy(false); }
};
$("#import-folder").onclick = async () => {
  if (busy) return;
  const path = $("#import-path").value.trim();
  $("#import-error").textContent = "";
  if (!path) { $("#import-error").textContent = t("needFolder"); return; }
  $("#import-status").textContent = t("importing");
  setBusy(true);
  try {
    const result = await request("/presets/import-folder", {
      method:"POST", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ path, replace:$("#import-replace").checked, rename_duplicates:$("#import-rename").checked }),
    });
    $("#import-status").textContent = `${t("imported")} ${result.presets + result.fragments} · ${result.copied} ${t("previews")}`;
    busy = false;
    await load();
  } catch (exc) { $("#import-error").textContent = exc.message; $("#import-status").textContent = ""; }
  finally { setBusy(false); }
};
window.addEventListener("beforeunload", event => { if (configDirty) { event.preventDefault(); event.returnValue = ""; } });
window.addEventListener("message", event => {
  if (event.source !== window.parent || event.origin !== location.origin || event.data?.channel !== "kira-plugin-page" || event.data.kind !== "context") return;
  document.documentElement.dataset.theme = event.data.context.isDark ? "dark" : "light";
  const next = String(event.data.context.locale).startsWith("en") ? "en" : "zh";
  if (next !== locale) { locale = next; bumpCache(); renderSettings(); render(); }
});
/* ---- Prompt chips -------------------------------------------------------- */
/* The chips are a view over the textarea, never a second source of truth: each
   edit writes joinTags(tags) back into the field and fires `input`, so the form
   save path still reads exactly one string. */
function syncTagLock(control) {
  const chips = document.getElementById(`edit-${control.dataset.key}-chips`);
  if (!chips) return;
  chips.classList.toggle("locked", control.disabled);
  chips.setAttribute("aria-disabled", String(control.disabled));
}
function attachTagEditor(field, control) {
  const key = control.dataset.key;
  const wrap = node("div", { class:"tag-editor", data:{ tagEditor:key } });
  const mode = node("button", { type:"button", class:"tag-mode", id:`edit-${key}-mode`, "aria-pressed":"true" }, [node("span", { text:"纯文本" })]);
  const count = node("span", { class:"tag-count" });
  const tip = node("span", { text:"点选标签，Delete 删除，[ / ] 调权重" });
  const chips = node("div", { class:"tag-chips", id:`edit-${key}-chips`, role:"listbox",
    "aria-label": key === "artist_prompt" ? "提示词标签" : "负面提示词标签", tabindex:"0" });
  wrap.append(node("div", { class:"tag-tools" }, [mode, count, tip]), chips);
  control.parentElement.insertBefore(wrap, control);
  control.classList.add("tag-source");
  control.hidden = true;
  let tags = splitTags(control.value), selected = -1, plain = false;

  const write = () => {
    control.value = joinTags(tags);
    control.dispatchEvent(new Event("input", { bubbles:true }));
  };
  const paint = () => {
    count.textContent = `${tags.length} 个标签`;
    chips.classList.toggle("locked", control.disabled);
    chips.replaceChildren(...tags.map((tag, index) => node("button", {
      type:"button", role:"option", title:tag.raw,
      "aria-selected":String(index === selected),
      class:`tag-chip${tag.random ? " random" : ""}${tag.body ? "" : " empty"}`,
      data:{ index:String(index) },
    }, [
      node("span", { class:"b", text:tag.body || "空" }),
      node("span", { class:"w", text:tag.random ? "随机" : String(tagWeight(tag)) }),
    ])));
  };
  const choose = index => { selected = index; paint(); };

  chips.addEventListener("click", event => {
    if (control.disabled) return;
    const chip = event.target.closest(".tag-chip");
    if (!chip) return;
    choose(Number(chip.dataset.index)); chips.focus();
  });
  chips.addEventListener("keydown", event => {
    if (control.disabled || event.isComposing) return;
    if (event.key === "Delete" || event.key === "Backspace") {
      if (selected < 0) return;
      event.preventDefault();
      tags = dropTag(tags, selected);
      selected = Math.min(selected, tags.length - 1);
      write(); paint(); return;
    }
    if (event.key === "[" || event.key === "]") {
      if (selected < 0) return;
      event.preventDefault();
      const delta = event.key === "]" ? 0.05 : -0.05;
      tags = tags.map((tag, index) => index === selected ? bumpTagWeight(tag, delta) : tag);
      write(); paint(); return;
    }
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      if (!tags.length) return;
      event.preventDefault();
      choose((selected + (event.key === "ArrowRight" ? 1 : -1) + tags.length) % tags.length);
    }
  });
  mode.addEventListener("click", () => {
    plain = !plain;
    mode.setAttribute("aria-pressed", String(!plain));
    mode.querySelector("span").textContent = plain ? "标签" : "纯文本";
    chips.hidden = plain;
    control.hidden = !plain;
    if (plain) { control.focus(); return; }
    tags = splitTags(control.value); selected = -1; paint();
  });
  paint();
  return wrap;
}

/* ---- Workbench tabs ------------------------------------------------------ */
// The five tabs are the bar's nav items. `aria-selected` is what the tab role
// requires; `aria-current="page"` keys the highlight in the bar.
const tabButtons = [...document.querySelectorAll("#tab-bar [data-tab]")];
const tabPanels = [...document.querySelectorAll(".tab-panel")];
// Every tab names itself in its own panel head now, so the chrome only keeps
// the version in the bar and the preset-only controls where they belong.
const paintChrome = () => {
  // The bar carries the manifest version as soon as /config answers.
  setText($("#version"), config?.version ? `v${config.version}` : "");
};
function setTab(name) {
  const previous = activeTab;
  activeTab = nextTab(activeTab, name);
  if (activeTab !== previous) {
    thumbnails.watch([]);
    if (previous === "presets") stopPagePrefetch();
  }
  for (const button of tabButtons) {
    const current = button.dataset.tab === activeTab;
    setAttr(button, "aria-selected", String(current));
    if (current) setAttr(button, "aria-current", "page");
    else if (button.hasAttribute("aria-current")) button.removeAttribute("aria-current");
  }
  for (const panel of tabPanels) if (panel) setHidden(panel, panel.id !== `tab-${activeTab}`);
  paintChrome();
  if (activeTab === "gallery") {
    view = "gallery"; $("#library-view").hidden = true; $("#gallery-view").hidden = false; renderGalleryView();
  } else if (activeTab === "presets") {
    view = "presets"; $("#library-view").hidden = recipeView; $("#recipe-view").hidden = !recipeView;
    $("#text-preset-controls").hidden = recipeView; $("#gallery-view").hidden = true;
    if (recipeView) { recipeController.load(); backupController.load(); }
    else { renderLibrary(); prefetchSoon(); }
  } else if (activeTab === "assets") assetController.load();
  else if (activeTab === "overview") renderOverview();
  else if (activeTab === "tasks") loadTasks();
  else if (!config) loadSettings();
  else {
    // Paint the card from the data in hand, then refresh the counters: the tab
    // is the place people open to check connection health.
    mountSettings();
    void refreshProviders();
  }
}
function setLibraryKind(useRecipes) {
  if (busy) return;
  recipeView = useRecipes;
  setAttr($("#library-kind-text"), "aria-pressed", String(!recipeView));
  setAttr($("#library-kind-recipes"), "aria-pressed", String(recipeView));
  $("#library-view").hidden = recipeView; $("#recipe-view").hidden = !recipeView;
  $("#text-preset-controls").hidden = recipeView;
  if (recipeView) { thumbnails.watch([]); stopPagePrefetch(); recipeController.load(); backupController.load(); }
  else { renderLibrary(); prefetchSoon(); }
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { thumbnails.watch([]); stopPagePrefetch(); }
  else if (activeTab === "gallery") renderGalleryView();
  else if (activeTab === "presets" && !recipeView) { renderLibrary(); prefetchSoon(); }
});
$("#library-kind-text").onclick = () => setLibraryKind(false);
$("#library-kind-recipes").onclick = () => setLibraryKind(true);
for (const button of tabButtons) button.onclick = () => setTab(button.dataset.tab);
$("#tab-bar").addEventListener("keydown", event => {
  // The rail is vertical on desktop and horizontal under 900px, so both axis
  // pairs move to the next tab.
  const forward = event.key === "ArrowDown" || event.key === "ArrowRight";
  const back = event.key === "ArrowUp" || event.key === "ArrowLeft";
  if (!forward && !back) return;
  event.preventDefault();
  const index = tabButtons.findIndex(button => button.dataset.tab === activeTab);
  const next = tabButtons[(index + (forward ? 1 : -1) + tabButtons.length) % tabButtons.length];
  setTab(next.dataset.tab); next.focus();
});
$("#overview-open-providers").onclick = () => setTab("settings");
$("#overview-open-tasks").onclick = () => setTab("tasks");

/* ---- Overview ------------------------------------------------------------ */
// Everything here reads state that is already loaded: `health` from /providers,
// `config.active_tasks` from /config and the gallery page for recent history.
function overviewHealth() {
  if (!config) return [];
  return loadConnections(config.config?.connection?.connections)
    .map(item => ({ id:item.id, name:item.name || item.id, entry:health.map?.[item.id] }));
}
const MODEL_SHORT = {
  "nai-diffusion-4-5-full": "NAI 4.5",
  "nai-diffusion-4-5-curated": "NAI 4.5C",
  "nai-diffusion-5-full": "NAI 5",
  "nai-diffusion-5-curated": "NAI 5C",
  "nai-diffusion-5-full-medium": "NAI 5 Medium",
};
function galleryModelName(model) {
  const value = String(model || "");
  return MODEL_SHORT[value] || value.replace("nai-diffusion-", "NAI ") || "—";
}
function renderOverview() {
  const rows = overviewHealth(), list = $("#overview-health-list");
  const now = health.now || Math.floor(Date.now() / 1000);
  const healthy = rows.filter(row => healthTone(row.entry, now) === "ok").length;
  const cooling = rows.filter(row => healthTone(row.entry, now) === "warn").length;
  if (!rows.length) {
    list.replaceChildren(node("p", { class:"field-hint", text:providersOk ? "还没有配置连接" : "暂时读不到接口状态" }));
  } else {
    list.replaceChildren(...rows.map(row => {
      const stats = statsOf(row);
      const meta = !providersOk ? say("暂时读不到接口状态", "Provider status is unavailable right now")
        : stats.known ? `${say("成功", "Success")} ${stats.successes}/${stats.attempts} · ${stats.rate}`
        : say("还没有出图记录", "No generations yet");
      const p50 = stats.p50 === "—" ? "" : stats.p50;
      return node("div", { class:"health-row", title:stats.lastError || meta }, [
        node("span", { class:`dot ${providersOk ? healthTone(row.entry, now) : "off"}` }),
        node("span", { class:"nm", text:row.name }),
        node("span", { class:"meta", text:meta }),
        // Label and value sit in their own cells so both edges of the column line up.
        node("span", { class:"lat" }, [
          node("span", { class:"lat-k", text:p50 ? "P50" : "" }),
          node("span", { class:"lat-v", text:p50 }),
        ]),
      ]);
    }));
    if (!providersOk) {
      const retry = retryControl(say("重新读取接口状态", "Read provider status again"), "icon-button icon-small");
      retry.classList.add("health-retry");
      list.append(retry);
    }
  }
  setText($("#overview-health-note"), providersOk ? `${healthy}/${rows.length} 可用` : "不可用");
  setText($("#overview-providers-value"), rows.length ? `${rows.length} 家` : "—");
  setText($("#overview-providers-foot"), rows.length
    ? `${healthy} 健康${cooling ? ` · ${cooling} 冷却` : ""}`
    : "还没有配置连接");
  setText($("#overview-queue-value"), config?.config?.queue?.capacity == null ? "—" : String(config.config.queue.capacity));
  setText($("#overview-queue-foot"), `预设 ${data.presets.length} 个 · 分类 ${data.fragments.length} 个`);
  const total = gallery.total ?? gallery.items.length;
  setText($("#overview-gallery-value"), `${total} 张`);
  setText($("#overview-gallery-foot"), `收藏 ${gallery.items.filter(item => item.favorite).length} 张 · 当前显示 ${gallery.items.length} 张`);
  setText($("#overview-health-value"), providersOk ? "正常" : "未就绪");
  setText($("#overview-health-foot"), config?.version ? `版本 ${config.version}` : "版本未知");
  setText($("#version"), config?.version ? `v${config.version}` : "");
  const recent = $("#overview-recent-list");
  const latest = gallery.items.slice(0, 6);
  if (!latest.length) {
    recent.replaceChildren(node("p", { class:"field-hint", text:"还没有画过图" }));
  } else {
    recent.replaceChildren(...latest.map(item => node("div", { class:"recent-row" }, [
      node("span", { class:"rp", text:String(item.prompt || "（没有提示词）").slice(0, 48) }),
      node("span", { class:"rm", text:galleryModelName(item.model) }),
    ])));
  }
}

/* ---- Tasks --------------------------------------------------------------- */
// Read-only. The queue lives on the plugin side, so this asks /tasks for the
// running count, the queue and the newest jobs; nothing here can start or stop
// a generation, and the chat remains the place a job is described.
const STATE_LABEL = {
  queued: "排队中",
  preparing: "准备中",
  requesting: "请求中",
  uncertain: "结果不明",
  ready: "待发送",
  sending: "发送中",
  send_uncertain: "发送不明",
  done: "已完成",
  failed: "失败",
  cancelled: "已取消",
};
let tasks = null;
async function loadTasks() {
  try {
    tasks = await request("/tasks", { cache:"no-store" });
  } catch (exc) {
    tasks = null;
    toast(String(exc.message || exc));
  }
  renderTasks();
}
function stateTone(state) {
  if (state === "done") return "ok";
  if (["failed", "cancelled", "uncertain", "send_uncertain"].includes(state)) return "bad";
  if (["queued", "preparing", "requesting", "ready", "sending"].includes(state)) return "warn";
  return "";
}
// The queue overview sends no per-row duration yet; when a later build adds
// `elapsed` (seconds) or the start/finish pair the job record already keeps,
// the row shows it instead of staying silent.
function taskElapsed(item) {
  const span = Number(item.elapsed) || (Number(item.finished) > Number(item.started) ? Number(item.finished) - Number(item.started) : 0);
  if (!Number.isFinite(span) || span <= 0) return "";
  return `${span >= 10 ? Math.round(span) : span.toFixed(1)} 秒`;
}
function renderTasks() {
  const active = tasks ? tasks.running : config ? Number(config.active_tasks ?? 0) : null;
  setText($("#task-running"), active === null ? "—" : String(active));
  setText($("#task-queued"), tasks ? String(tasks.queued) : "—");
  const capacity = tasks?.capacity ?? config?.config?.queue?.capacity;
  setText($("#task-capacity"), capacity === undefined || capacity === null ? "—" : String(capacity));
  setText($("#task-seconds"), tasks?.seconds ? `${tasks.seconds} 秒` : "—");
  const rows = tasks?.recent || gallery.items.slice(0, 8).map(item => ({ ...item, state:"done" }));
  setHidden($("#task-empty"), rows.length > 0);
  $("#task-list").replaceChildren(...rows.map(item => {
    const state = STATE_LABEL[item.state] || item.state || "—";
    const meta = [
      item.model ? galleryModelName(item.model) : "",
      item.preset ? `${say("预设", "Preset")} ${item.preset}` : "",
      item.provider ? connName(item.provider, item.provider_name) : item.fallback_from ? connName(item.fallback_from, item.fallback_from_name) : "",
      taskElapsed(item),
      item.waiting ? say(`前面还有 ${item.waiting} 个`, `${item.waiting} ahead`) : "",
    ].filter(Boolean);
    if (Number(item.attempts) > 0) meta.push(say("自动重试 " + item.attempts + "/" + item.attempts_max, "Auto retry " + item.attempts + "/" + item.attempts_max));
    if (item.retried_as) meta.push(say("已重新排队", "Queued again"));
    const notes = [typeof item.error === "string" ? item.error : "", ...(Array.isArray(item.notes) ? item.notes.filter(value => typeof value === "string") : [])].filter(Boolean);
    const actions = taskActions(item).map(action => node("button", {
      type:"button", class:action === "retry" ? "danger" : "", text:taskActionLabel(action, locale),
      data:{ taskAction:action, taskId:item.id }, disabled:busy || taskController.isPending(),
      onclick:() => taskController.resolve(item, action),
    }));
    return node("div", { class:"task-row", data:{ state:item.state || "" } }, [
      node("span", { class:"t", text:fmtTime(item.created) }),
      node("div", { class:"task-main" }, [
        node("span", { class:"p", text:item.prompt || say("（无提示词）", "(no prompt)"), title:item.prompt || "" }),
        node("span", { class:"m", text:meta.join(" · ") }),
        ...(notes.length ? [node("details", { class:"task-details" }, [
          node("summary", { text:say("失败原因与换家记录", "Errors and fallback notes") }),
          node("div", { class:"task-notes", text:notes.join("\n") }),
        ])] : []),
        ...(actions.length ? [node("div", { class:"task-actions" }, actions)] : []),
      ]),
      node("span", { class:`tag ${stateTone(item.state)}`, text:state }),
    ]);
  }));
}
$("#task-reload").onclick = () => loadTasks();

/* ---- Gallery reference --------------------------------------------------- */
/* No HTTP route submits a generation, so both the one-click action and the
   dialog end in the clipboard: the sentence is what the user pastes next to the
   image in chat. The dialog only edits that same line. */
let refItem = null, refMode = "style";
function refSentence() {
  return referenceLine({ mode:refMode, strength:Number($("#ref-strength").value) || 0.6, sentence:$("#ref-sentence").value });
}
function paintReference() {
  $("#ref-strength-value").textContent = String(Number($("#ref-strength").value) || 0.6);
  for (const button of document.querySelectorAll("#ref-modes [data-ref-mode]")) {
    setAttr(button, "aria-pressed", String(button.dataset.refMode === refMode));
  }
  $("#ref-preview").textContent = refSentence();
}
function openReference(item, edit) {
  refItem = item; refMode = "style";
  $("#ref-sentence").value = item.prompt || "";
  $("#ref-strength").value = "0.6";
  paintReference();
  if (!edit) { copy(refSentence()); return; }
  $("#ref-dialog").showModal();
  $("#ref-sentence").focus();
  icons($("#ref-dialog"));
}
$("#ref-modes").addEventListener("click", event => {
  const button = event.target.closest("[data-ref-mode]"); if (!button) return;
  refMode = button.dataset.refMode; paintReference();
});
$("#ref-strength").addEventListener("input", paintReference);
$("#ref-sentence").addEventListener("input", paintReference);
$("#ref-copy").onclick = () => { if (refItem) copy(refSentence()); };
$("#ref-cancel").onclick = () => $("#ref-dialog").close();
$("#close-ref").onclick = () => $("#ref-dialog").close();
$("#ref-dialog").addEventListener("click", event => { if (event.target === $("#ref-dialog")) $("#ref-dialog").close(); });
$("#image-reference").onclick = () => { if (viewer?.reference) openReference(viewer.reference, true); };
$("#image-reroll").onclick = () => {
  if (viewer?.reference) sendSentence(gallerySendLine("reroll", viewer.reference));
};
$("#image-precise").onclick = () => {
  if (viewer?.reference) sendSentence(gallerySendLine("precise", viewer.reference));
};
$("#image-mask").onclick = () => { if (viewer?.reference) openMask(viewer.reference); };

if (window.parent !== window) window.parent.postMessage({ channel:"kira-plugin-page", kind:"ready" }, location.origin);
setTab("overview");
render(); load();
void transferController.init();




