const ACTIONS = ["adopt", "retry", "drop"];
const ID = /^[a-f0-9]{32}$/;

// 按服务器给出的可用动作显示；权限与状态仍由后端在执行前重新检查。
export function taskActions(item) {
  if (!item || typeof item.id !== "string" || !ID.test(item.id)) return [];
  return ACTIONS.filter(action => item["can_" + action] === true);
}

export function taskActionLabel(action, language = "zh") {
  const labels = language === "en"
    ? { adopt: "Resend saved image", retry: "Generate again", drop: "Mark abandoned" }
    : { adopt: "补发已有图片", retry: "重新画一张", drop: "标记放弃" };
  return labels[action] || "";
}

export function taskConfirmation(action, language = "zh") {
  if (!ACTIONS.includes(action)) throw new Error("任务操作无效");
  const messages = language === "en" ? {
    adopt: "Only resend the image already saved. No generation and no additional image charge. The previous send may already have arrived.",
    retry: "Generate once again with the original seed and parameters. The previous request may already have been charged; this request can be charged again. Continue?",
    drop: "Mark this task abandoned. The saved image and original task are kept; nothing is deleted.",
  } : {
    adopt: "只补发已经保存的图片，不重新生成，也不再花绘图额度。上一次发送结果不明，聊天里可能已经收到过这张图。",
    retry: "按原来的种子和参数重新画一张。上一单可能已经扣费，这一单可能再次扣费。确认还要重新画吗？",
    drop: "只把这条任务标记为放弃，已有图片和原任务都保留，不删除文件。",
  };
  return { title: taskActionLabel(action, language), message: messages[action] };
}

function replyRow(value, id, action) {
  if (!value || value.action !== action || !Array.isArray(value.results) || value.results.length !== 1) {
    throw new Error("任务响应格式无效，请刷新后核对状态；不会自动重发");
  }
  const row = value.results[0];
  if (!row || row.id !== id || typeof row.ok !== "boolean") {
    throw new Error("任务响应格式无效，请刷新后核对状态；不会自动重发");
  }
  if (!row.ok) throw new Error(row.message || "任务没有处理成功，请刷新后查看原因");
  if (action === "retry" && (typeof row.new_id !== "string" || !ID.test(row.new_id))) {
    throw new Error("没有收到新任务编号，请刷新核对；不会自动再排一单");
  }
  return row;
}

function resultLine(action, row, language) {
  if (language === "en") {
    if (action === "retry") return row.already ? "Already queued; no duplicate request." : "Queued once again. This generation may be charged.";
    if (action === "adopt") return row.already ? "Already resent; no duplicate send." : "Saved image resent; no generation.";
    return "Marked abandoned. The image is kept.";
  }
  if (action === "retry") return row.already ? "已经重新排队，没有重复提交" : "已经重新排队画一张，这次可能再次计费";
  if (action === "adopt") return row.already ? "已经补发，没有重复发送" : "已有图片已补发，没有重新生成";
  return "已标记放弃，原图仍然保留";
}

// 确认弹窗与请求使用同一把前端锁。未知结果不自动重复 POST，后端另有持久防重。
export function createTaskController({ request, confirm, onState = () => {}, onResult = () => {}, reload = async () => {}, isBusy = () => false, language = () => "zh" }) {
  let pending = false;
  async function resolve(item, action) {
    if (pending || isBusy() || !taskActions(item).includes(action)) return false;
    const id = item.id;
    pending = true;
    try {
      onState(true, "confirm");
      const question = taskConfirmation(action, language());
      if (await confirm(question.title, question.message) !== true) return false;
      onState(true, "request");
      const value = await request("/tasks/resolve", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids: [id], action, confirm: action === "retry" }),
        timeout: action === "adopt" ? 130000 : 120000,
      });
      const row = replyRow(value, id, action);
      onResult(resultLine(action, row, language()), false);
      await reload();
      return row;
    } catch (error) {
      onResult(String(error.message || error) + (language() === "en" ? " Check the refreshed task list; no automatic replay." : "；请刷新任务列表核对，没有自动重发"), true);
      try { await reload(); } catch (_) { /* 刷新失败不重新执行操作。 */ }
      return false;
    } finally {
      pending = false;
      onState(false, "done");
    }
  }
  return { resolve, isPending: () => pending };
}
