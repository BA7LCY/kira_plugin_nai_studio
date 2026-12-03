"""框架无关的入队应用服务；请求快照仅属于本次调用。"""

from __future__ import annotations

import copy

from .fragment_service import PreparedFragments, validate_fragment_jobs
from .invocation import InvocationContext
from .ports import JobQueue


class SubmissionService:
    """在真实队列边界校验归属，不缓存权限或共享任务草稿。"""

    def __init__(self, queue: JobQueue):
        self.queue = queue

    def submit(self, context: InvocationContext, jobs: list[dict], *, fragment_plan: PreparedFragments | None = None) -> list[str]:
        if not isinstance(context, InvocationContext):
            raise ValueError("缺少可信调用上下文")
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("本次没有可提交的图片任务")
        if not context.delivery.session_id:
            raise ValueError("无法确认收图聊天，本次没有提交图片")
        # 每张图独立保存，避免复用的 target 或 request 被后续草稿改写。
        snapshot = [copy.deepcopy(job) for job in jobs]
        for job in snapshot:
            if not isinstance(job, dict):
                raise ValueError("图片任务格式无效")
            target = job.get("target")
            sender = target.get("sender") if isinstance(target, dict) else None
            if (
                job.get("owner") != context.caller.owner
                or job.get("sid") != context.delivery.sid
                or not isinstance(sender, dict)
                or sender.get("user_id") != context.caller.user_id
                or target.get("internal_id") != context.delivery.session_id
                or target.get("self_id") != context.delivery.bot_id
            ):
                raise ValueError("图片任务与原用户或原聊天不一致")
        if fragment_plan is not None:
            if not isinstance(fragment_plan, PreparedFragments) or fragment_plan.caller != context.caller:
                raise ValueError("片段计划与本次实际调用者不一致")
            validate_fragment_jobs(fragment_plan, snapshot)
            return self.queue.submit(snapshot, fragment_plan=fragment_plan)
        return self.queue.submit(snapshot)
