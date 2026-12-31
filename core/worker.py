"""Bounded, single-owner background work without replaying ambiguous paid requests."""

import asyncio
import logging
import os
import random
import time

from .accepted_diagnostics import record_after_accept
from .domain import ACTIVE, bounded
from .fragment_service import PreparedFragments

logger = logging.getLogger(__name__)

# A task that has been "in flight" for this long with no coroutine behind it is
# treated as abandoned. Ten minutes is far longer than any single request.
STALE_SECONDS = 600
# 队列级自动重试只碰「明确没被受理」的失败：连接还没建起来，或接口直接回 429
# 限流。超时、断连与 5xx 都可能已经出过图，重发会扣两次钱，那类留给人工处置。
RETRY_STATUSES = frozenset({429})
RETRY_BUDGET_SECONDS = 300.0
MAX_RETRY_DELAY = 60.0


class InstanceLock:
    """Exclusive lock on the data directory that dies with the process.

    Replaces the ``filelock`` package: hosts without pip cannot install it, and
    both Windows and POSIX already offer a non-blocking exclusive lock that the
    kernel drops when the holder exits, so it can never go stale.
    """

    def __init__(self, path):
        self.path = path
        self.handle = None

    def acquire(self) -> bool:
        handle = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(handle).st_size == 0:
                    os.write(handle, b"\0")
                os.lseek(handle, 0, os.SEEK_SET)
                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(handle)
            return False
        self.handle = handle
        return True

    def release(self):
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(handle, 0, os.SEEK_SET)
                msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(handle)


def _retry_options(config):
    strategy = config.get("failure_strategy", "continue")
    if strategy not in ("continue", "stop"):
        raise ValueError("失败后做什么只能选 continue（继续）或 stop（停住）")
    return {
        "attempts_max": int(bounded(config.get("retries", 1), "自动重试次数", 0, 5, integer=True)),
        "retry_delay": float(bounded(config.get("retry_delay", 5), "重试间隔", 0, 300)),
        "retry_jitter": int(bounded(config.get("retry_jitter", 25), "重试抖动", 0, 100, integer=True)),
        "failure_strategy": strategy,
    }


class Worker:
    def __init__(self, repository, config, execute, completed):
        self.repo, self.config = repository, config
        self.execute, self.completed = execute, completed
        self.tasks = {}
        self.closed = False
        self.workers = int(bounded(config.get("workers", 2), "并发数", 1, 8, integer=True))
        options = self.retry_options()
        self.retries = options["attempts_max"]
        self.retry_delay = options["retry_delay"]
        self.retry_jitter = options["retry_jitter"]
        self.semaphore = asyncio.Semaphore(self.workers)
        self.lock = None

    def refresh_worker_count(self):
        """把保存后的并发数即时生效到信号量；有任务在跑时不换，避免超限并发。"""
        if self.tasks:
            return False
        workers = int(bounded(self.config.get("workers", 2), "并发数", 1, 8, integer=True))
        if workers == self.workers:
            return False
        self.workers = workers
        self.semaphore = asyncio.Semaphore(workers)
        logger.info("并发数已按保存的设置更新：%d", workers)
        return True

    def start(self):
        if self.closed:
            raise ValueError("服务已关闭，请等待插件重新加载")
        if self.lock:
            return
        lock = InstanceLock(self.repo.root / "worker.lock")
        if not lock.acquire():
            raise ValueError("已有 NAI Studio 实例正在运行")
        self.lock = lock
        resumed = 0
        for job in reversed(self.repo.active_jobs()):
            if job["state"] in {"queued", "preparing", "ready"}:
                if job["state"] == "preparing":
                    self.repo.transition(job, "queued")
                self.spawn(job)
                resumed += 1
            elif job["state"] in {"requesting", "sending"}:
                target = "uncertain" if job["state"] == "requesting" else "send_uncertain"
                self.repo.transition(job, target)
                logger.warning(
                    "上次没走完的任务 %s 标记为 %s，不会自动重新扣费", job["id"], target
                )
        logger.info(
            "后台工作线程已启动：并发上限 %d，恢复 %d 个未完成任务", self.workers, resumed
        )

    def retry_options(self):
        """新提交读当前设置；旧任务使用收下时保存的快照。"""
        return _retry_options(self.config)

    def _forget_task(self, identity, task):
        if self.tasks.get(identity) is task:
            self.tasks.pop(identity, None)

    def spawn(self, job):
        identity = job["id"]
        task = asyncio.create_task(self.run(job), name="nai-studio-" + identity)
        self.tasks[identity] = task
        task.add_done_callback(lambda done: self._forget_task(identity, done))

    def _stop_waiting(self, job):
        """先在库里停住未开始的同批任务，再取消它们的排队等待。"""
        batch = job.get("batch")
        if not batch:
            return
        stopped = self.repo.stop_queued_batch(job["owner"], batch)
        current = asyncio.current_task()
        for row in stopped:
            task = self.tasks.get(row["id"])
            if task is not None and task is not current:
                task.cancel()
        if stopped:
            record_after_accept(
                logger, logging.INFO, "同批失败后按设置停住 %d 个排队任务", len(stopped),
            )

    def sweep(self):
        """Close jobs whose coroutine vanished while the process kept running."""
        live = set(self.tasks)
        now = time.time()
        settled = 0
        for job in self.repo.active_jobs():
            state = job.get("state")
            if state not in {"preparing", "ready", "requesting", "sending"}:
                continue
            if job["id"] in live:
                continue
            stamp = job.get("updated") or job.get("created") or 0
            try:
                age = now - float(stamp)
            except (TypeError, ValueError):
                age = STALE_SECONDS
            if age < STALE_SECONDS:
                continue
            target = (
                "uncertain"
                if state == "requesting"
                else "send_uncertain"
                if state == "sending"
                else "failed"
            )
            self.repo.transition(job, target, error="任务停在%s，后台线程已经不在" % state)
            settled += 1
            logger.warning("清理停住的任务 %s：%s → %s", job["id"], state, target)
        return settled

    def submit(self, payloads, *, fragment_plan: PreparedFragments | None = None):
        self.start()
        active = [job for job in self.repo.active_jobs()
                  if not (job['state'] == 'sending' and job.get('delivery_mode') == 'link')]
        if not payloads:
            raise ValueError("没有选中要提交的任务")
        owner = payloads[0]["owner"]
        counts = {}
        for payload in payloads:
            counts[payload["owner"]] = counts.get(payload["owner"], 0) + 1
        capacity = int(bounded(self.config.get("capacity", 10), "队列容量", 1, 100, integer=True))
        per_user = int(
            bounded(self.config.get("per_user", 4), "用户任务上限", 1, 100, integer=True)
        )
        if len(active) + len(payloads) > capacity:
            raise ValueError("队列已满，本次未提交")
        cooldown = bounded(self.config.get("cooldown", 0), "冷却", 0, 86400)
        for submit_owner, count in counts.items():
            if sum(j["owner"] == submit_owner for j in active) + count > per_user:
                raise ValueError("当前用户在此会话的待处理任务已达上限")
            recent = self.repo.recent_jobs(submit_owner, limit=1)
            if recent and time.time() - recent[0]["created"] < cooldown:
                raise ValueError("提交冷却中，请稍后再试")
        options = self.retry_options()
        for payload in payloads:
            # 预算和失败策略在提交时冻结，之后改设置只影响新的任务。
            payload.setdefault("attempts", 0)
            for key, value in options.items():
                payload.setdefault(key, value)
        jobs = (self.repo.enqueue(payloads, fragment_plan=fragment_plan)
                if fragment_plan is not None else self.repo.enqueue(payloads))
        record_after_accept(
            logger, logging.INFO,
            "收下 %d 个任务入队：全队列 %d/%d，本会话 %d/%d",
            len(jobs),
            len(active) + len(jobs),
            capacity,
            sum(j["owner"] == owner for j in active) + len(jobs),
            per_user,
        )
        for job in jobs:
            try:
                self.spawn(job)
            except Exception as exc:
                # 已落库的任务不能因调度失败被当作未接受后再次入队。
                if job["id"] not in self.tasks:
                    try:
                        self.repo.transition(job, "failed", error="任务已入队但启动失败：" + type(exc).__name__)
                    except Exception as state_error:
                        record_after_accept(logger, logging.ERROR, "已入队任务启动状态保存失败 id=%s type=%s", job["id"], type(state_error).__name__)
                record_after_accept(logger, logging.ERROR, "已入队任务启动失败 id=%s type=%s", job["id"], type(exc).__name__)
        return [j["id"] for j in jobs]

    def _retry_plan(self, job, exc):
        """整条失败链都明确安全时才重试，不把前一家的未知结果盖掉。"""
        from .client import RemoteError

        if not isinstance(exc, RemoteError) or not exc.unaccepted or not exc.retry_safe:
            return None
        if job.get("generated") or job.get("state") in {"ready", "sending"}:
            return None
        request = job.get("request") or {}
        seed = request.get("seed")
        if type(seed) is not int or not 0 < seed < 4294967296:
            return None
        try:
            attempts = int(job.get("attempts") or 0)
            limit = int(job.get("attempts_max", self.retries))
        except (TypeError, ValueError):
            return None
        if not 0 <= attempts < limit <= 5:
            return None
        try:
            delay = bounded(job.get("retry_delay", self.retry_delay), "重试间隔", 0, 300)
            jitter = bounded(job.get("retry_jitter", self.retry_jitter), "重试抖动", 0, 100, integer=True)
        except (TypeError, ValueError):
            return None
        wait = min(delay * (2 ** attempts), MAX_RETRY_DELAY)
        if jitter:
            spread = jitter / 100.0
            wait *= random.uniform(1 - spread, 1 + spread)
        wait = min(max(wait, 0.0), MAX_RETRY_DELAY)
        # 接口要求的等待是下限，抖动不能把它缩短。
        if isinstance(exc.retry_after, (int, float)):
            wait = max(wait, min(max(exc.retry_after, 0.0), 91.0))
        try:
            elapsed = max(time.time() - float(job.get("created")), 0.0)
        except (TypeError, ValueError):
            return None
        if elapsed + wait > RETRY_BUDGET_SECONDS:
            return None
        reason = exc.hint or str(exc)
        return wait, (
            f"第 {attempts + 1} 次自动重试：{reason}，"
            f"等 {wait:.0f} 秒后重发（种子不变）"
        )

    def replay(self, payloads):
        """人工重画走正常提交配额，必须在运行中的事件循环调用。"""
        identities = self.submit(payloads)
        return [self.repo.job(identity, payload["owner"])
                for identity, payload in zip(identities, payloads)]

    async def run(self, job):
        request = job.get("request") or {}
        record_after_accept(
            logger, logging.INFO,
            "任务 %s 开始：模型 %s，%sx%s，%d 步，seed=%s，张数 %d",
            job["id"], request.get("model", "?"), request.get("width", "?"),
            request.get("height", "?"), request.get("steps", 0),
            request.get("seed", 0), job.get("count", 1),
        )
        try:
            while True:
                # 退避的截止时刻在库里；重启后只等剩余时间，不立刻重发。
                remaining = max(float(job.get("retry_ready_at") or 0) - time.time(), 0.0)
                if remaining:
                    await asyncio.sleep(remaining)
                if job.get("attempts") and time.time() - job["created"] > RETRY_BUDGET_SECONDS:
                    stop = job.get("failure_strategy") == "stop"
                    self.repo.transition(job, "failed", error="自动重试预算已用完", stop_batch=stop)
                    if stop:
                        self._stop_waiting(job)
                    return
                try:
                    async with self.semaphore:
                        current = self.repo.job(job["id"], job["owner"])
                        if current is None or current["state"] not in ACTIVE:
                            if current is not None:
                                job.clear()
                                job.update(current)
                            return
                        if current["state"] == "queued" and current.get("failure_strategy") == "stop":
                            batch = current.get("batch")
                            stopped = batch and any(
                                row.get("stop_batch")
                                for row in self.repo.jobs_by_batch(batch, current["owner"])
                            )
                            if stopped:
                                self._stop_waiting(current)
                                job.clear()
                                job.update(self.repo.job(current["id"], current["owner"]) or current)
                                return
                        self.repo.transition(
                            job, None, started=current.get("started") or time.time(),
                            generated=bool(current.get("generated")) or current["state"] == "ready",
                            retry_ready_at=0,
                        )
                        record_after_accept(logger, logging.INFO, "任务 %s 拿到出图名额，开始请求接口", job["id"])
                        after_generation = await self.execute(job)
                    # 只在释放生图槽后等待链接投递，仍由原任务负责取消、终态和通知。
                    if after_generation is not None and callable(after_generation):
                        await after_generation()
                    return
                except Exception as exc:
                    from .client import RemoteError

                    plan = self._retry_plan(job, exc)
                    if plan is not None:
                        wait, note = plan
                        attempts = int(job.get("attempts") or 0) + 1
                        notes = list(job.get("notes") or ()) + [note]
                        stamp = time.time()
                        self.repo.transition(
                            job, "queued", attempts=attempts, last_retry_at=stamp,
                            retry_ready_at=stamp + wait, request_started=False,
                            notes=notes, error="", unaccepted=True, retry_safe=True,
                        )
                        record_after_accept(
                            logger, logging.INFO, "任务 %s 自动重试 %d/%s：%s",
                            job["id"], attempts, job.get("attempts_max", self.retries), note,
                        )
                        continue
                    target = (
                        "send_uncertain" if job["state"] == "sending"
                        else "uncertain" if job["state"] == "requesting" else "failed"
                    )
                    if isinstance(exc, RemoteError) and exc.unaccepted and not job.get("generated"):
                        target = "failed"
                    updates = {
                        "error": str(exc) if isinstance(exc, (ValueError, RemoteError))
                        else type(exc).__name__
                    }
                    if isinstance(exc, RemoteError):
                        updates.update(unaccepted=exc.unaccepted, retry_safe=exc.retry_safe)
                        for field in ("provider", "fallback_from", "request_id"):
                            if getattr(exc, field):
                                updates[field] = getattr(exc, field)
                    if job.get("failure_strategy") == "stop" and not job.get("upload_failed"):
                        updates["stop_batch"] = True
                    self.repo.transition(job, target, **updates)
                    if updates.get("stop_batch"):
                        try:
                            self._stop_waiting(job)
                        except Exception:
                            record_after_accept(logger, logging.ERROR, "同批停住状态暂未保存", exc_info=True)
                    record_after_accept(
                        logger, logging.WARNING, "任务 %s 失败（%s）：%s",
                        job["id"], target, updates["error"],
                    )
                    return
        except asyncio.CancelledError:
            # 也覆盖退避等待；取消后的队列行不能被旧内存状态改回 requesting。
            current = self.repo.job(job["id"], job["owner"])
            if current is not None:
                job.clear()
                job.update(current)
            if job["state"] in ACTIVE:
                if job["state"] in {"requesting", "sending"}:
                    target = "uncertain" if job["state"] == "requesting" else "send_uncertain"
                else:
                    target = job["state"] if self.closed else "cancelled"
                self.repo.transition(job, target)
                record_after_accept(logger, logging.INFO, "任务 %s 被取消，标记为 %s", job["id"], target)
            raise
        finally:
            try:
                if isinstance(job.get("started"), (int, float)):
                    try:
                        self.repo.transition(job, None, finished=time.time())
                    except Exception:
                        record_after_accept(logger, logging.ERROR, "任务耗时记录暂未保存", exc_info=True)
                if not self.closed:
                    try:
                        await self.completed(job)
                    except Exception:
                        record_after_accept(logger, logging.ERROR, "NAI Studio 完成通知失败", exc_info=True)
            finally:
                self._forget_task(job["id"], asyncio.current_task())

    async def cancel(self, owner, identity=""):
        candidates = ([self.repo.job(identity, owner)] if identity else self.repo.active_jobs(owner))
        jobs = [
            j
            for j in candidates
            if j is not None
            and j["id"] in self.tasks
            and j["state"] in ACTIVE
        ]
        tasks = [self.tasks[j["id"]] for j in jobs]
        for job, task in zip(jobs, tasks):
            state = (
                "uncertain"
                if job["state"] == "requesting"
                else "send_uncertain"
                if job["state"] == "sending"
                else "cancelled"
            )
            self.repo.transition(job, state)
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for job in jobs:
            self.tasks.pop(job["id"], None)
        logger.info("取消任务 %d 个", len(jobs))
        return len(jobs)

    async def close(self):
        self.closed = True
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.tasks.clear()
        if self.lock:
            self.lock.release()
            self.lock = None
        logger.info("后台工作线程已关闭，取消 %d 个未完成任务", len(tasks))
