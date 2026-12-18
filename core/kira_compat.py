"""聊天框架的调用来源与投递适配；不从工具参数推断用户身份。"""

from __future__ import annotations

import copy
import weakref
from dataclasses import dataclass, replace

from core.chat import Group, KiraIMMessage, KiraMessageBatchEvent, MessageChain, User
from core.utils.tool_utils import BaseTool

from .invocation import CallerIdentity, DeliveryTarget, InvocationContext
from .ports import SessionDirectory


def session_peer_id(session):
    """读取两代 KiraAI 会话身份字段，旧宿主仍回退到原名称。"""
    peer_id = getattr(session, "peer_id", None)
    if peer_id is not None:
        return peer_id
    return session.session_id


@dataclass(frozen=True, slots=True)
class OriginSnapshot:
    """只携带可信消息的不可变身份，不保留旧消息链或旧接单状态。"""

    context: InvocationContext
    nickname: str
    group_name: str


class InvocationEvent(KiraMessageBatchEvent):
    """供旧聊天入口使用的新事件视图；新业务只接收 InvocationContext。"""


class DelegationLease:
    """一次真实 spawn 的能力，不可用于续聊、恢复或另一名子代理。"""

    def __init__(self, adapter, origin: OriginSnapshot, task: str):
        self.adapter = adapter
        self.origin = origin
        self.task = task
        self._event = None
        self._event_id = None
        self._agent_id = None

    def verify_turn(self, event):
        child = getattr(event, "agent_session", None)
        data = getattr(child, "data", None)
        metadata = data.get("subagent", {}) if isinstance(data, dict) else {}
        messages = getattr(event, "messages", None)
        if (
            child is None
            or getattr(child, "kind", None) not in ("agent", "subagent")
            or not isinstance(metadata, dict)
            or type(metadata.get("turn")) is not int
            or metadata.get("turn") != 1
            or not isinstance(messages, list)
            or len(messages) != 1
            or getattr(messages[0], "native_content", None) != [{"type": "text", "text": self.task}]
            or not isinstance(getattr(event, "event_id", None), str)
            or not event.event_id
        ):
            raise ValueError("这次子代理没有可信首轮来源，请从原聊天重新委派")
        caller = self.origin.context.caller
        agent_id = getattr(child, "internal_id", None)
        if (
            not agent_id
            or getattr(child, "parent_id", None) != caller.permission_session_id
            or metadata.get("scope_id") != caller.permission_session_id
        ):
            raise ValueError("子代理与原聊天的绑定不一致")
        # 对象、执行者和轮次一起固定；相同任务文字不代表相同调用来源。
        if self._event is None:
            self._event = weakref.ref(event)
            self._event_id = event.event_id
            self._agent_id = agent_id
        if (
            self._event() is not event
            or self._event_id != event.event_id
            or self._agent_id != agent_id
        ):
            raise ValueError("这份子代理来源不能用于其他执行者或续聊")
        return agent_id


class DelegatedNaiTool(BaseTool):
    """模型只看到原来的工具表，内部来源不会成为可填写的参数。"""

    def __init__(self, original, lease: DelegationLease):
        super().__init__(ctx=getattr(original, "ctx", None))
        self.original = original.for_delegation(lease.task)
        self.lease = lease
        self.name = self.original.name
        self.description = self.original.description
        self.parameters = self.original.parameters

    def get_schema(self):
        return self.original.get_schema()

    async def execute(self, event=None, **kwargs):
        try:
            view = await self.lease.adapter.delegated_event(event, self.lease)
        except ValueError as exc:
            return self.lease.adapter.error_result(str(exc))
        return await self.original.execute(view, **kwargs)


class SpawnWithOrigin(BaseTool):
    """仅替换本次请求的 spawn 对象，不修改框架类或共享工具注册表。"""

    def __init__(self, original, adapter, origin: OriginSnapshot, nai):
        super().__init__(ctx=getattr(original, "ctx", None))
        self.original = original
        self.adapter = adapter
        self.origin = origin
        self.nai = nai
        self.name = original.name
        self.description = original.description
        self.parameters = original.parameters

    def get_schema(self):
        return self.original.get_schema()

    async def execute(self, event=None, *args, **kwargs):
        current = self.adapter.capture(event)
        if (
            current.context.caller != self.origin.context.caller
            or current.context.request_id != self.origin.context.request_id
        ):
            raise ValueError("委派来源已经改变，请从原聊天重新发起")
        origin = await self.adapter.stored_origin(current)
        task = kwargs.get("task")
        if not isinstance(task, str) or not task.strip():
            # 让原工具处理签名或空任务错误；不重试任何已有副作用的操作。
            return await self.original.execute(event, *args, **kwargs)
        from core.agent.tool import ToolSet

        lease = DelegationLease(self.adapter, origin, task)
        original = copy.copy(self.original)
        original.parent_tools = ToolSet(tools=self.original.parent_tools.tools.copy())
        original.parent_tools.add(DelegatedNaiTool(self.nai, lease))
        return await original.execute(event, *args, **kwargs)


class KiraInvocationAdapter:
    """收敛事件读取与来源校验，保留旧聊天接口但隔离新业务数据。"""

    def __init__(self, session_manager: SessionDirectory):
        self.session_manager = session_manager
        self.closed = False

    def web_caller(self):
        """仅由已鉴权管理路由调用，与管理聊天使用同一归属。"""
        if self.closed:
            raise ValueError("素材服务已关闭，请重新加载")
        return CallerIdentity("webchat", "admin", "webchat:dm:admin")

    @staticmethod
    def is_gallery_admin(caller):
        return (caller.platform, caller.user_id, caller.permission_sid) == (
            "webchat", "admin", "webchat:dm:admin",
        )

    def close(self):
        self.closed = True

    @staticmethod
    def error_result(reason):
        import json

        return json.dumps({"状态": "参数不对", "说明": reason}, ensure_ascii=False)

    @staticmethod
    def is_delegated(event):
        return getattr(event, "agent_session", None) is not None or (
            getattr(getattr(event, "session", None), "kind", None) in ("agent", "subagent")
        )

    def capture(self, event):
        if self.closed:
            raise ValueError("NAI 工具已经卸载，请重新发起")
        if isinstance(event, InvocationEvent) and getattr(event, "_nai_adapter", None) is self:
            source = event._nai_source()
            if source is None:
                raise ValueError("这份子代理来源已失效，请重新委派")
            event._nai_lease.verify_turn(source)
            if event.event_id != source.event_id:
                raise ValueError("这份子代理来源不能用于续聊")
            return OriginSnapshot(event.nai_invocation, event.messages[-1].sender.nickname,
                                  event.messages[-1].group.group_name if event.is_group_message() else "")
        if event is None or self.is_delegated(event):
            raise ValueError("子代理来源缺失，不能通过全局工具猜测用户")
        messages = getattr(event, "messages", ())
        sender = getattr(messages[-1], "sender", None) if messages else None
        user = getattr(sender, "user_id", None)
        platform = getattr(getattr(event, "adapter", None), "name", None)
        sid = getattr(event, "sid", None)
        internal = getattr(getattr(event, "session", None), "internal_id", None)
        message = messages[-1] if messages else None
        caller = CallerIdentity(platform, user, sid, internal)
        target = DeliveryTarget(sid, internal, getattr(message, "self_id", "") or "")
        context = InvocationContext(caller, target, getattr(event, "event_id", None))
        group = getattr(message, "group", None)
        return OriginSnapshot(context, getattr(sender, "nickname", "") or "",
                              getattr(group, "group_name", "") or "")

    async def stored_origin(self, origin, *, ensure_session=False):
        caller = origin.context.caller
        session = await self.session_manager.get_session(caller.permission_sid, ensure_session=ensure_session)
        if self.closed:
            raise ValueError("这份子代理来源已失效，请重新委派")
        identity = getattr(session, "internal_id", None)
        if (
            not identity
            or session.sid != caller.permission_sid
            or getattr(session, "kind", "im") != "im"
            or (caller.permission_session_id and caller.permission_session_id != identity)
        ):
            raise ValueError("原聊天已失效，请从原聊天重新发起")
        context = replace(
            origin.context,
            caller=replace(caller, permission_session_id=identity),
            delivery=replace(origin.context.delivery, session_id=identity),
        )
        return replace(origin, context=context)

    def event_for_direct_call(self, event):
        # 已签发的本次事件视图可复用，裸子代理事件与全局旁路不能通过。
        self.capture(event)
        return event

    async def delegated_event(self, event, lease):
        if self.closed or lease.adapter is not self:
            raise ValueError("这份子代理来源已失效，请重新委派")
        if not self.is_delegated(event):
            raise ValueError("子代理工具不能冒充普通用户调用")
        agent_id = lease.verify_turn(event)
        origin = await self.stored_origin(lease.origin)
        lease.verify_turn(event)
        session = getattr(event, "session", None)
        context = replace(origin.context, request_id=event.event_id, source="delegated", agent_id=agent_id)
        context.verify_delegation_scope(
            getattr(session, "sid", ""), getattr(session, "internal_id", None), agent_id,
        )
        if getattr(event.adapter, "name", None) != context.caller.platform:
            raise ValueError("子代理聊天平台与原来源不一致")
        group = Group(session_peer_id(session), origin.group_name) if session.session_type == "gm" else None
        message = KiraIMMessage(
            message_id="nai-delegated:" + event.event_id,
            self_id=context.delivery.bot_id,
            chain=MessageChain(), timestamp=event.timestamp,
            sender=User(context.caller.user_id, origin.nickname), group=group,
        )
        # 新视图不继承父附图，历史输入图片仍按原用户归属校验。
        if event.extra is None:
            event.extra = {}
        view = InvocationEvent(
            supported_elements=list(event.supported_elements), timestamp=event.timestamp,
            adapter=event.adapter, session=session, messages=[message], extra=event.extra,
        )
        view.event_id = event.event_id
        view.nai_invocation = context
        view._nai_adapter = self
        view._nai_source = weakref.ref(event)
        view._nai_lease = lease
        return view

    def bind_spawn(self, event, request):
        """在内置子代理的工具过滤之后，给实际继承池注入本次来源。"""
        if self.is_delegated(event):
            return
        try:
            from core.plugin.builtin_plugins.subagents.tools import SpawnAgentTool
        except ImportError:
            # 较早框架没有子代理入口，不影响普通聊天。
            return
        tools = getattr(request, "tool_set", None)
        if not tools or "spawn_agent" not in tools:
            return
        spawn = tools.get("spawn_agent")
        if not isinstance(spawn, SpawnAgentTool):
            return
        nai = spawn.parent_tools.get("nai")
        # 只接收请求本地、由本插件生成的工具，不接受全局池的旧入口。
        if nai is None or getattr(nai, "_nai_adapter", None) is not self:
            return
        origin = self.capture(event)
        tools.add(SpawnWithOrigin(spawn, self, origin, nai))
