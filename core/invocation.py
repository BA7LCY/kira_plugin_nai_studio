"""框架无关的调用信息；身份必须由兼容层从可信来源取得。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def _required_text(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}不能为空")


def _optional_text(value: object, label: str) -> None:
    if value is not None:
        _required_text(value, label)


@dataclass(frozen=True, slots=True)
class CallerIdentity:
    """记录实际用户，不把子代理当成新用户，也不缓存权限结论。"""

    platform: str
    user_id: str
    permission_sid: str
    permission_session_id: str | None = None

    def __post_init__(self) -> None:
        _required_text(self.platform, "聊天平台")
        _required_text(self.user_id, "实际用户身份")
        _required_text(self.permission_sid, "原聊天")
        _optional_text(self.permission_session_id, "原聊天内部标识")

    @property
    def owner(self) -> str:
        # 沿用旧记录的归属算法，保持用户历史和输入图片可用。
        return hashlib.sha256(f"{self.permission_sid}\0{self.user_id}".encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class DeliveryTarget:
    """记录图片去向；稳定会话标识与可读聊天地址分别保存。"""

    sid: str
    session_id: str | None = None
    bot_id: str = ""

    def __post_init__(self) -> None:
        _required_text(self.sid, "收图聊天")
        _optional_text(self.session_id, "收图聊天内部标识")
        if not isinstance(self.bot_id, str):
            raise ValueError("机器人身份必须是文字")


@dataclass(frozen=True, slots=True)
class InvocationContext:
    """一次调用的不可变归属，不持有框架事件或共享可变状态。

    这些对象不是认证凭据。兼容层还必须校验来源、当前权限和会话有效性，
    不能把模型填写的字典反序列化成对象后就当作可信用户。
    """

    caller: CallerIdentity
    delivery: DeliveryTarget
    request_id: str
    source: str = "direct"
    agent_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.caller, CallerIdentity):
            raise ValueError("调用者信息格式无效")
        if not isinstance(self.delivery, DeliveryTarget):
            raise ValueError("收图信息格式无效")
        _required_text(self.request_id, "本次请求标识")
        if not isinstance(self.source, str) or self.source not in {"direct", "delegated"}:
            raise ValueError("调用来源无效")
        _optional_text(self.agent_id, "子代理标识")
        if self.source == "delegated" and self.agent_id is None:
            raise ValueError("子代理调用缺少执行者标识")
        if self.source == "direct" and self.agent_id is not None:
            raise ValueError("普通调用不能带子代理标识")
        if self.delivery.sid != self.caller.permission_sid:
            raise ValueError("本次图片必须发回原聊天")
        if (
            self.caller.permission_session_id is not None
            and self.delivery.session_id is not None
            and self.caller.permission_session_id != self.delivery.session_id
        ):
            raise ValueError("收图聊天与原聊天内部标识不一致")

    def verify_delegation_scope(
        self, permission_sid: str, permission_session_id: str | None, agent_id: str
    ) -> None:
        """只核对不可变作用域，不能代替兼容层的可信来源和实时权限检查。"""
        if self.source != "delegated":
            raise ValueError("本次调用没有可信子代理绑定")
        if not self.caller.permission_session_id or not permission_session_id:
            raise ValueError("无法确认原聊天，请从原聊天重新发起")
        if (
            self.caller.permission_sid != permission_sid
            or self.caller.permission_session_id != permission_session_id
            or self.agent_id != agent_id
        ):
            raise ValueError("子代理与原聊天的绑定不一致")
