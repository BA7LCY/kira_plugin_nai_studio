"""余额与延迟的文案：纯函数，不依赖 aiohttp，方便单独测试和复用。"""

# 查不到时的说法要直接给出下一步，而不是丢一个错误码让用户猜。
NO_BALANCE = "接口没有提供余额查询，查不到就去官方网页看"
NO_LATENCY = "暂时没测到接口延迟"
DEFAULT_LIMIT = 3


def balance_line(result) -> str:
    """把 subscription() 的结果写成一句中文；没查到就说清下一步怎么办。

    None 表示所有连接都不支持余额查询；字段缺失、不是数字或为负数时同样按
    「查不到」处理——诊断信息宁可少说一句，也不显示一个编出来的数字。
    """
    if not isinstance(result, dict):
        return NO_BALANCE
    try:
        fixed = int(result["fixed"])
        purchased = int(result["purchased"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return NO_BALANCE
    if fixed < 0 or purchased < 0:
        return NO_BALANCE
    return f"剩余 {fixed + purchased} 张（订阅 {fixed} + 购买 {purchased}）"


def latency_line(rows, limit=DEFAULT_LIMIT) -> str:
    """把 probe_detail() 的结果写成一句中文，默认只说最快的三家。

    rows 已经是按毫秒升序的 (名字, 毫秒)；坏行跳过，一行都念不出来时说「没
    测到」。limit 小于 1 时按 1 条算，免得页面出现一句没有内容的「接口延迟：」。
    """
    try:
        rows = list(rows)
    except TypeError:
        return NO_LATENCY
    if not rows:
        return NO_LATENCY
    try:
        count = max(1, int(limit))
    except (TypeError, ValueError):
        count = DEFAULT_LIMIT
    parts = []
    for row in rows[:count]:
        try:
            name, milliseconds = row
            milliseconds = int(milliseconds)
        except (TypeError, ValueError):
            continue
        parts.append(f"{name} {milliseconds}ms")
    if not parts:
        return NO_LATENCY
    return "接口延迟：" + "、".join(parts)
