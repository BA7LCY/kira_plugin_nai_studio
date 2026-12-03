"""持久接受后的诊断仅尽力记录，不改变任务是否已经入队。"""

import logging
import sys


def record_after_accept(logger: logging.Logger, level: int, message: str, *args, **kwargs) -> bool:
    try:
        logger.log(level, message, *args, **kwargs)
    except Exception as exc:
        # 诊断通道也可能不可写，调用方仍须保留原接受结果。
        try:
            sys.stderr.write("已入队任务诊断日志不可用：" + type(exc).__name__ + "\n")
        except Exception:
            return False
        return False
    return True
