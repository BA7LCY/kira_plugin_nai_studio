"""只启动 Kira 部署者登记过的本机超分脚本。"""

import asyncio
import contextlib
import json
import os
import re
import signal
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .upscale_http import MAX_IMAGE

REGISTRY = "NAI_STUDIO_UPSCALE_SCRIPTS"
_ENV_KEYS = {"PATH", "SystemRoot", "WINDIR", "HOME", "USERPROFILE", "LANG", "LC_ALL"}
_WIN = os.name == "nt"


@dataclass(frozen=True)
class RegisteredScript:
    path: Path
    python: Path | None


def resolve_script(script_path: str) -> RegisteredScript:
    if not script_path or not Path(script_path).is_absolute():
        raise ValueError("请填写 Kira 服务器上已登记的脚本绝对路径")
    try:
        entries = json.loads(os.environ.get(REGISTRY, "{}"))
    except (ValueError, RecursionError):
        raise ValueError("服务器的超分脚本登记表不是有效的 JSON") from None
    if not isinstance(entries, dict):
        raise ValueError("服务器的超分脚本登记表须为 JSON 对象")
    chosen = os.path.normcase(os.path.normpath(script_path))
    for setting, interpreter in entries.items():
        if Path(setting).is_absolute() and os.path.normcase(os.path.normpath(setting)) == chosen:
            break
    else:
        raise ValueError("这个超分脚本未由 Kira 部署者登记")
    try:
        path = Path(setting).resolve(strict=True)
        if not path.is_file():
            raise OSError
        if path.suffix.lower() == ".py":
            if not isinstance(interpreter, str) or not Path(interpreter).is_absolute():
                raise ValueError(".py 超分脚本须登记独立 Python 解释器的绝对路径")
            # 不能 resolve 解释器：Linux venv 的 bin/python 往往是软链接。
            py = Path(interpreter)
            if not py.is_file():
                raise OSError
            return RegisteredScript(path, py)
        if path.suffix.lower() == ".bat" and _WIN and interpreter is None:
            if re.search(r'[\x00-\x1f%!?\^&|<>()"]', str(path)):
                raise ValueError(".bat 脚本路径不要包含括号或命令特殊字符，空格可以")
            return RegisteredScript(path, None)
    except (OSError, RuntimeError):
        raise ValueError("已登记的超分脚本或解释器在 Kira 服务器上找不到") from None
    raise ValueError("超分脚本须为 .py；.bat 只允许在 Windows 登记为 null")


def _win_tool(name):
    return str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / name)


def _command(script):
    if script.python is not None:
        return str(script.python), "-E", "-s", str(script.path)
    # 路径先经过部署者登记与 CMD 字符校验，唯一传给脚本的图片参数在环境变量中。
    return _win_tool("cmd.exe"), "/d", "/q", "/v:off", "/c", "call", str(script.path)


async def _stop(process):
    if process.returncode is not None:
        return
    if _WIN:
        with contextlib.suppress(OSError, NotImplementedError):
            killer = await asyncio.create_subprocess_exec(
                _win_tool("taskkill.exe"),
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(killer.wait(), 3)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    killer.kill()
                await killer.wait()
    else:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    await process.wait()


def _read_output(path):
    try:
        original = path.lstat()
        if (
            not stat.S_ISREG(original.st_mode)
            or original.st_nlink != 1
            or getattr(original, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024)
        ):
            raise ValueError("超分脚本必须写入一张新的 output.png，不能用链接")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(original, opened) or not 0 < opened.st_size <= MAX_IMAGE:
                raise ValueError("超分脚本回图为空、太大或文件有变化")
            data = stream.read(MAX_IMAGE + 1)
            if not 0 < len(data) <= MAX_IMAGE:
                raise ValueError("超分脚本回图为空或超过 24 MB")
            return data
    except OSError:
        raise ValueError("超分脚本没有写出可读的 output.png") from None


async def upscale(script_path: str, data: bytes, factor: int, *, timeout: int) -> bytes:
    script = resolve_script(script_path)
    with tempfile.TemporaryDirectory(prefix="nai-ai-upscale-") as temp:
        source = Path(temp) / "input.png"
        output = Path(temp) / "output.png"
        try:
            source.write_bytes(data)
            env = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
            env.update(NAI_INPUT=str(source), NAI_OUTPUT=str(output), NAI_SCALE=str(factor))
            process = await asyncio.create_subprocess_exec(
                *_command(script),
                cwd=temp,
                env=env,
                **({} if _WIN else {"start_new_session": True}),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except (OSError, NotImplementedError):
            raise ValueError("无法启动超分脚本，请检查脚本、解释器和 Kira 运行权限") from None
        try:
            code = await asyncio.wait_for(process.wait(), timeout)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            await _stop(process)
            raise
        if code:
            raise ValueError(f"超分脚本退出失败（退出码 {code}），没有重跑")
        return _read_output(output)
