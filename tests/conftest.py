"""测试只加载明确的宿主源码，并为每次运行分配独占文件目录。"""

import importlib
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent))


def resolve_host_source():
    configured = os.environ.get("NAI_STUDIO_HOST_SRC", "").strip()
    if configured:
        source = Path(configured).expanduser().resolve()
        if not (source / "core" / "utils" / "path_utils.py").is_file():
            raise RuntimeError("NAI_STUDIO_HOST_SRC 必须指向含 core/utils/path_utils.py 的宿主源码目录")
        sys.path.insert(0, str(source))
    try:
        spec = importlib.util.find_spec("core.utils.path_utils")
    except (ModuleNotFoundError, ImportError) as exc:
        raise RuntimeError("找不到宿主源码；请设置 NAI_STUDIO_HOST_SRC，并使用已备齐宿主依赖的测试环境") from exc
    if spec is None or spec.origin is None:
        raise RuntimeError("找不到宿主源码；请设置 NAI_STUDIO_HOST_SRC，并使用已备齐宿主依赖的测试环境")
    origin = Path(spec.origin).resolve()
    actual = origin.parents[2]
    if configured and origin != (source / "core" / "utils" / "path_utils.py").resolve():
        raise RuntimeError("当前进程已加载另一份宿主源码；请在新进程中使用 NAI_STUDIO_HOST_SRC 指定的目录")
    if not (actual / "webui").is_dir():
        raise RuntimeError("宿主源码缺少 webui 目录，请使用完整源码和对应依赖")
    return actual


HOST_SOURCE = resolve_host_source()
for dependency in ("pytest", "aiohttp", "PIL"):
    if importlib.util.find_spec(dependency) is None:
        raise RuntimeError(f"测试依赖未就绪：缺少 {dependency}；请使用已备齐插件及宿主依赖的测试环境")

init_paths = importlib.import_module("core.utils.path_utils").init_paths

RUNTIME_PARENT = Path(
    os.environ.get("NAI_STUDIO_TEST_RUNTIME")
    or Path(tempfile.gettempdir()) / "nai-studio-test-runtime"
).expanduser().resolve()
RUNTIME_PARENT.mkdir(parents=True, exist_ok=True)
RUNTIME = Path(tempfile.mkdtemp(prefix="run-", dir=RUNTIME_PARENT))
TMP = RUNTIME / "tmp"
TMP.mkdir()
DATA = RUNTIME / "data"
DATA.mkdir()
os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)
init_paths(str(DATA))

# 仅提供真实路由的源码路径，不启动无关管理进程或替代宿主接口。
if "webui" not in sys.modules:
    webui = types.ModuleType("webui")
    webui.__path__ = [str(HOST_SOURCE / "webui")]
    sys.modules["webui"] = webui
