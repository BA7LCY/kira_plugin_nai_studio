"""工程回归：公开配置说明和测试入口不依赖本机目录布局。"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BATCH_HINT = (
    "默认 4。可填 1-8 的整数。普通生成超出上限会截断；"
    "指定来源重画（roll）超出上限会拒绝，不提交。"
    "例如上限为 4 时，指定来源重画 5 张会拒绝。"
)


def test_all_setting_hints_match_readme():
    schema = json.loads((ROOT / "schema.json").read_text("utf-8"))
    web_schema = json.loads((ROOT / "settings_schema.json").read_text("utf-8"))
    readme = (ROOT / "README.md").read_text("utf-8")
    table = readme.split("<!-- SETTINGS TABLE START -->", 1)[1].split(
        "<!-- SETTINGS TABLE END -->", 1
    )[0]
    hints = {}
    for section, definition in schema.items():
        for field, setting in definition.get("fields", {}).items():
            hints[(section, field)] = setting["hint"]
            assert f"`{section}.{field}`" in table
            assert setting["hint"] in table
    web_hints = {}
    for section, definition in web_schema.items():
        for field, setting in definition["fields"].items():
            web_hints[(section, field)] = setting["hint"]
    assert len(hints) == 59
    assert hints == web_hints


def test_batch_hint_distinguishes_generation_and_source_roll():
    schema = json.loads((ROOT / "schema.json").read_text("utf-8"))
    batch = schema["queue"]["fields"]["batch"]
    assert batch["hint"] == BATCH_HINT
    assert (batch["default"], batch["minimum"], batch["maximum"]) == (4, 1, 8)


@pytest.fixture
def clone_bootstrap(monkeypatch):
    from core.utils import path_utils

    source = (ROOT / "tests" / "conftest.py").read_text("utf-8")
    host = Path(path_utils.__file__).resolve().parents[2]
    calls = []
    monkeypatch.setattr(path_utils, "init_paths", lambda data_dir=None, webui_dir=None: calls.append(data_dir))
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.delitem(sys.modules, "webui", raising=False)
    for name in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    monkeypatch.setenv("NAI_STUDIO_HOST_SRC", str(host))
    monkeypatch.delenv("NAI_STUDIO_TEST_RUNTIME", raising=False)

    def execute(clone):
        entry = clone / "tests" / "conftest.py"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(source, "utf-8")
        namespace = {"__file__": str(entry), "__name__": "engineering_clone_bootstrap"}
        exec(compile(source, str(entry), "exec"), namespace)
        return namespace

    return execute, calls, host


def test_two_clones_and_repeated_runs_have_unique_in_clone_runtime(clone_bootstrap, tmp_path):
    execute, calls, host = clone_bootstrap
    first = tmp_path / "first-clone"
    second = tmp_path / "second-clone"
    states = [execute(first), execute(second), execute(first)]
    runtimes = [state["RUNTIME"] for state in states]
    assert len(set(runtimes)) == 3
    for clone, state in zip((first, second, first), states):
        # 运行时目录在系统临时目录下按次新建，仓库本身保持干净。
        assert not state["RUNTIME"].is_relative_to(clone)
        assert state["TMP"].is_dir()
        assert state["DATA"].is_dir()
        assert state["DATA"].is_relative_to(state["RUNTIME"])
        assert state["TMP"].is_relative_to(state["RUNTIME"])
        assert state["HOST_SOURCE"] == host
    assert calls == [str(runtime / "data") for runtime in runtimes]
    assert tempfile.tempdir == str(states[-1]["TMP"])
    assert all(os.environ[name] == tempfile.tempdir for name in ("TMP", "TEMP", "TMPDIR"))
    assert sys.modules["webui"].__path__ == [str(host / "webui")]
    assert not (tmp_path / ".test-runtime").exists()


def test_explicit_runtime_is_only_parent_for_unique_runs(clone_bootstrap, monkeypatch, tmp_path):
    execute, calls, host = clone_bootstrap
    parent = tmp_path / "owned-parent"
    monkeypatch.setenv("NAI_STUDIO_TEST_RUNTIME", str(parent))
    first = execute(tmp_path / "first-clone")
    second = execute(tmp_path / "second-clone")
    assert first["RUNTIME"].parent == second["RUNTIME"].parent == parent
    assert first["RUNTIME"] != second["RUNTIME"]
    assert all(Path(call).parent != parent for call in calls)


def test_available_host_is_found_without_sibling_directory_name(clone_bootstrap, monkeypatch, tmp_path):
    execute, calls, host = clone_bootstrap
    monkeypatch.delenv("NAI_STUDIO_HOST_SRC")
    state = execute(tmp_path / "independent-clone")
    assert state["HOST_SOURCE"] == host
    assert len(calls) == 1


def test_missing_explicit_host_fails_before_runtime_creation(clone_bootstrap, monkeypatch, tmp_path):
    execute, calls, host = clone_bootstrap
    monkeypatch.setenv("NAI_STUDIO_HOST_SRC", str(tmp_path / "missing-host"))
    clone = tmp_path / "independent-clone"
    with pytest.raises(RuntimeError, match="NAI_STUDIO_HOST_SRC"):
        execute(clone)
    assert not (clone / ".artifacts").exists()
    assert not calls


def test_missing_parent_package_has_actionable_error(clone_bootstrap, monkeypatch, tmp_path):
    execute, calls, host = clone_bootstrap
    monkeypatch.delenv("NAI_STUDIO_HOST_SRC")
    real_find_spec = importlib.util.find_spec

    def missing_core(name, *args, **kwargs):
        if name == "core.utils.path_utils":
            raise ModuleNotFoundError("No module named 'core'")
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", missing_core)
    clone = tmp_path / "independent-clone"
    with pytest.raises(RuntimeError, match="NAI_STUDIO_HOST_SRC"):
        execute(clone)
    assert not (clone / ".artifacts").exists()
    assert not calls


def test_missing_plugin_dependency_fails_before_runtime_creation(clone_bootstrap, monkeypatch, tmp_path):
    execute, calls, host = clone_bootstrap
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "aiohttp" else real_find_spec(name)
    )
    clone = tmp_path / "independent-clone"
    with pytest.raises(RuntimeError, match="缺少 aiohttp"):
        execute(clone)
    assert not (clone / ".artifacts").exists()
    assert not calls


def test_cached_different_host_is_rejected_without_mixing(clone_bootstrap, monkeypatch, tmp_path):
    execute, calls, host = clone_bootstrap
    other = tmp_path / "other-host"
    (other / "core" / "utils").mkdir(parents=True)
    (other / "core" / "utils" / "path_utils.py").write_text("# 合成另一份路径模块\n", "utf-8")
    (other / "webui").mkdir()
    monkeypatch.setenv("NAI_STUDIO_HOST_SRC", str(other))
    clone = tmp_path / "independent-clone"
    with pytest.raises(RuntimeError, match="另一份宿主源码"):
        execute(clone)
    assert not (clone / ".artifacts").exists()
    assert not calls


def test_fresh_real_host_paths_and_first_logger_use_created_data(clone_bootstrap, tmp_path):
    execute, calls, host = clone_bootstrap
    clone = tmp_path / "fresh-real-host"
    execute(clone)
    code = """
import json
import runpy
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path[:0] = json.loads(sys.argv[1])
state = runpy.run_path('tests/conftest.py')
from core.utils.path_utils import get_data_path
from core.logging_manager import get_logger

data = get_data_path()
if data != state['DATA'] or not data.is_dir():
    raise RuntimeError('真实宿主数据路径未提前建立')
logger = get_logger('engineering-first-log-check', 'blue')
logger.info('工程独占首次日志正控')
handlers = [handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler)]
if len(handlers) != 1:
    raise RuntimeError('真实文件日志接口未初始化')
handler = handlers[0]
handler.flush()
logfile = Path(handler.baseFilename)
if logfile != data / 'log.log' or not logfile.is_file():
    raise RuntimeError('首次日志没有写入本次独占数据目录')
if '工程独占首次日志正控' not in logfile.read_text('utf-8'):
    raise RuntimeError('首次日志正文未写入')
print(json.dumps({'data': str(data), 'log': str(logfile)}, ensure_ascii=False))
"""
    paths = [str(Path(path or os.getcwd()).resolve()) for path in sys.path]
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code, json.dumps(paths)],
        cwd=clone,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    result = json.loads(completed.stdout.splitlines()[-1])
    # 运行时目录在系统临时目录下按次新建，不再落在仓库里。
    assert not Path(result["data"]).is_relative_to(clone)
    assert Path(result["data"]).is_dir()
    assert Path(result["log"]).parent == Path(result["data"])
