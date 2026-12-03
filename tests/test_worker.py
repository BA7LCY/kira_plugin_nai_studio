"""The one-instance-per-data-directory lock must work without extra packages."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from kira_plugin_nai_studio.core.repository import Repository
from kira_plugin_nai_studio.core.worker import InstanceLock, Worker

HOLDER = """
import os, sys, time
path = sys.argv[1]
handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
if os.name == "nt":
    import msvcrt
    if os.fstat(handle).st_size == 0:
        os.write(handle, b"\\0")
    os.lseek(handle, 0, os.SEEK_SET)
    msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
else:
    import fcntl
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
print("locked", flush=True)
time.sleep(30)
"""


class InstanceLockTests(unittest.TestCase):
    def test_a_second_holder_is_refused_until_the_first_lets_go(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "worker.lock"
            first = InstanceLock(path)
            self.assertTrue(first.acquire())
            self.assertFalse(InstanceLock(path).acquire())
            first.release()
            again = InstanceLock(path)
            self.assertTrue(again.acquire())
            again.release()

    def test_release_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = InstanceLock(Path(folder) / "worker.lock")
            self.assertTrue(lock.acquire())
            lock.release()
            lock.release()

    def test_the_lock_survives_a_lock_file_left_by_an_older_version(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "worker.lock"
            path.write_bytes(b"")
            lock = InstanceLock(path)
            self.assertTrue(lock.acquire())
            lock.release()

    def test_a_dead_holder_does_not_poison_the_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "worker.lock"
            holder = subprocess.Popen(
                [sys.executable, "-c", HOLDER, str(path)],
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.addCleanup(holder.kill)
            self.assertEqual(holder.stdout.readline().strip(), "locked")
            self.assertFalse(InstanceLock(path).acquire())
            holder.kill()
            holder.wait(timeout=10)
            self.addCleanup(lambda: path.unlink(missing_ok=True))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                lock = InstanceLock(path)
                if lock.acquire():
                    lock.release()
                    return
                time.sleep(0.05)
            self.fail("the lock stayed held after its process died")


class WorkerLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_workers_cannot_share_one_data_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Repository(Path(folder))
            first = Worker(repo, {"workers": 1}, AsyncMock(), AsyncMock())
            first.start()
            second = Worker(repo, {"workers": 1}, AsyncMock(), AsyncMock())
            with self.assertRaises(ValueError) as raised:
                second.start()
            self.assertIn("已有 NAI Studio 实例正在运行", str(raised.exception))
            await first.close()
            third = Worker(repo, {"workers": 1}, AsyncMock(), AsyncMock())
            third.start()
            await third.close()

    async def test_starting_twice_keeps_a_single_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Repository(Path(folder))
            worker = Worker(repo, {"workers": 1}, AsyncMock(), AsyncMock())
            worker.start()
            handle = worker.lock.handle
            worker.start()
            self.assertIs(worker.lock.handle, handle)
            await worker.close()
            self.assertIsNone(worker.lock)
