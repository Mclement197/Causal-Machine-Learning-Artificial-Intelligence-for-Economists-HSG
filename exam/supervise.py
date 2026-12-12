"""Bound a local process tree by an absolute wall-clock time, including a busy fit()."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import signal
import subprocess
import threading
from time import monotonic


@contextmanager
def process_tree(proc):
    if os.name != "nt":
        try:
            yield
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return
    # Put the waiting worker in a Windows Job before allowing it to spawn any
    # children. Closing our last handle kills all descendants, including loky.
    import ctypes as ct
    from ctypes import wintypes as w
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    size = ct.c_size_t
    class Basic(ct.Structure):
        _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", w.DWORD),
                    ("min_ws", size), ("max_ws", size), ("active", w.DWORD), ("affinity", size),
                    ("priority", w.DWORD), ("schedule", w.DWORD)]
    class Extended(ct.Structure):
        _fields_ = [("basic", Basic), ("io", ct.c_uint64*6), ("memory", size*4)]
    kernel.CreateJobObjectW.argtypes = [ct.c_void_p, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    try:
        info = Extended()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info)):
            raise ct.WinError(ct.get_last_error())
        if not kernel.AssignProcessToJobObject(job, int(proc._handle)):
            raise ct.WinError(ct.get_last_error())
        yield
    finally:
        kernel.CloseHandle(job)


def supervised(command, cwd, until, log, *, env=None, heartbeat=30):
    limit = datetime.fromisoformat(until) if until else None
    def remaining():
        return (limit-datetime.now(timezone.utc)).total_seconds() if limit else float("inf")
    if remaining() <= 0:
        return "deadline"
    started = monotonic()
    proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                            start_new_session=os.name != "nt",
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
    def forward():
        for line in proc.stdout:
            log(line.rstrip())
    reader = threading.Thread(target=forward, daemon=True)
    reader.start()
    try:
        with process_tree(proc):
            proc.stdin.write("start\n")
            proc.stdin.close()
            while remaining() > 0:
                try:
                    return "finished" if proc.wait(timeout=min(heartbeat, max(0, remaining()))) == 0 else "failed"
                except subprocess.TimeoutExpired:
                    if remaining() > 0:
                        log(f"Heartbeat: worker active, {monotonic()-started:.0f}s elapsed; cutoff {until or 'none'}.")
            return "deadline"
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        reader.join()
        proc.stdout.close()
