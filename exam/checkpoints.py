"""Immutable task artifacts. The atomic manifest is the commit record."""

from datetime import datetime, timezone
from time import monotonic
from urllib.parse import quote
from uuid import uuid4

from .config import require
from .files import file_hash, fingerprint, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def task_key(*parts):
    return "/".join(quote(str(p), safe="") for p in parts)


class Store:
    def __init__(self, root, manifest):
        self.root = root
        self.m = manifest
        self.checked = set()
        self.on_complete = None

    def save(self):
        self.m["updated_utc"] = now()
        write_json(self.root/"manifest.json", self.m)

    def signature(self, key, entry):
        return fingerprint([self.m["run_id"], self.m["analysis_identity"], self.m["cohort_sha256"], key,
                            entry["directory"], entry["hashes"], entry["dependencies"]])

    def verify(self, key, visiting=()):
        entry = self.m["tasks"][key]
        require(entry["status"] == "complete", f"{key}: {entry['status']}")
        try:
            dest = (self.root/entry["directory"]).resolve()
            require(dest.is_relative_to((self.root/"checkpoints").resolve()), f"{key}: invalid artifact directory")
            if key not in self.checked:
                require(key not in visiting and entry.get("signature") == self.signature(key, entry),
                        f"{key}: incompatible or damaged checkpoint receipt")
                for dep, signature in entry["dependencies"].items():
                    self.verify(dep, (*visiting, key))
                    require(self.m["tasks"][dep]["signature"] == signature, f"{key}: changed dependency {dep}")
                require(entry["hashes"], f"{key}: no sealed artifacts")
                for name, digest in entry["hashes"].items():
                    path = (dest/name).resolve()
                    require(path.is_relative_to(dest) and path.is_file() and file_hash(path) == digest,
                            f"{key}: corrupt or missing artifact {name}")
                self.checked.add(key)
                entry["verified_in"] = self.m["attempt"]
        except (KeyError, OSError, ValueError) as exc:
            entry.update(status="corrupt", error=str(exc))
            self.save()
            raise
        return dest

    def task(self, key, build, deps=()):
        tasks = self.m["tasks"]
        previous = tasks.get(key, {})
        if previous.get("status") == "complete":
            dest = self.verify(key)
            print(f"Reuse {key}: {dest}", flush=True)
            return dest
        require(previous.get("status") != "corrupt", f"{key}: rejected corrupt checkpoint; start a new run")
        # A failed shared prerequisite is retried on the next invocation, not
        # once for every dependent question in the same invocation.
        require(previous.get("attempt") != self.m["attempt"], f"{key}: already failed in this attempt")
        cutoff = self.m["timing"]["compute_cutoff"]
        if cutoff and now() >= cutoff:
            raise TimeoutError("Computation cutoff reached")
        dest = self.root/"checkpoints"/(key.split("/")[0]+"-"+uuid4().hex[:12])
        dest.mkdir(parents=True)
        started = monotonic()
        entry = tasks[key] = dict(status="running", started_utc=now(), attempt=self.m["attempt"],
                                  directory=dest.relative_to(self.root).as_posix())
        self.save()
        print(f"Start {key} at {entry['started_utc']}", flush=True)
        try:
            build(dest)
            hashes = {p.relative_to(dest).as_posix(): file_hash(p) for p in sorted(dest.rglob("*")) if p.is_file()}
            require(hashes and all((dest/name).stat().st_size for name in hashes), f"{key}: missing or empty artifacts")
            entry.update(hashes=hashes, dependencies={d: tasks[d]["signature"] for d in deps})
            entry.update(status="complete", signature=self.signature(key, entry), verified_in=self.m["attempt"])
            self.checked.add(key)
        except BaseException as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            entry.update(seconds=monotonic()-started, finished_utc=now())
            self.save()
            print(f"{key}: {entry['status']} after {entry['seconds']:.2f}s · {dest}", flush=True)
        if self.on_complete:
            self.on_complete(key)
        return dest
