"""Content-addressed model registry with gated promotion and rollback."""
import hashlib
import json
import sqlite3
from pathlib import Path


class GateFailed(Exception):
    pass


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "registry.db")
        self.db.executescript("""
            create table if not exists versions(
                id integer primary key, digest text unique not null, metrics text not null);
            create table if not exists history(
                seq integer primary key, version integer not null references versions(id),
                action text not null, reason text not null);
        """)

    def register(self, artifact: bytes, metrics: dict) -> int:
        digest = hashlib.sha256(artifact).hexdigest()
        (self.root / "blobs" / digest).write_bytes(artifact)
        with self.db:
            self.db.execute("insert or ignore into versions(digest, metrics) values (?, ?)",
                            (digest, json.dumps(metrics, sort_keys=True)))
        return self.db.execute("select id from versions where digest = ?", (digest,)).fetchone()[0]

    def metrics(self, version):
        row = self.db.execute("select metrics from versions where id = ?", (version,)).fetchone()
        if row is None:
            raise KeyError(f"unknown version {version}")
        return json.loads(row[0])

    def load(self, version) -> bytes:
        row = self.db.execute("select digest from versions where id = ?", (version,)).fetchone()
        if row is None:
            raise KeyError(f"unknown version {version}")
        data = (self.root / "blobs" / row[0]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row[0]:
            raise GateFailed(f"version {version} is corrupt")
        return data

    def _stack(self):
        stack = []
        for version, action in self.db.execute("select version, action from history order by seq"):
            if action == "promote":
                stack.append(version)
            else:
                stack.pop()
        return stack

    def production(self):
        stack = self._stack()
        return stack[-1] if stack else None

    def promote(self, version, max_auc_drop=0.002, max_log_loss_rise=0.005):
        new = self.metrics(version)
        self.load(version)
        current = self.production()
        if current is not None:
            old = self.metrics(current)
            if old["auc"] - new["auc"] > max_auc_drop:
                raise GateFailed(f"AUC {new['auc']:.4f} is below production {old['auc']:.4f}")
            if new["log_loss"] - old["log_loss"] > max_log_loss_rise:
                raise GateFailed(f"log loss {new['log_loss']:.4f} is above production {old['log_loss']:.4f}")
        with self.db:
            self.db.execute("insert into history(version, action, reason) values (?, 'promote', 'gates passed')",
                            (version,))

    def rollback(self, reason):
        stack = self._stack()
        if len(stack) < 2:
            raise GateFailed("no earlier version to roll back to")
        with self.db:
            self.db.execute("insert into history(version, action, reason) values (?, 'rollback', ?)",
                            (stack[-1], reason))
        return stack[-2]
