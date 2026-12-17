"""Independent build copies. Publish only declared files after verification."""
import hashlib
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .sandbox import confine


def output_path(root: Path, name: str) -> Path:
    path = Path(name.replace("\\", "/"))
    if (not path.parts or path.anchor or ".." in path.parts or any(
            part.lower() in (".agentfw", ".git", ".env", ".venv", "__pycache__", "node_modules")
            or part.lower().startswith(".env.")
            or part.endswith((" ", ".")) or any(c in part for c in '*?:<>|"')
            for part in path.parts)):
        raise ValueError(f"invalid output path {name!r}")
    target = confine(root, str(path))
    if target != root.resolve() / path or target.is_dir():
        raise ValueError(f"output must be a regular file, not a link or directory: {name}")
    return target


def batch(ready, limit):
    selected, occupied = [], set()
    for task in ready:
        if not task.files:
            if not selected:
                return [task]
            continue
        names = {p.casefold() for p in task.files}
        if any(a == b or a.startswith(b + "/") or b.startswith(a + "/") for a in names for b in occupied):
            continue
        occupied.update(names)
        selected.append(task)
        if len(selected) == limit:
            break
    return selected


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest() if path.exists() else None


def _ignore(directory, names):
    skip = shutil.ignore_patterns(".git", ".agentfw", ".env", ".env.*", "__pycache__", ".venv", "node_modules")
    ignored = skip(directory, names)
    for name in names:
        path = Path(directory) / name
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            ignored.add(name)
    return ignored


class BuildCopy:
    def __init__(self, root, work, files):
        self.root, self.work = root, work
        self.base = {name: digest(output_path(root, name)) for name in files}
        shutil.copytree(root, work, ignore=_ignore, dirs_exist_ok=True)
        if any(digest(output_path(work, name)) != original for name, original in self.base.items()):
            raise ValueError("inconsistent workspace snapshot")

    def publish(self):
        changes = []
        for name, original in self.base.items():
            src, dst = output_path(self.work, name), output_path(self.root, name)
            if digest(dst) != original:
                raise ValueError(f"concurrent edit to {name}, retry with current contents")
            if digest(src) != original:
                changes.append((src, dst))
        # Stage backups so partial filesystem errors can be rolled back.
        with tempfile.TemporaryDirectory(dir=self.root / ".agentfw") as tmp:
            undo = []
            try:
                for i, (src, dst) in enumerate(changes):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    backup = Path(tmp) / str(i)
                    if dst.exists():
                        shutil.copy2(dst, backup)
                    undo.append((dst, backup))
                    if src.exists():
                        os.replace(src, dst)
                    else:
                        dst.unlink()
            except OSError:
                for dst, backup in reversed(undo):
                    if backup.exists():
                        os.replace(backup, dst)
                    else:
                        dst.unlink(missing_ok=True)
                raise


@contextmanager
def build_copy(root, files):
    with tempfile.TemporaryDirectory(dir=root / ".agentfw") as tmp:
        yield BuildCopy(root, Path(tmp), files)
