"""Run inside the locked lab slot with system Python, never the owner's interpreter.

Container/image IDs are checked by the caller. Bind-mounted tools can change without
an image rebuild: include their installed files, not just versions from the checkout.
Stat identity (including ctime) is local to this slot; do not share evidence across slots.
"""
import hashlib
import os
from pathlib import Path
import shutil


def scan(add, path):
    # Dir mtimes change when an interpreter writes .pyc. Their names/modes plus the
    # identities of their children describe the installed layout without that noise.
    if path.is_symlink():
        add(str(path), os.readlink(path))
    elif path.is_dir():
        add(str(path), path.stat().st_mode)
        for entry in sorted(os.scandir(path), key=lambda e: e.name):
            if entry.name != '__pycache__':
                if entry.is_dir(follow_symlinks=False):
                    scan(add, Path(entry.path))
                else:
                    leaf(add, entry.path)
    else:
        leaf(add, path)

def leaf(add, path):
    st = os.lstat(path)
    add(str(path), st.st_mode, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)


def identity():
    h = hashlib.sha256()
    def add(*parts):
        h.update(repr(parts).encode('utf-8', 'surrogateescape') + b'\0')

    add(tuple(os.uname()), sorted(os.sched_getaffinity(0)))
    for key in sorted(os.environ):
        if key in ('HOME', 'PATH', 'CI', 'LANG', 'TZ', 'NODE_OPTIONS', 'PYTHONPATH', 'PYTEST_ADDOPTS') or key.startswith(('HERMES_', '__HERMES_', 'PYTEST_')):
            add(key, os.environ[key])
    for name in ('cpu.max', 'memory.max', 'pids.max'):
        add(name, (Path('/sys/fs/cgroup') / name).read_bytes())
    home = Path.home()
    tools = home / '.hermes/tools'
    python = Path(os.environ['__HERMES_TEST_PYTHON'])
    for path in (home / '.lab-env', tools / 'facts.json', python, Path('node_modules/.pnpm/lock.yaml')):
        leaf(add, path.resolve(strict=True))
    for name in ('node', 'pnpm', 'uv', 'git'):
        exe = shutil.which(name)
        if not exe:
            raise FileNotFoundError(name)
        leaf(add, Path(exe).resolve(strict=True))
    for path in (tools, python.parent.parent, python.resolve().parent.parent,
                 *node_roots(), home / '.hermes/pytest_live_guard.py', Path('/var/lib/dpkg/status')):
        if path.exists():
            scan(add, path.resolve())
    return h.hexdigest()


def node_roots():
    # Workspace links normally resolve into the top-level pnpm virtual store. Include
    # the per-package link layouts too, including a workspace added on a later base.
    def failed(error):
        raise error

    for root, dirs, _ in os.walk('.', onerror=failed):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']
        if 'node_modules' in dirs:
            yield Path(root) / 'node_modules'
            dirs.remove('node_modules')


if __name__ == '__main__':
    print(identity())
