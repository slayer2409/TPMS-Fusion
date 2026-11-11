"""Downloads the maths libraries the add-in needs, for whatever Python Fusion is running.

Standard library only (it has to work before anything else is installed). Libraries go
into lib/<python>-<platform>/, so when a Fusion update brings a new Python version the
add-in simply asks to download the matching set again.

Each file comes from PyPI (the official Python package index) and is checked against the
SHA-256 checksum PyPI publishes before it is unpacked.
"""
import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

PACKAGES = ["numpy", "scipy", "scikit-image", "lazy-loader", "pyamg"]
MARKER = "installed.json"


def python_tag():
    return f"cp{sys.version_info[0]}{sys.version_info[1]}"


def platform_info():
    """(system, machine) normalised: ("mac", "arm64"|"x86_64"), ("win", "amd64"), ("linux", ..)."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin":
        return "mac", "arm64" if machine in ("arm64", "aarch64") else "x86_64"
    if system == "Windows":
        return "win", "arm64" if machine == "arm64" else "amd64"
    return "linux", machine


def lib_key():
    system, machine = platform_info()
    return f"{python_tag()}-{system}-{machine}"


def lib_dir(addin_dir):
    return os.path.join(addin_dir, "lib", lib_key())


def is_installed(addin_dir):
    return os.path.exists(os.path.join(lib_dir(addin_dir), MARKER))


# ---------------------------------------------------------------------------
# Choosing the right file for this Python and computer
# ---------------------------------------------------------------------------
def _version_key(version):
    """Sortable key for plain release versions like 2.3.1; None for pre-releases."""
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        return None
    return tuple(int(p) for p in version.split("."))


def _platform_ok(tag, system, machine, os_version):
    if tag == "any":
        return True
    if system == "win":
        return tag == f"win_{machine}"
    if system == "mac":
        m = re.fullmatch(r"macosx_(\d+)_(\d+)_(\w+)", tag)
        return bool(m) and m.group(3) in (machine, "universal2") and \
            (int(m.group(1)), int(m.group(2))) <= os_version
    m = re.fullmatch(r"manylinux_(\d+)_(\d+)_(\w+)", tag)          # Linux: used for testing
    if m:
        return m.group(3) == machine and (int(m.group(1)), int(m.group(2))) <= os_version
    return tag == f"manylinux2014_{machine}" and os_version >= (2, 17)


def wheel_ok(filename, py=None, system=None, machine=None, os_version=None):
    """True if this wheel file runs on the given Python / computer (default: this one)."""
    if not filename.endswith(".whl"):
        return False
    parts = filename[:-4].split("-")
    if len(parts) < 5:
        return False
    py_tags, abi_tags, plat_tags = parts[-3].split("."), parts[-2].split("."), parts[-1].split(".")
    py = py or sys.version_info[:2]
    if system is None:
        system, machine = platform_info()
    if os_version is None:
        os_version = _os_version(system)
    ours = f"cp{py[0]}{py[1]}"
    python_fits = False
    for p in py_tags:
        for a in abi_tags:
            if p == ours and a == ours:
                python_fits = True
            elif a == "abi3" and re.fullmatch(r"cp3\d+", p) and int(p[3:]) <= py[1]:
                python_fits = True
            elif a == "none" and p in ("py3", f"py{py[0]}", "py2.py3"):
                python_fits = True
    return python_fits and any(_platform_ok(t, system, machine, os_version) for t in plat_tags)


def _os_version(system):
    if system == "mac":
        parts = (platform.mac_ver()[0] or "11.0").split(".")
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    if system == "linux":
        parts = (platform.libc_ver()[1] or "2.17").split(".")
        return int(parts[0]), int(parts[1])
    return (0, 0)


def choose_file(metadata, **target):
    """Newest release of a package that has a file for this Python: (version, file info)."""
    releases = [(k, v) for v in metadata["releases"] if (k := _version_key(v))]
    for _, version in sorted(releases, reverse=True):
        for info in metadata["releases"][version]:
            if not info.get("yanked") and wheel_ok(info["filename"], **target):
                return version, info
    return None, None


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
def _fetch(url, dest=None):
    """Download url (to a file if dest is given, else return bytes). Falls back to curl,
    which uses the computer's own certificates, when Python's are missing."""
    try:
        try:
            response = urllib.request.urlopen(url, timeout=120)
        except (ssl.SSLError, urllib.error.URLError) as exc:
            if "CERTIFICATE" not in str(exc).upper():
                raise
            raise RuntimeError("certificates") from exc
        data = response.read()
        if dest:
            with open(dest, "wb") as fh:
                fh.write(data)
            return None
        return data
    except Exception as first:
        curl = shutil.which("curl")
        if not curl:
            raise
        out = dest or tempfile.mktemp(suffix=".tmp")
        flags = {"creationflags": 0x08000000} if os.name == "nt" else {}   # no console window
        done = subprocess.run([curl, "-fsSL", "--retry", "2", "-o", out, url],
                              capture_output=True, **flags)
        if done.returncode != 0:
            raise RuntimeError(f"download failed ({first}); curl: "
                               f"{done.stderr.decode(errors='ignore').strip()}")
        if dest:
            return None
        with open(out, "rb") as fh:
            data = fh.read()
        os.remove(out)
        return data


def install(addin_dir, progress=None):
    """Download and unpack every library into lib/<key>/. progress(step, total, text)."""
    target = lib_dir(addin_dir)
    staging = target + ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    total = 2 * len(PACKAGES)
    versions = {}
    try:
        for i, name in enumerate(PACKAGES):
            if progress:
                progress(2 * i, total, f"Finding {name}")
            metadata = json.loads(_fetch(f"https://pypi.org/pypi/{name}/json"))
            version, info = choose_file(metadata)
            if not info:
                raise RuntimeError(f"{name} has no version yet for Python "
                                   f"{sys.version_info[0]}.{sys.version_info[1]} on {lib_key()}")
            if progress:
                progress(2 * i + 1, total, f"Downloading {name} {version} "
                                           f"({info['size'] / 1e6:.0f} MB)")
            wheel = os.path.join(staging, info["filename"])
            _fetch(info["url"], wheel)
            digest = hashlib.sha256()
            with open(wheel, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != info["digests"]["sha256"]:
                raise RuntimeError(f"{name}: the downloaded file is damaged (checksum mismatch)")
            with zipfile.ZipFile(wheel) as archive:
                root = os.path.realpath(staging)
                for member in archive.namelist():          # refuse paths that escape the folder
                    if not os.path.realpath(os.path.join(staging, member)).startswith(root):
                        raise RuntimeError(f"{name}: unsafe path in package")
                archive.extractall(staging)
            os.remove(wheel)
            versions[name] = version
        with open(os.path.join(staging, MARKER), "w") as fh:
            json.dump({"key": lib_key(), "packages": versions}, fh, indent=2)
        shutil.rmtree(target, ignore_errors=True)
        os.replace(staging, target)
        if progress:
            progress(total, total, "Done")
        return versions
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":                                  # manual use: python lib_installer.py
    here = os.path.dirname(os.path.abspath(__file__))
    print("Installing into", lib_dir(here))
    print(install(here, lambda i, n, text: print(f"  [{i}/{n}] {text}")))
