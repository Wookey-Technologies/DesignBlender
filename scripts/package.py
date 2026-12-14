# SPDX-License-Identifier: Apache-2.0
"""Stage only the installed add-on, build its zip, then test that zip."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from scripts.check_package import LIBRARIES, arguments, verify

PICTURES = Path("blender/fabric_pictures")
EIGEN_LICENSES = ("COPYING.MPL2", "COPYING.BSD", "COPYING.MINPACK", "COPYING.APACHE", "COPYING.README")
# GCC 13.3.0 source release, with whitespace runs replaced by a single space.
GCC_LICENSES = {
    "COPYING3": "0366f6619935ba5e41cf905e400e53d1a491751f103d3739d9e0aec22e171d92",
    "COPYING.RUNTIME": "5303f8f10d5f395d1e6ac85700b75b802078b1a2b59bdfa9b80fa5257c904056",
}


def eigen_notices(build, eigen):
    """Keep the leading notices of Eigen headers used by this build."""
    headers = set()
    for dependency in build.rglob("*.o.d"):
        for word in shlex.split(dependency.read_text(encoding="utf-8").replace("\\\n", "")):
            path = Path(word)
            if path.is_relative_to(eigen) and path.is_file():
                headers.add(path)
    for dependency in (build / "includes").glob("*.json"):
        data = json.loads(dependency.read_text(encoding="utf-8-sig"))["Data"]
        for name in data["Includes"]:
            path = Path(name)
            if path.is_relative_to(eigen) and path.is_file():
                headers.add(path)
    if not headers:
        raise ValueError("No Eigen header notices found in the native build")
    notices = []
    for path in sorted(headers):
        leading = re.match(r"(?:\s+|//[^\n]*(?:\n|$)|/\*[\s\S]*?\*/)*", path.read_text(encoding="utf-8")).group()
        notices.append(path.relative_to(eigen).as_posix() + "\n" + leading.strip())
    return "\n\n".join(notices) + "\n"


def gcc_licenses(folder):
    source = os.environ.get("GCC_LICENSE_DIR")
    if not source:
        raise ValueError("Set GCC_LICENSE_DIR to the folder with GCC's COPYING3 and COPYING.RUNTIME")
    target = folder / "licenses/GCC"
    target.mkdir(parents=True)
    for name, expected in GCC_LICENSES.items():
        path = Path(source) / name
        data = path.read_bytes()
        if hashlib.sha256(b" ".join(data.split())).hexdigest() != expected:
            raise ValueError(f"Expected the complete GCC release text in {path}")
        (target / name).write_bytes(data)


def stage(root, folder, eigen=None, platform="macos-arm64"):
    source = root / "designblender"
    library = LIBRARIES[platform]
    if not (source / library).is_file():
        raise FileNotFoundError(f"Missing {platform} solver: {source / library}. Build it first.")
    if eigen is None:
        eigen = Path((root / "build/native/eigen-source.txt").read_text(encoding="utf-8").strip())
    template = (source / "blender_manifest.toml").read_text(encoding="utf-8")
    manifest = tomllib.loads(template)
    if manifest.get("platforms") != ["macos-arm64"]:
        raise ValueError("The source manifest must declare only macos-arm64")
    staged = re.sub(r"^platforms\s*=.*$", f'platforms = ["{platform}"]', template, flags=re.M)
    if tomllib.loads(staged).get("platforms") != [platform]:
        raise ValueError(f"Could not set the package platform to {platform}")
    for path in [*source.rglob("*.py"), *(source / PICTURES).glob("*.jpg"), source / "blender/mannequins.blend"]:
        relative = path.relative_to(source)
        if any(part.startswith(".") or part in ("tests", "__pycache__", "bin") for part in relative.parts):
            continue
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    # Keep the same searchable guide sections in the installed CLI.
    (folder / "guide").mkdir()
    for page in (root / "docs/guide").glob("*.md"):
        shutil.copyfile(page, folder / "guide" / page.name)
    (folder / "blender_manifest.toml").write_text(staged, encoding="utf-8")
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(root / name, folder / name)
        target = folder / "licenses/SansarClothFit" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "native/SansarClothFit" / name, target)
    shutil.copyfile(root / "licenses/CC0-1.0.txt", folder / "licenses/CC0-1.0.txt")
    target = folder / "licenses/Eigen"
    target.mkdir(parents=True)
    for name in EIGEN_LICENSES:
        shutil.copyfile(eigen / name, target / name)
    (target / "NOTICE").write_text(eigen_notices(root / "build/native", eigen), encoding="utf-8")
    if platform == "linux-x64":
        gcc_licenses(folder)
    (folder / library).parent.mkdir(parents=True)
    shutil.copyfile(source / library, folder / library)
    return f"{manifest['id']}-{manifest['version']}-{platform}.zip"


def audit_macos(library):
    def output(*args):
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)

    if output("lipo", "-archs", str(library)).strip() != "arm64":
        raise ValueError("The solver must contain only arm64 code")
    commands = output("otool", "-l", str(library))
    minimum = re.findall(r"\bminos (\S+)", commands)
    if minimum != ["13.0"] or not re.search(r"\bplatform (?:1|macos)\b", commands):
        raise ValueError("The solver must target macOS 13.0")
    if "LC_RPATH" in commands:
        raise ValueError("The solver must not search for developer libraries")
    dependencies = re.findall(
        r"cmd LC_(?:LOAD(?:_WEAK|_UPWARD)?|REEXPORT|LAZY_LOAD)_DYLIB\s+cmdsize \d+\s+name (\S+)", commands)
    if set(dependencies) != {"/usr/lib/libc++.1.dylib", "/usr/lib/libSystem.B.dylib"}:
        raise ValueError(f"Unexpected solver libraries: {dependencies}")
    subprocess.run(["codesign", "--verify", "--strict", str(library)], check=True)
    signature = output("codesign", "--display", "--verbose=2", str(library))
    if "Signature=adhoc" not in signature:
        raise ValueError("The package expects an ad hoc solver signature")
    print("Solver: arm64; macOS 13.0; libc++ and libSystem only; ad hoc signature verified", flush=True)


def audit_windows(library):
    def dump(option):
        return subprocess.check_output(["dumpbin", "/nologo", option, str(library)],
                                       env=dict(os.environ, VSLANG="1033"), encoding="utf-8", errors="replace")

    header = dump("/headers")
    if not (re.search(r"^\s*8664 machine \(x64\)", header, re.I | re.M)
            and re.search(r"File Type:\s*DLL\b", header, re.I)):
        raise ValueError("The Windows solver must be an x64 DLL")
    dependencies = {name.strip().lower() for name in dump("/dependents").splitlines()
                    if name.lower().rstrip().endswith(".dll") and not name.lstrip().lower().startswith("dump of file")}
    allowed = {"kernel32.dll", "advapi32.dll", "user32.dll"}
    if "kernel32.dll" not in dependencies or any(
            name not in allowed and not re.fullmatch(r"api-ms-win-core-[a-z0-9-]+\.dll", name)
            for name in dependencies):
        raise ValueError(f"Unexpected Windows solver libraries: {sorted(dependencies)}")
    if not re.search(r"\bdbs_version\b", dump("/exports")):
        raise ValueError("The Windows solver does not export dbs_version")
    print("Windows x64 solver dependencies:", sorted(dependencies), flush=True)


def audit_linux(library):
    def output(*args):
        return subprocess.check_output([*args, str(library)], env=dict(os.environ, LC_ALL="C"), text=True)

    header = output("readelf", "-h")
    if not (re.search(r"Class:\s+ELF64", header) and re.search(r"Machine:\s+Advanced Micro Devices X86-64", header)
            and re.search(r"Type:\s+DYN\b", header)):
        raise ValueError("The Linux solver must be an x86-64 shared library")
    dynamic = output("readelf", "-d")
    if re.search(r"\((?:RPATH|RUNPATH)\)", dynamic):
        raise ValueError("The Linux solver must not have a library search path")
    dependencies = set(re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", dynamic))
    allowed = {"libc.so.6", "libm.so.6", "libpthread.so.0", "librt.so.1", "libdl.so.2", "ld-linux-x86-64.so.2"}
    if "libc.so.6" not in dependencies or dependencies - allowed:
        raise ValueError(f"Unexpected Linux solver libraries: {sorted(dependencies)}")
    versions = set(re.findall(r"\bName: (\S+)", output("readelf", "--version-info")))
    if not versions or any(not re.fullmatch(r"GLIBC_\d+(?:\.\d+)+", v)
                           or tuple(map(int, v[6:].split("."))) > (2, 28) for v in versions):
        raise ValueError(f"Build with glibc 2.28 or older. Required symbols: {sorted(versions)}")
    linked = output("ldd")
    resolved = {Path(line.split()[0]).name for line in linked.splitlines() if line.strip()}
    if "not found" in linked or resolved - allowed - {"linux-vdso.so.1"} or dependencies - resolved:
        raise ValueError(f"Unexpected Linux solver dependencies:\n{linked}")
    print("Linux x64 solver dependencies:", linked, flush=True)


def check_contents(archive, folder):
    expected = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        if set(names) != expected or len(names) != len(expected):
            raise ValueError("The zip must contain exactly the staged add-on and licenses")


def main():
    import bpy

    platform = arguments().platform
    library = LIBRARIES[platform]
    blender = bpy.app.binary_path
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="package-") as temporary:
        folder = Path(temporary) / "extension"
        folder.mkdir()
        archive = Path(temporary) / stage(ROOT, folder, platform=platform)
        if platform == "macos-arm64":
            subprocess.run(["codesign", "--force", "--sign", "-", str(folder / library)], check=True)
            audit_macos(folder / library)
        elif platform == "windows-x64":
            audit_windows(folder / library)
        else:
            audit_linux(folder / library)
        subprocess.run([blender, "--factory-startup", "--command", "extension", "build",
                        "--source-dir", str(folder), "--output-filepath", str(archive)], check=True)
        subprocess.run([blender, "--factory-startup", "--command", "extension", "validate", str(archive)], check=True)
        check_contents(archive, folder)
        verify(blender, archive, platform)
        shutil.copyfile(archive, dist / archive.name)
    print(f"Package passed: {dist / archive.name}", flush=True)


if __name__ == "__main__":
    main()
