# SPDX-License-Identifier: Apache-2.0
"""Stage only the installed add-on, build its zip, then test that zip."""

from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

PLATFORM = "macos-arm64"
LIBRARY = Path("solver/bin/designblender_solver.dylib")
PICTURES = Path("blender/fabric_pictures")
EIGEN_LICENSES = ("COPYING.MPL2", "COPYING.BSD", "COPYING.MINPACK", "COPYING.APACHE", "COPYING.README")


def eigen_notices(build, eigen):
    """Keep the leading notices of Eigen headers used by this build."""
    headers = set()
    for dependency in build.rglob("*.o.d"):
        for word in shlex.split(dependency.read_text().replace("\\\n", "")):
            path = Path(word)
            if path.is_relative_to(eigen) and path.is_file():
                headers.add(path)
    if not headers:
        raise ValueError("No Eigen header notices found in the native build")
    notices = []
    for path in sorted(headers):
        leading = re.match(r"(?:\s+|//[^\n]*(?:\n|$)|/\*[\s\S]*?\*/)*", path.read_text()).group()
        notices.append(str(path.relative_to(eigen)) + "\n" + leading.strip())
    return "\n\n".join(notices) + "\n"


def stage(root, folder, eigen):
    source = root / "designblender"
    manifest = tomllib.loads((source / "blender_manifest.toml").read_text())
    if manifest.get("platforms") != [PLATFORM]:
        raise ValueError("The package manifest must declare only macos-arm64")
    for path in [*source.rglob("*.py"), *(source / PICTURES).glob("*.jpg")]:
        relative = path.relative_to(source)
        if any(part.startswith(".") or part in ("tests", "__pycache__", "bin") for part in relative.parts):
            continue
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(source / "blender_manifest.toml", folder / "blender_manifest.toml")
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(root / name, folder / name)
        target = folder / "licenses/SansarClothFit" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "native/SansarClothFit" / name, target)
    target = folder / "licenses/Eigen"
    target.mkdir(parents=True)
    for name in EIGEN_LICENSES:
        shutil.copyfile(eigen / name, target / name)
    (target / "NOTICE").write_text(eigen_notices(root / "build/native", eigen))
    (folder / LIBRARY).parent.mkdir(parents=True)
    shutil.copyfile(source / LIBRARY, folder / LIBRARY)
    return f"{manifest['id']}-{manifest['version']}-{PLATFORM}.zip"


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


def check_contents(archive, folder):
    expected = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        if set(names) != expected or len(names) != len(expected):
            raise ValueError("The zip must contain exactly the staged add-on and licenses")


def main():
    import bpy

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from scripts.check_package import verify

    blender = bpy.app.binary_path
    dist = root / "dist"
    dist.mkdir(exist_ok=True)
    eigen = Path((root / "build/native/eigen-source.txt").read_text().strip())
    with tempfile.TemporaryDirectory(prefix="package-", dir=root / "build") as temporary:
        folder = Path(temporary) / "extension"
        folder.mkdir()
        archive = Path(temporary) / stage(root, folder, eigen)
        subprocess.run(["codesign", "--force", "--sign", "-", str(folder / LIBRARY)], check=True)
        audit_macos(folder / LIBRARY)
        subprocess.run([blender, "--factory-startup", "--command", "extension", "build",
                        "--source-dir", str(folder), "--output-filepath", str(archive)], check=True)
        subprocess.run([blender, "--factory-startup", "--command", "extension", "validate", str(archive)], check=True)
        check_contents(archive, folder)
        verify(blender, archive)
        shutil.copyfile(archive, dist / archive.name)
    print(f"Package passed: {dist / archive.name}", flush=True)


if __name__ == "__main__":
    main()
