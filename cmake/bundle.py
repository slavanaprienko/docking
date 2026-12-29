"""Assemble a portable CPU download from a Git source archive and a CPack package."""
import argparse
from contextlib import ExitStack
import gzip
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryDirectory


def files(archive, prefix):
    """Accept regular members under a single canonical archive root."""
    members = {}
    for f in archive:
        path = PurePosixPath(f.name)
        if (not path.parts or path.parts[0] != prefix or path.as_posix() != f.name.rstrip("/")
                or ".." in path.parts or "\\" in f.name or f.issparse()
                or not (f.isreg() or f.isdir())):
            raise ValueError(f"Unexpected path or entry {f.name!r}")
        name = path.relative_to(prefix).as_posix()
        if name in members or name == "." and not f.isdir():
            raise ValueError(f"Invalid or repeated entry {f.name!r}")
        members[name] = f
    for name in members:
        for parent in PurePosixPath(name).parents:
            if parent.as_posix() in members and not members[parent.as_posix()].isdir():
                raise ValueError(f"Invalid parent {parent!s}")
    return {name: member for name, member in members.items() if member.isreg()}


def binary_names(platform):
    suffix = "dylib" if platform == "Darwin-arm64" else "so"
    return ("bin/docking", "bin/docking-pose-archive", f"lib/libdocking-rigid.{suffix}",
            f"lib/libdocking-template-matcher.{suffix}")


def matches(platform, header):
    if platform == "Darwin-arm64":
        return header[:8] == bytes.fromhex("cf fa ed fe 0c 00 00 01")
    return header[:6] == b"\x7fELF\x02\x01" and header[18:20] == b"\x3e\x00"


def data(archive, item):
    with archive.extractfile(item) as f:
        return f.read()


def payload(source, native, filename):
    match = re.fullmatch(r"docking-native-(\d+\.\d+\.\d+)-(Linux-x86_64|Darwin-arm64)\.tar\.gz", filename)
    if not match:
        raise ValueError("Use a Linux x86_64 or macOS arm64 native package")
    version, platform = match.groups()
    src = files(source, f"docking-{version}-source")
    built = files(native, f"docking-native-{version}-{platform}")
    if any(name.split("/")[0] == "build" for name in src):
        raise ValueError("The source archive already includes build outputs")
    project = data(source, src["CMakeLists.txt"]).decode()
    if f"project(docking VERSION {version} " not in project:
        raise ValueError("Different source and native versions")
    for part in ("pose-pool.fdpose", "pb-pairwise.fdweights", "casf-two-range.fdweights"):
        if data(source, src[f"benchmarks/weights/{part}"]) != data(native, built[f"share/docking/weights/{part}"]):
            raise ValueError(f"Model mismatch for {part}")
    if not src["bin/docking"].mode & 0o111:
        raise ValueError("Missing the executable frontend")
    result = {name: (source, item) for name, item in src.items()}
    for name in binary_names(platform):
        item = built[name]
        if item.size == 0 or (name.startswith("bin/") and not item.mode & 0o111):
            raise ValueError(f"Missing or unusable native file {name}")
        with native.extractfile(item) as stream:
            if not matches(platform, stream.read(20)):
                raise ValueError(f"Wrong platform for {name}")
        result["build/" + PurePosixPath(name).name] = native, item
    return f"docking-{version}-{platform}", int(src["CMakeLists.txt"].mtime), result


def bundle(source, native, output, reduce=None, jade_extension=None, truss_extensions=None,
           saros_extensions=None):
    output.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        src = stack.enter_context(tarfile.open(source, "r:gz"))
        built = stack.enter_context(tarfile.open(native, "r:gz"))
        # Bind the platform and version to the CPack filename and check both archive roots.
        prefix, epoch, items = payload(src, built, native.name)
        platform = prefix.split("-", 2)[2]
        extras = {}
        abi = "darwin" if platform == "Darwin-arm64" else "x86_64-linux-gnu"

        def extension(engine, directory, stem, path):
            filename = f"_{stem}.cpython-312-{abi}.so"
            name = f"docking/{directory}/{filename}"
            if path.name != filename or name in items or path.is_symlink():
                raise ValueError(f"Unexpected {engine} extension name, ABI or duplicate")
            binary = path.read_bytes()
            if not matches(platform, binary[:20]) or f"PyInit__{stem}".encode() not in binary:
                raise ValueError(f"Wrong {engine} extension for this platform")
            if any(p in binary for p in (b"/Users/", b"/home/", b"/private/var/folders/")):
                raise ValueError(f"Local paths in {engine} extension")
            extras[name] = path

        if jade_extension is not None:
            for required in ("bin/jade", "docking/rapids/jade.json", "docking/rapids/requirements.txt",
                             "docking/tributary/native/module.cpp"):
                if required not in items:
                    raise ValueError(f"Missing Jade runtime file {required}")
            extension("Jade", "tributary", "rill", jade_extension)
        if truss_extensions is not None:
            if jade_extension is None:
                raise ValueError("Truss also requires the Rill extension via --jade-extension")
            for required in ("bin/truss", "docking/keystone/truss.json", "docking/keystone/truss.py"):
                if required not in items:
                    raise ValueError(f"Missing Truss runtime file {required}")
            for stem in ("key", "skin", "trellis"):
                path = truss_extensions / f"_{stem}.cpython-312-{abi}.so"
                if not path.is_file():
                    raise ValueError(f"Missing Truss extension {path.name}")
                extension("Truss", "keystone", stem, path)
        if saros_extensions is not None:
            if truss_extensions is None:
                raise ValueError("Saros requires --truss-extensions and --jade-extension")
            for required in ("bin/saros", "docking/saros/model.py", "docking/saros/model.json",
                             "docking/saros/requirements.txt"):
                if required not in items:
                    raise ValueError(f"Missing Saros runtime file {required}")
            for stem in ("libration", "sundog"):
                path = saros_extensions / f"_{stem}.cpython-312-{abi}.so"
                if not path.is_file():
                    raise ValueError(f"Missing Saros extension {path.name}")
                extension("Saros", "saros", stem, path)
        if reduce is not None:
            for name in ("reduce/LICENSE", "reduce/NOTICE", "reduce/libpdb/LICENSE.txt",
                         "reduce/toolclasses/LICENSE.txt", "reduce/reduce_src/LICENSE.txt",
                         "pdb2pqr/AMBER.DAT", "pdb2pqr/COPYING"):
                if "third_party/" + name not in items:
                    raise ValueError(f"Missing third-party file {name}")
            with reduce.open("rb") as tool:
                if not matches(platform, tool.read(20)):
                    raise ValueError(f"Wrong Reduce executable for {platform}")
            extras["build/reduce"] = reduce
        target = output / (prefix + ".tar.gz")
        if target.exists():
            raise FileExistsError(target)
        tmp = Path(stack.enter_context(TemporaryDirectory(dir=output))) / target.name
        with tmp.open("wb") as file, \
                gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=epoch, compresslevel=6) as stream, \
                tarfile.open(fileobj=stream, mode="w|", format=tarfile.USTAR_FORMAT) as out:
            for name, (archive, item) in sorted(items.items()):
                record = tarfile.TarInfo(prefix + "/" + name)
                record.mtime = epoch
                record.mode = 0o755 if item.mode & 0o111 else 0o644
                record.size = item.size
                with archive.extractfile(item) as content:
                    out.addfile(record, content)
            for name, path in sorted(extras.items()):
                record = tarfile.TarInfo(prefix + "/" + name)
                record.mtime = epoch
                record.mode = 0o755
                record.size = path.stat().st_size
                with path.open("rb") as f:
                    out.addfile(record, f)
        tmp.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path, help="Directory for the combined .tar.gz")
    parser.add_argument("--reduce", type=Path, help="Reduce executable for the target platform")
    parser.add_argument("--jade-extension", type=Path, help="CPython 3.12 Rill extension for Jade")
    parser.add_argument("--truss-extensions", type=Path,
                        help="Directory with the CPython 3.12 Key, Skin and Trellis modules")
    parser.add_argument("--saros-extensions", type=Path,
                        help="Directory with the CPython 3.12 Libration and Sundog modules")
    args = parser.parse_args()
    print(bundle(args.source, args.native, args.output, args.reduce, args.jade_extension,
                 args.truss_extensions, args.saros_extensions))
