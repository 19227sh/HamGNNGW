"""Verify and unpack the graph-data-v1 assets using only Python's standard library."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import tarfile


PREFIX = "HamGNNGW-paper-graphs-v1.tar.gz.part-"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class VolumeReader(io.RawIOBase):
    """Present numbered compressed volumes as one non-seekable byte stream."""

    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            size = 1024 * 1024
        output = bytearray()
        while len(output) < size:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.current = path.open("rb")
            block = self.current.read(size - len(output))
            if not block:
                self.current.close()
                self.current = None
            else:
                output.extend(block)
        return bytes(output)

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def extract(parts, destination):
    checksums = {}
    for line in (parts / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if (not name.startswith(PREFIX) or len(name) != len(PREFIX) + 3
                or not name[len(PREFIX):].isdigit() or name in checksums
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("Invalid volume checksum entry: " + name)
        checksums[name] = digest
    if not checksums:
        raise ValueError("No volumes listed in SHA256SUMS")
    names = sorted(checksums)
    expected_names = [PREFIX + "%03d" % i for i in range(len(names))]
    if names != expected_names:
        raise ValueError("Volume numbering is incomplete")
    actual_names = {p.name for p in parts.glob(PREFIX + "*") if p.is_file()}
    if actual_names != set(names):
        raise ValueError("Downloaded volume set differs from SHA256SUMS")
    for name in names:
        path = parts / name
        if sha256_file(path) != checksums[name]:
            raise ValueError("Volume SHA-256 mismatch: " + name)
        print("Verified " + name, flush=True)

    report = json.loads((parts / "FILE_CHECKSUMS.json").read_text(encoding="utf-8"))
    expected = report["files"]
    destination = destination.resolve()
    # Preflight all output paths, so a repeat cannot overwrite an earlier extraction.
    for name in expected:
        relative = PurePosixPath(name)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or PureWindowsPath(name).drive or ":" in name):
            raise ValueError("Unsafe archive path: " + name)
        output = destination.joinpath(*relative.parts)
        if not output.resolve().is_relative_to(destination):
            raise ValueError("Output escapes destination: " + name)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output already exists: " + str(output))
    destination.mkdir(parents=True, exist_ok=True)
    extracted = set()
    with VolumeReader([parts / name for name in names]) as volumes:
        with gzip.GzipFile(fileobj=volumes, mode="rb") as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as archive:
                for member in archive:
                    if member.isdir():
                        continue
                    name = member.name[2:] if member.name.startswith("./") else member.name
                    if not member.isfile() or name not in expected or name in extracted:
                        raise ValueError("Unexpected archive member: " + member.name)
                    info = expected[name]
                    if member.size != info["size_bytes"]:
                        raise ValueError("Member size mismatch: " + name)
                    output = destination.joinpath(*PurePosixPath(name).parts)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    stream = archive.extractfile(member)
                    with output.open("xb") as target:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(block)
                            target.write(block)
                    if digest.hexdigest() != info["sha256"]:
                        raise ValueError("Extracted file SHA-256 mismatch: " + name)
                    extracted.add(name)
                    if len(extracted) % 40 == 0:
                        print("Extracted and verified %d files" % len(extracted), flush=True)
            # Consume tar padding to verify the final gzip CRC/trailer too.
            for _ in iter(lambda: compressed.read(1024 * 1024), b""):
                pass
    if extracted != set(expected):
        raise ValueError("Archive is missing expected files")
    print("Extracted and verified %d files into %s" % (len(extracted), destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", required=True, type=Path,
                        help="Directory containing all volumes and checksum assets")
    parser.add_argument("--destination", type=Path,
                        default=Path(__file__).resolve().parents[1] / "datasets" / "paper_graphs")
    args = parser.parse_args()
    extract(args.parts, args.destination)


if __name__ == "__main__":
    main()
