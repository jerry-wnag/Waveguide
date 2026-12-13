"""Check the six WG-HD archives in memory, optionally restore into a new folder."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def safe(root, name):
    target = (root / name).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f"Invalid archive path {name!r}")
    return target


def check(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for verified files and ZIPs")
    args = parser.parse_args()
    out = args.output.resolve() if args.output else None
    manifest = json.loads((EVIDENCE / "manifest.json").read_text(encoding="utf-8"))
    members = {}
    for line in (ROOT / "MEMBERS.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in members:
            raise ValueError(f"Duplicate checksum entry {name}")
        members[name] = digest
    if out:
        out.mkdir(parents=True, exist_ok=False)
        (out / "archives").mkdir()
    count = copies = 0
    for name, item in manifest.items():
        data = b"".join(safe(EVIDENCE, p).read_bytes() for p in item["parts"])
        if len(data) != item["size"]:
            raise ValueError(f"Wrong size for {name}")
        check(data, item["sha256"], name)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                path = entry.filename
                visible = safe(ROOT, path)
                content = archive.read(entry)
                check(content, members.pop(path), path)
                count += 1
                if visible.is_file():
                    check(visible.read_bytes(), hashlib.sha256(content).hexdigest(), path)
                    copies += 1
                if out:
                    dest = safe(out, path)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as f:
                        f.write(content)
        if out:
            with safe(out / "archives", name).open("xb") as f:
                f.write(data)
        print("OK", name, item["sha256"])
    if members:
        raise ValueError(f"Missing files: {list(members)[:5]}")
    print(f"Verified {len(manifest)} ZIPs, {count} files, {copies} browsable copies")


if __name__ == "__main__":
    main()
