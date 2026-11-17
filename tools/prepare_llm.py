"""Download a pinned llama.cpp build and/or GGUF models for the LLM translator.

    python -m tools.prepare_llm --list
    python -m tools.prepare_llm translategemma-4b              # model + default CUDA build
    python -m tools.prepare_llm --build b12477-win-vulkan       # just a build

Every file is checked against its pinned SHA-256 before it is used. Archives
are extracted into their own new directory; nothing is executed here.
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from live_translate.mt.llm_catalog import BUILDS, DEFAULT_BUILD, GGUF_DIR, LLAMA_DIR, MODELS, Download


def fetch(download: Download, target: Path) -> Path:
    """Download to `target` unless it already exists with the right hash."""
    if target.exists() and sha256(target) == download.sha256:
        print(f"ok (cached) {target.name}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    print(f"downloading {download.url}")
    digest = hashlib.sha256()
    done = 0
    with urllib.request.urlopen(download.url, timeout=60) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or download.size or 0)
        while block := response.read(1 << 20):
            out.write(block)
            digest.update(block)
            done += len(block)
            if total and done % (256 << 20) < (1 << 20):
                print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
    if digest.hexdigest() != download.sha256:
        partial.unlink()
        raise SystemExit(f"SHA-256 mismatch for {download.url}; file removed")
    partial.replace(target)
    print(f"ok {target.name} ({done / 1e6:.0f} MB, sha256 verified)")
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_build(key: str) -> Path:
    build = BUILDS[key]
    directory = LLAMA_DIR / key
    if (directory / build.server).exists():
        print(f"ok (cached) llama.cpp {key}")
        return directory
    staging = LLAMA_DIR / f"{key}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for download in build.archives:
        archive = fetch(download, LLAMA_DIR / "archives" / download.url.rsplit("/", 1)[1])
        with zipfile.ZipFile(archive) as zipped:
            for entry in zipped.infolist():
                if not (staging / entry.filename).resolve().is_relative_to(staging.resolve()):
                    raise SystemExit(f"Unsafe path in {archive.name}: {entry.filename}")
            zipped.extractall(staging)
    servers = list(staging.rglob(build.server))
    if len(servers) != 1:
        raise SystemExit(f"Expected one {build.server} in the archives, found {len(servers)}")
    # Flatten if the archive had a top-level folder; DLLs must sit next to the server.
    root = servers[0].parent
    if root != staging:
        for item in staging.iterdir():
            if item != root and item.is_file():
                shutil.move(str(item), root / item.name)
    root.replace(directory) if root != staging else staging.replace(directory)
    if staging.exists():
        shutil.rmtree(staging)
    print(f"ok llama.cpp {key} -> {directory}")
    return directory


def prepare_model(key: str) -> Path:
    model = MODELS[key]
    return fetch(model.file, GGUF_DIR / model.filename)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="Model keys (see --list)")
    parser.add_argument("--build", help=f"llama.cpp build (default for CUDA: {DEFAULT_BUILD['cuda']})")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.list or (not args.models and not args.build):
        print("Models:")
        for m in MODELS.values():
            print(f"  {m.key:<20} {m.file.size / 1e9 if m.file.size else 0:4.1f} GB  {m.licence:<32} {m.note}")
        print("Builds:", ", ".join(BUILDS))
        return 0
    unknown = [k for k in args.models if k not in MODELS] + ([args.build] if args.build and args.build not in BUILDS else [])
    if unknown:
        print(f"Unknown: {', '.join(unknown)}", file=sys.stderr)
        return 2
    prepare_build(args.build or DEFAULT_BUILD["cuda"])
    for key in args.models:
        prepare_model(key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
