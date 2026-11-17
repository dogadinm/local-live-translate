"""Download official English-Russian Marian weights and convert locally for an experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

URL = "https://object.pouta.csc.fi/OPUS-MT-models/en-ru/opus-2020-02-11.zip"


def prepare(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "opus-2020-02-11.zip"
    if not archive.exists():
        partial = directory / "download.partial"
        with urllib.request.urlopen(URL, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(archive)
    print("Downloaded archive", archive.stat().st_size, "bytes", flush=True)
    source = directory / "source"
    source.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            target = (source / entry.filename).resolve()
            if not target.is_relative_to(source.resolve()):
                raise ValueError("Unsafe archive member")
        zipped.extractall(source)
    print("Archive files:", [str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()], flush=True)
    models = list(source.rglob("*.npz"))
    vocabs = list(source.rglob("*.vocab.yml"))
    if len(models) != 1 or len(vocabs) != 1:
        raise ValueError("Expected one model and one shared vocabulary; inspect source directory")
    from ctranslate2.converters import MarianConverter
    output = directory / "ct2"
    MarianConverter(str(models[0]), [str(vocabs[0])]).convert(str(output), quantization="float32")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (directory / "provenance.json").write_text(json.dumps({"url": URL, "archive_sha256": digest,
        "conversion": "CTranslate2 MarianConverter float32"}, indent=2), encoding="utf-8")
    print("Converted to", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    prepare(parser.parse_args().directory)
