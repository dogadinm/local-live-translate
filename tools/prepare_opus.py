"""Download an official OPUS-MT (Marian) model and convert it for CTranslate2.

    python -m tools.prepare_opus en-ru
    python -m tools.prepare_opus en-ru --archive runs/models/opus-en-ru/opus-2020-02-11.zip

Result: ~/.cache/live_translate/opus-<pair>/{ct2/, source.spm, target.spm}.
Weights are kept float32; the loader picks int8/float16 for the device.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from live_translate.mt.base import MODELS_DIR

URLS = {"en-ru": "https://object.pouta.csc.fi/OPUS-MT-models/en-ru/opus-2020-02-11.zip"}


def prepare(pair: str, archive: Path | None = None, url: str | None = None) -> Path:
    target = MODELS_DIR / f"opus-{pair}"
    if (target / "ct2" / "model.bin").exists():
        print(f"Already prepared: {target}")
        return target
    url = url or URLS.get(pair)
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        if archive is None:
            if url is None:
                raise SystemExit(f"No known URL for {pair}; pass --url or --archive")
            archive = temporary / "model.zip"
            print(f"Downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
        source = temporary / "source"
        with zipfile.ZipFile(archive) as zipped:
            for entry in zipped.infolist():
                if not (source / entry.filename).resolve().is_relative_to(source.resolve()):
                    raise ValueError("Unsafe archive member")
            zipped.extractall(source)
        models = list(source.rglob("*.npz"))
        vocabs = list(source.rglob("*.vocab.yml"))
        spms = {p.name: p for p in source.rglob("*.spm")}
        if len(models) != 1 or len(vocabs) != 1 or not {"source.spm", "target.spm"} <= spms.keys():
            raise ValueError("Expected one model, one shared vocabulary and source/target.spm")
        from ctranslate2.converters import MarianConverter
        target.mkdir(parents=True, exist_ok=True)
        MarianConverter(str(models[0]), [str(vocabs[0])]).convert(str(target / "ct2"), quantization="float32")
        for name in ("source.spm", "target.spm"):
            shutil.copy2(spms[name], target / name)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (target / "provenance.json").write_text(json.dumps(
        {"pair": pair, "url": url, "archive_sha256": digest, "licence": "CC-BY 4.0",
         "conversion": "CTranslate2 MarianConverter float32"}, indent=2), encoding="utf-8")
    print(f"Prepared {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pair", help="Language pair, e.g. en-ru")
    parser.add_argument("--archive", type=Path, help="Use an already downloaded OPUS-MT zip")
    parser.add_argument("--url", help="Download URL for pairs not built in")
    args = parser.parse_args()
    prepare(args.pair, args.archive, args.url)
