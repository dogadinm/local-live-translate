"""Offline OPUS-MT en->ru experiment on saved final transcripts; no live app changes."""
import argparse
import html
import json
from pathlib import Path
import time
import unicodedata

from translation_text import translation_units


def normalize(text):
    # Whitespace/control cleanup and common Unicode punctuation before SentencePiece.
    text = text.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "..."}))
    return ' '.join(''.join(c for c in text if not unicodedata.category(c).startswith('C') or c.isspace()).split())


def read_finals(run):
    summary = json.loads((Path(run) / "summary.json").read_text(encoding="utf-8"))
    if summary['outcome'] != 'completed' or summary['counts'].get('settings_changes', 0):
        raise ValueError('Requires a completed run without language changes')
    rows = [json.loads(line) for line in (Path(run) / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    finals = [row for row in rows if row['event'] == 'display' and row['meta']['is_final']]
    if not finals or any((r['source_language'], r['target_language']) != ('en', 'ru') for r in finals):
        raise ValueError('This experiment requires English-to-Russian final subtitles')
    return summary, finals


class OpusExperiment:
    def __init__(self, directory):
        import ctranslate2
        import sentencepiece as spm
        from device import best_device
        directory = Path(directory)
        device, _ = best_device()
        self.model = ctranslate2.Translator(str(directory / 'ct2'), device=device, compute_type='float32', inter_threads=1)
        self.source = spm.SentencePieceProcessor(model_file=str(directory / 'source/source.spm'))
        self.target = spm.SentencePieceProcessor(model_file=str(directory / 'source/target.spm'))

    def translate(self, text, grouped):
        units = translation_units(text, 'en') if grouped else [text]
        tokens = [self.source.encode(normalize(unit), out_type=str) for unit in units]
        results = self.model.translate_batch(tokens, beam_size=6, length_penalty=1, max_decoding_length=256)
        if len(results) != len(units):
            raise RuntimeError('Missing translation results')
        return ' '.join(self.target.decode(r.hypotheses[0]).strip() for r in results)


def compare(run, model, output):
    summary, finals = read_finals(run)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    engine = OpusExperiment(model)
    engine.translate('Hello, this is a short test.', False)
    rows = []
    for event in finals:
        start = time.perf_counter()
        whole = engine.translate(event['source_text'], False)
        grouped = engine.translate(event['source_text'], True)
        rows.append({'meta': event['meta'], 'source': event['source_text'], 'nllb': event['text'],
                     'opus_whole': whole, 'opus_grouped': grouped, 'experiment_seconds': time.perf_counter() - start})
        print('Compared phrase', event['meta']['phrase_id'], flush=True)
    result = {'run': str(run), 'baseline_metadata': summary['metadata'], 'candidate': 'OPUS-MT en-ru 2020-02-11',
              'candidate_provenance': json.loads((Path(model) / 'provenance.json').read_text()),
              'candidate_compute_type': str(engine.model.compute_type), 'candidate_beam_size': 6,
              'notes': ['Saved ASR inputs; no reference translations. This is qualitative review, not an accuracy score.',
                        'NLLB baseline uses its recorded settings; OPUS uses beam6, float32 and basic punctuation normalization.',
                        'Offline timings include both candidate variants; they are not live subtitle latency.'], 'rows': rows}
    (output / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    esc = html.escape
    body = ''.join('<tr>' + ''.join(f'<td>{esc(str(value))}</td>' for value in (
        row['meta']['phrase_id'], row['source'], row['nllb'], row['opus_whole'], row['opus_grouped'])) + '</tr>' for row in rows)
    doc = '<!doctype html><meta charset="utf-8"><title>Translation comparison</title><style>body{font:16px system-ui;margin:24px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #bbb;padding:12px;vertical-align:top}th{position:sticky;top:0;background:#eee}</style>'
    doc += '<h1>NLLB / OPUS-MT: English → Russian</h1><p>Same saved ASR inputs. No human reference; differences are not automatically improvements.</p><table><tr><th>Phrase</th><th>English</th><th>NLLB</th><th>OPUS whole phrase</th><th>OPUS sentence groups</th></tr>' + body + '</table>'
    (output / 'comparison.html').write_text(doc, encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('model')
    parser.add_argument('output')
    args = parser.parse_args()
    compare(args.run, args.model, args.output)
