"""Cache short Chinese plot introductions without changing training metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time


DATA = Path(__file__).resolve().parents[1] / 'artifacts/kion_all_films'
OUTPUT = DATA / 'synopses_zh.json'
MODEL_NAME = 'Sams200/opus-mt-en-zh@b86e9540537d109f999f23f0f6de71b99bd9ad0a'


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sentences(text):
    text = re.sub(r'\s+', ' ', text).strip()
    protected = re.sub(r'\b(?:Mr|Mrs|Ms|Dr|Prof|St)\.', lambda m: m[0][:-1] + '\ue000', text)
    return [s.replace('\ue000', '.') for s in re.split(r'(?<=[.!?])\s+(?=[A-Z"“])', protected)]


def introduction(text):
    """Keep complete opening sentences, rather than cutting in the middle."""
    parts = sentences(text)
    result = parts[0]
    if len(result) < 180 and len(parts) > 1 and len(result) + len(parts[1]) < 450:
        result += ' ' + parts[1]
    return result


def save(items):
    for item in items.values():
        text = item['text'].strip().replace(',', '，').replace(';', '；')
        text = re.sub(r'\s*([，；。！？])\s*', r'\1', text)
        if text.endswith('.'):
            text = text[:-1] + '。'
        elif text and text[-1] not in '。！？!?…」”':
            text += '。'
        item['text'] = text
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps({
        'source': 'KION English plot introductions; existing Chinese and editorial summaries take priority',
        'translator': MODEL_NAME,
        'items': items,
    }, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((DATA / 'movies_with_posters.json').read_text())
    editorial_path = DATA / 'synopsis_editorial_zh.json'
    editorial = json.loads(editorial_path.read_text()) if editorial_path.exists() else {}
    previous = json.loads(OUTPUT.read_text())['items'] if OUTPUT.exists() else {}
    items, pending = {}, {}
    for row in rows:
        key, original = str(row['item_id']), row['synopsis_kion_en']
        digest = fingerprint(original)
        text = row.get('synopsis_zh') or editorial.get(key)
        if text:
            items[key] = {'text': text, 'source_sha256': digest, 'method': 'editorial'}
        elif previous.get(key, {}).get('source_sha256') == digest and previous[key].get('sentencewise'):
            items[key] = previous[key]
        else:
            excerpt = introduction(original)
            pending.setdefault(excerpt, []).append((key, digest))
    save(items)
    if pending:
        import ctranslate2
        import sentencepiece as spm

        source = spm.SentencePieceProcessor(model_file=str(args.model / 'source.spm'))
        target = spm.SentencePieceProcessor(model_file=str(args.model / 'target.spm'))
        translator = ctranslate2.Translator(str(args.model), device='cpu', compute_type='int8', intra_threads=6)
        texts = list(pending)
        started = time.monotonic()
        print(f'{len(items)} cached; {len(texts)} unique introductions to translate.', flush=True)
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            parts = [sentences(text) for text in batch]
            # This model can omit later sentences when a paragraph is supplied as one input.
            tokens = [['>>cmn_Hans<<', *source.encode(text, out_type=str), '</s>'] for group in parts for text in group]
            results = translator.translate_batch(tokens, beam_size=2, max_decoding_length=192)
            cursor = 0
            for original, group in zip(batch, parts):
                pieces = [target.decode(result.hypotheses[0]).strip()
                          for result in results[cursor:cursor + len(group)]]
                translated = ''.join(piece if not piece or piece[-1] in '。！？.!?…」”' else piece + '。'
                                     for piece in pieces)
                cursor += len(group)
                translated = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', translated)
                if not re.search(r'[\u4e00-\u9fff]', translated):
                    save(items)
                    raise ValueError(f'No Chinese translation for item {pending[original][0][0]}')
                for key, digest in pending[original]:
                    items[key] = {'text': translated, 'source_sha256': digest,
                                  'source_excerpt': original, 'method': 'machine_translation', 'sentencewise': True}
            if start % 320 == 0 or start + 32 >= len(texts):
                save(items)
                print(f'{len(items)}/{len(rows)} Chinese introductions; {time.monotonic() - started:.0f}s', flush=True)
    assert len(items) == len(rows)
    save(items)
    print(f'Complete: {len(items)} Chinese introductions cached in {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
