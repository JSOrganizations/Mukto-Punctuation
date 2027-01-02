---
license: apache-2.0
language:
- bn
tags:
- punctuation
- bengali
- onnx
---

# Mukto Punctuation BN

Mukto Punctuation BN is the Bengali (BN) model of Mukto Punctuation. It adds Bengali punctuation — danda (।), comma (,), question mark (?) and exclamation mark (!) — to unpunctuated Bengali text, especially speech-recognition output where the words arrive but the punctuation does not.

The model only fixes punctuation; it never changes the words. It is precision-first: leaving a mark out is preferred over placing a wrong one.

## Example

Input:

```text
হায় হায় এটা কী হয়ে গেল ভাই দশ মিনিট লাগবে মিটিংটা কি শুরু হয়েছে
```

Output:

```text
হায় হায়, এটা কী হয়ে গেল! ভাই দশ মিনিট লাগবে। মিটিংটা কি শুরু হয়েছে?
```

## Model details

- **Name:** Mukto Punctuation BN
- **Version:** v7d (`model_version` 8 inside the file)
- **Current file:** `v7d/punct_bn_v7d.mktpm`
- **Size:** 4,992,409 bytes (~4.99 MB)
- **SHA-256:** `416bf9e2197986aaea035b81c69589a4266de67dc846a209ad736b43339296b5`
- **Format:** `.mktpm` (Mukto Punctuation Model) — a single self-contained file holding the vocabulary, int8 weights, and settings together. The full format specification is in `MKTPM_FORMAT.md`, so any app can read the file and run inference itself.
- **ONNX version:** The same model is also provided as `v7d/punct_bn_v7d.onnx` (4,100,115 bytes, SHA-256 `ac35feb7fd1fbc3cc6e57f4f87900c2dacc7cd0488c32cef6da4e7b1df1946bd`) with `v7d/vocab_7d.json` for the word-to-id mapping. Inputs are `word_ids` [batch, seq] and `pause_features` [batch, seq, 4] (for a pause of p seconds: `[ln(1+p*10)/3, p<0.12, 0.12<=p<0.45, p>=0.45]`; use p=0 when unknown). The output is `logits` [batch, seq, 5] with label order `O , । ? !`. The conservative bias is already baked in, so a plain argmax is all you need.
- **Release fingerprint:** `cd9ef7bf16e71a1f197d77dee46600d6aba6db0e3af915e111f14aff9c0c745b`
- **Architecture:** Token-classification BiLSTM (vocabulary 40,000 words, hidden 384) with a built-in exclamation adapter. It decides which mark, if any, follows each word.
- **Offline:** Runs fully on-device; no internet needed. If word-pause timing is available it uses it; otherwise it decides from the text alone.

## Versions

| Version | Size | Vocab | Marks | Punctuation | Best for |
|---|---|---|---|---|---|
| v5 | 1.96 MB | 20,002 | 3 | , । ? | Lightest |
| v7a | 4.92 MB | 40,000 | 3 | , । ? | Kept for comparison |
| v7b | 4.92 MB | 40,000 | 3 | , । ? | Kept for comparison |
| v7c | 4.92 MB | 40,000 | 3 | , । ? | Previous stable |
| **v7d ⭐** | **4.99 MB** | **40,000** | **4** | **, । ? !** | **Best overall — recommended** |

## Other files in this repository

- `v7c/` — punct_bn_v7c.mktpm, punct_bn_v7c.onnx, vocab_7c.json — the previous release, kept for comparison and for apps still using `models.json`. v7d adds exclamation mark prediction while keeping the previous punctuation behaviour.
- `v7b/` — punct_bn_v7b.mktpm, punct_bn_v7b.onnx, vocab_7b.json — an earlier v7 build, kept for comparison.
- `v7a/` — punct_bn_v7a.mktpm, punct_bn_v7a.onnx, vocab_7a.json — an earlier alternate v7 build, kept for comparison.
- `v5/` — punct_bn.mktpm, punct_bn.onnx, vocab.json — the earlier v5 model (1,959,956 bytes, vocabulary 20,002, hidden 128), kept as a lighter fallback.

## Limitations

- Bengali only. Versions for other languages may come later as separate files.
- In long continuous text without pause information, some commas or dandas may be missed.
- It does not fix spelling or word errors — that is the ASR's job.

## License

Apache License 2.0 — full text in `LICENSE`, attribution note in `NOTICE`. Use, modification, and commercial use are allowed; attribution must be kept.

## Data credits

The model was trained on:

- Mozilla Common Voice (Bengali) — CC0
- AI4Bharat Sangraha (Bengali) — CC BY 4.0

Mukto Punctuation BN is made by JS Organization.

---

## বাংলায়

Mukto Punctuation BN চিহ্নহীন বাংলা লেখায় দাঁড়ি (।), কমা (,), প্রশ্নবোধক (?) আর বিস্ময় চিহ্ন (!) বসায় — বিশেষ করে ভয়েস টাইপিংয়ের আউটপুটের জন্য। বর্তমান সংস্করণ v7d, আকার ~4.99 MB, মডেলটি পুরোপুরি অফলাইনে ডিভাইসেই চলে, আর Apache 2.0 লাইসেন্সে প্রকাশিত। JS Organization-এর তৈরি।
