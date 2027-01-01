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

Mukto Punctuation BN is the Bengali (BN) model of Mukto Punctuation. It adds Bengali punctuation — danda (।), comma (,), and question mark (?) — to unpunctuated Bengali text, especially speech-recognition output where the words arrive but the punctuation does not.

The model only fixes punctuation; it never changes the words. It is precision-first: leaving a mark out is preferred over placing a wrong one. Exclamation marks (!) are effectively not placed.

## Example

Input:

```text
ভাই আমি এখন রাস্তায় আছি জ্যামে আটকা পড়েছি দশ মিনিট লাগবে পৌঁছাতে তুমি একটু অপেক্ষা করো আর ফাইলটা মেইলে পাঠিয়ে দাও আমি বাসায় গিয়ে চেক করব
```

Output:

```text
ভাই, আমি এখন রাস্তায় আছি জ্যামে আটকা পড়েছি। দশ মিনিট লাগবে পৌঁছাতে। তুমি একটু অপেক্ষা করো আর ফাইলটা মেইলে পাঠিয়ে দাও। আমি বাসায় গিয়ে চেক করব।
```

## Model details

- **Name:** Mukto Punctuation BN
- **Version:** 7 (`model_version` inside the file)
- **Current file:** `v7c/punct_bn_v7c.mktpm` — this is the version `models.json` points to
- **Size:** 4,920,171 bytes (~4.69 MB)
- **SHA-256:** `e5df7d29f2eb66eeb7d3649bd8afbb31e0861209e46b1d299d9e9592e2615abe`
- **Format:** `.mktpm` (Mukto Punctuation Model) — a single self-contained file holding the vocabulary, int8 weights, and settings together. The full format specification is in `MKTPM_FORMAT.md`, so any app can read the file and run inference itself.
- **ONNX version:** The same model is also provided as `v7c/punct_bn_v7c.onnx` (15,984,734 bytes) with `v7c/vocab_7c.json`. Inputs are `word_ids` [batch, seq] and `pause_features` [batch, seq, 4] (for a pause of p seconds: `[ln(1+p*10)/3, p<0.12, 0.12<=p<0.45, p>=0.45]`; use p=0 when unknown). The output is `logits` [batch, seq, 5] with label order `O , । ? !`. The conservative bias is already baked in, so a plain argmax is all you need.
- **Architecture:** Token-classification BiLSTM (vocabulary 40,000 words, hidden 384), about 4.9M parameters. It decides which mark, if any, follows each word.
- **Offline:** Runs fully on-device; no internet needed. If word-pause timing is available it uses it; otherwise it decides from the text alone.

## Other files in this repository

- `v7b/` — punct_bn_v7b.mktpm, punct_bn_v7b.onnx, vocab_7b.json — the previous v7 build, kept for comparison. v7c improves question detection and conversational Bangla with fewer false punctuation marks.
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

Mukto Punctuation BN চিহ্নহীন বাংলা লেখায় দাঁড়ি (।), কমা (,) আর প্রশ্নবোধক (?) বসায় — বিশেষ করে ভয়েস টাইপিংয়ের আউটপুটের জন্য। বর্তমান সংস্করণ v7, আকার ~4.69 MB, মডেলটি পুরোপুরি অফলাইনে ডিভাইসেই চলে, আর Apache 2.0 লাইসেন্সে প্রকাশিত। JS Organization-এর তৈরি।
