# Mukto Punctuation BN

Mukto Punctuation BN is the Bengali (BN) model of Mukto Punctuation. It adds Bengali punctuation — danda (।), comma (,), and question mark (?) — to unpunctuated Bengali text, especially speech-recognition output where the words arrive but the punctuation does not.

The model only fixes punctuation; it never changes the words. It is precision-first: leaving a mark out is preferred over placing a wrong one. Exclamation marks (!) are effectively not placed.

## Example

Input:

```text
আসসালামু আলাইকুম সবাই কেমন আছেন আশা করি ভালো আছেন আজ আমি আপনাদের সাথে একটা গুরুত্বপূর্ণ বিষয় নিয়ে কথা বলতে চাই
```

Output:

```text
আসসালামু আলাইকুম সবাই কেমন আছেন? আশা করি ভালো আছেন। আজ আমি আপনাদের সাথে একটা গুরুত্বপূর্ণ বিষয় নিয়ে কথা বলতে চাই।
```

## Model details

- **Name:** Mukto Punctuation BN
- **Version:** 5 (`model_version` inside the file)
- **File:** `punct_bn.mktpm`
- **Size:** 1,959,956 bytes (~1.87 MB)
- **SHA-256:** `2f15e512834c1c7de713f81188ad5e62f5cff786cb0138a1701717d65e04d41c`
- **Format:** `.mktpm` (Mukto Punctuation Model) — a single self-contained file holding the vocabulary, int8 weights, and settings together. The full format specification is in `MKTPM_FORMAT.md`, so any app can read the file and run inference itself.
- **ONNX version:** The same model is also provided as `punct_bn.onnx` (5,988,954 bytes, ~5.71 MB) with `vocab.json`. Inputs are `word_ids` [batch, seq] and `pause_features` [batch, seq, 4] (for a pause of p seconds: `[ln(1+p*10)/3, p<0.12, 0.12<=p<0.45, p>=0.45]`; use p=0 when unknown). The output is `logits` [batch, seq, 5] with label order `O , । ? !`. The conservative bias is already baked in, so a plain argmax is all you need.
- **Architecture:** Token-classification BiLSTM, about 1.50M parameters. It decides which mark, if any, follows each word.
- **Offline:** Runs fully on-device; no internet needed. If word-pause timing is available it uses it; otherwise it decides from the text alone.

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

Mukto Punctuation BN চিহ্নহীন বাংলা লেখায় দাঁড়ি (।), কমা (,) আর প্রশ্নবোধক (?) বসায় — বিশেষ করে ভয়েস টাইপিংয়ের আউটপুটের জন্য। মডেলটি পুরোপুরি অফলাইনে ডিভাইসেই চলে, আকার মাত্র ~1.87 MB, আর Apache 2.0 লাইসেন্সে প্রকাশিত। JS Organization-এর তৈরি।
