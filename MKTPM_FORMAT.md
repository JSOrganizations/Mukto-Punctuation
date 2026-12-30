# .mktpm Format Specification (Mukto Punctuation BN, format v1)

`punct_bn.mktpm` is a single self-contained file for the Bangla punctuation model (vocab + int8 weights + settings).
Any app can read the file following this specification and run inference itself; PyTorch is not required.

## Model architecture (values in the current BN file)

- Token-classification BiLSTM: one label per word — which punctuation mark goes **after** the word
- Label order: `0=O` (nothing), `1=,` (comma), `2=।` (dari), `3=?`, `4=!`
- vocab 20,002 (`0=<PAD>`, `1=<UNK>`), embedding 64, LSTM hidden 128 (both directions), input 80 = 64 + 16
- Pause feature: the pause **after** the word (in seconds) → 4 features → Linear(4→16) + ReLU, concatenated with the embedding
- Finally Linear(256→5) logits; argmax after adding the conservative logit bias:
  `O 0.0, comma -1.5, dari -1.0, question -1.5, exclamation -4.0` (read the values from inside the file; they may change between versions) (exclamation is effectively off — not placing a mark is better than placing a wrong one)
- No dropout at inference (identity)

## Binary layout

All numbers are **little-endian**. The order is exactly as below:

| Field | Type | Description |
|---|---|---|
| magic | 5 byte ASCII | `MKTPM` |
| format_version | u8 | `1` |
| flags | u8 | bit0 = pause feature present (`1`) |
| reserved | u8 | `0` |
| vocab_size | u32 | 20002 |
| emb_dim | u32 | 64 |
| hidden | u32 | 128 |
| n_labels | u32 | 5 |
| pause_in | u32 | 4 |
| pause_hidden | u32 | 16 |
| input_dim | u32 | 80 (= emb_dim + pause_hidden) |
| tensor_count | u32 | 13 |
| model_version | u32 | 5 in the current file (increases with model updates; format_version is separate) |
| logit_bias | 5×f32 | in label order, values above |
| pause_thresholds | 2×f32 | `0.12, 0.45` seconds |
| labels | per label: u8 byte-length + UTF-8 | `O , । ? !` |
| vocab_count | u32 | = vocab_size |
| vocab | per word: u16 byte-length + UTF-8 | in index order; 0=`<PAD>`, 1=`<UNK>` |
| tensors | tensor_count records (below) | in a fixed order |
| crc32 | u32 | CRC32 of all preceding bytes (IEEE, Kotlin `java.util.zip.CRC32`) |

### Tensor record

| Field | Type | Description |
|---|---|---|
| name_len | u8 | |
| name | ASCII | name from the list below |
| dtype | u8 | `1`=int8, `2`=float32 |
| ndim | u8 | 1 or 2 |
| dims | ndim×u32 | row-major shape |
| scale | f32 | dequantization multiplier for int8; `1.0` for float32 |
| byte_len | u32 | number of data bytes |
| data | byte_len bytes | row-major; int8 signed byte, float32 LE |

Dequantize: `value = int8_value × scale` (per-tensor symmetric, no zero-point).
The small bias tensors (`pause_mlp.0.bias`, `fc.bias`) are float32; everything else is int8.

### Tensor list (order and shapes, current BN file)

```
emb.weight                    [20002, 64]   int8
pause_mlp.0.weight            [16, 4]       int8
pause_mlp.0.bias              [16]          float32
lstm.weight_ih_l0             [512, 80]     int8
lstm.weight_hh_l0             [512, 128]    int8
lstm.bias_ih_l0               [512]         int8
lstm.bias_hh_l0               [512]         int8
lstm.weight_ih_l0_reverse     [512, 80]     int8
lstm.weight_hh_l0_reverse     [512, 128]    int8
lstm.bias_ih_l0_reverse       [512]         int8
lstm.bias_hh_l0_reverse       [512]         int8
fc.weight                     [5, 256]      int8
fc.bias                       [5]           float32
```

## Inference (exactly this computation)

1. **Tokenize**: split the ASR text on whitespace. For each word, strip existing trailing punctuation
   (`।,?!.` etc.) and surrounding quotes/brackets to make the lookup word
   (STRIP set: `।,?!.:;ঃ"'‘’“”()[]-–—`).
   Keep the original word for rendering; the model only decides punctuation, it does not change words.
   If the word is not in the vocab, use index `1` (`<UNK>`).
2. **Pause feature** (pause after the word, `p` seconds; use `p=0` if unknown):
   ```
   [ ln(1 + p*10) / 3,  p < 0.12 ? 1 : 0,  0.12 <= p < 0.45 ? 1 : 0,  p >= 0.45 ? 1 : 0 ]
   ```
   The last word's pause is usually large (end of sentence) or 0 — the model was trained for both (pause dropout).
3. **Input**: `x_t = concat(emb[word], relu(pause_mlp_weight · pause_feat + pause_mlp_bias))` (80 dimensions)
4. **BiLSTM** (PyTorch gate order **i, f, g, o**; separate weights per direction, run the reverse direction in reverse order and realign):
   ```
   gates = W_ih·x_t + b_ih + W_hh·h + b_hh        (512)
   i = sigmoid(gates[0:128]);  f = sigmoid(gates[128:256])
   g = tanh(gates[256:384]);   o = sigmoid(gates[384:512])
   c = f*c + i*g;              h = o*tanh(c)        (h=c=0 initially)
   ```
5. **Logits**: `fc_weight · concat(h_fwd, h_rev) + fc_bias + logit_bias` → argmax
   (smaller index wins ties). If the label is `O`, add nothing; otherwise place the mark after the original word.
6. Join the words with spaces.

Implementing this computation correctly yields the labels given by the weights and biases inside the file.

## Caveats

- The pause distribution in training was synthetic; validation with real ASR pauses (word timestamps/VAD) is still pending.
  If no pause is available, the model still works with `p=0` (fallback), but commas will be weaker.
- After downloading, verify the SHA-256 given in the README, and also check the CRC32 inside the file.
- When the model is updated, `model_version` will increase and a new file will arrive in the same format.
- Data credits: Mozilla Common Voice Bangla (CC0) + AI4Bharat Sangraha (CC BY 4.0).
