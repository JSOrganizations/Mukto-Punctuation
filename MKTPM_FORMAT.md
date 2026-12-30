# .mktpm ফরম্যাট স্পেসিফিকেশন (Mukto Punctuation BN, format v1)

`punct_bn.mktpm` — বাংলা পাংচুয়েশন মডেলের একটাই স্বয়ংসম্পূর্ণ ফাইল (vocab + int8 ওজন + সেটিংস)।
যেকোনো অ্যাপ এই স্পেসিফিকেশন ধরে ফাইলটি পড়ে নিজে inference চালাতে পারবে; PyTorch লাগবে না।

## মডেলের গঠন (বর্তমান BN ফাইলের মান)

- Token-classification BiLSTM: প্রতি শব্দে একটি লেবেল — কোন চিহ্ন বসবে শব্দটার **পরে**
- লেবেল ক্রম: `0=O` (কিছু না), `1=,` (কমা), `2=।` (দাঁড়ি), `3=?`, `4=!`
- vocab 20,002 (`0=<PAD>`, `1=<UNK>`), embedding 64, LSTM hidden 128 (দুই দিক), input 80 = 64 + 16
- Pause ফিচার: শব্দের **পরের** বিরতি (সেকেন্ড) → 4 ফিচার → Linear(4→16) + ReLU, embedding-এর সাথে concat
- শেষে Linear(256→5) logits; রক্ষণশীল logit bias যোগ করে argmax:
  `O 0.0, কমা -1.5, দাঁড়ি -1.0, প্রশ্ন -1.5, বিস্ময় -4.0` (মান ফাইলের ভেতর থেকেই পড়তে হবে; সংস্করণভেদে বদলাতে পারে) (বিস্ময় কার্যত বন্ধ — ভুল বসানোর চেয়ে না বসানো)
- Dropout inference-এ নেই (identity)

## বাইনারি লেআউট

সব সংখ্যা **little-endian**। ক্রম হুবহু নিচের মতো:

| অংশ | টাইপ | বিবরণ |
|---|---|---|
| magic | 5 byte ASCII | `MKTPM` |
| format_version | u8 | `1` |
| flags | u8 | bit0 = pause ফিচার আছে (`1`) |
| reserved | u8 | `0` |
| vocab_size | u32 | 20002 |
| emb_dim | u32 | 64 |
| hidden | u32 | 128 |
| n_labels | u32 | 5 |
| pause_in | u32 | 4 |
| pause_hidden | u32 | 16 |
| input_dim | u32 | 80 (= emb_dim + pause_hidden) |
| tensor_count | u32 | 13 |
| model_version | u32 | বর্তমান ফাইলে 5 (মডেল আপডেটে বাড়বে; format_version আলাদা) |
| logit_bias | 5×f32 | লেবেল ক্রমে, উপরের মান |
| pause_thresholds | 2×f32 | `0.12, 0.45` সেকেন্ড |
| labels | প্রতি লেবেল: u8 byte-length + UTF-8 | `O , । ? !` |
| vocab_count | u32 | = vocab_size |
| vocab | প্রতি শব্দ: u16 byte-length + UTF-8 | index ক্রমে; 0=`<PAD>`, 1=`<UNK>` |
| tensors | tensor_count-টা রেকর্ড (নিচে) | নির্দিষ্ট ক্রমে |
| crc32 | u32 | আগের সব byte-এর CRC32 (IEEE, Kotlin `java.util.zip.CRC32`) |

### Tensor রেকর্ড

| ক্ষেত্র | টাইপ | বিবরণ |
|---|---|---|
| name_len | u8 | |
| name | ASCII | নিচের তালিকার নাম |
| dtype | u8 | `1`=int8, `2`=float32 |
| ndim | u8 | 1 বা 2 |
| dims | ndim×u32 | row-major আকার |
| scale | f32 | int8 হলে dequantize গুণক; float32 হলে `1.0` |
| byte_len | u32 | ডাটার byte সংখ্যা |
| data | byte_len byte | row-major; int8 signed byte, float32 LE |

Dequantize: `value = int8_value × scale` (per-tensor symmetric, zero-point নেই)।
ছোট bias tensor (`pause_mlp.0.bias`, `fc.bias`) float32-তে আছে, বাকি সব int8।

### Tensor তালিকা (ক্রম ও আকার, বর্তমান BN ফাইল)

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

## Inference (হুবহু এই হিসাব)

1. **শব্দ ভাগ**: ASR লেখা whitespace দিয়ে ভাগ। প্রতি শব্দের শেষের বিদ্যমান চিহ্ন
   (`।,?!.` ইত্যাদি) ও প্রান্তের উদ্ধৃতি/বন্ধনী ছেঁটে lookup-শব্দ বানাও
   (STRIP সেট: `।,?!.:;ঃ"'‘’“”()[]-–—`)।
   মূল শব্দটা রেন্ডারের জন্য রেখে দাও; মডেল শুধু চিহ্ন ঠিক করে, শব্দ বদলায় না।
   vocab-এ না থাকলে index `1` (`<UNK>`)।
2. **Pause ফিচার** (শব্দের পরের বিরতি `p` সেকেন্ড; না জানা থাকলে `p=0`):
   ```
   [ ln(1 + p*10) / 3,  p < 0.12 ? 1 : 0,  0.12 <= p < 0.45 ? 1 : 0,  p >= 0.45 ? 1 : 0 ]
   ```
   শেষ শব্দের বিরতি সাধারণত বড় (বাক্য শেষ) বা 0 — দুটোতেই মডেল ট্রেইন করা (pause dropout)।
3. **Input**: `x_t = concat(emb[word], relu(pause_mlp_weight · pause_feat + pause_mlp_bias))` (80 মাত্রা)
4. **BiLSTM** (PyTorch gate ক্রম **i, f, g, o**; প্রতি দিক আলাদা ওজন, reverse দিক উল্টো ক্রমে চালিয়ে আবার সাজাও):
   ```
   gates = W_ih·x_t + b_ih + W_hh·h + b_hh        (512)
   i = sigmoid(gates[0:128]);  f = sigmoid(gates[128:256])
   g = tanh(gates[256:384]);   o = sigmoid(gates[384:512])
   c = f*c + i*g;              h = o*tanh(c)        (শুরুতে h=c=0)
   ```
5. **Logits**: `fc_weight · concat(h_fwd, h_rev) + fc_bias + logit_bias` → argmax
   (tie হলে ছোট index)। লেবেল `O` হলে কিছু না, নাহলে মূল শব্দের পরে চিহ্নটা বসাও।
6. শব্দগুলো space দিয়ে জোড়া দাও।

এই হিসাব ঠিকভাবে বাস্তবায়ন করলে ফাইলের ভেতরের ওজন ও bias অনুযায়ী লেবেল পাওয়া যাবে।

## সতর্কতা

- বিরতির বণ্টন ট্রেইনে সিনথেটিক ছিল; আসল ASR বিরতি (word timestamp/VAD) দিয়ে যাচাই বাকি।
  বিরতি না পেলে `p=0` দিলেও মডেল কাজ করে (fallback), তবে কমা দুর্বল হবে।
- ডাউনলোডের পর README-তে দেওয়া SHA-256 মিলিয়ে নেবে, ফাইলের ভেতরের CRC32-ও যাচাই করবে।
- মডেল আপডেট হলে `model_version` বাড়বে, একই ফরম্যাটে নতুন ফাইল আসবে।
- ডাটা কৃতিত্ব: Mozilla Common Voice বাংলা (CC0) + AI4Bharat Sangraha (CC BY 4.0)।
