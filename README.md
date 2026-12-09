# Model AI Penerjemah Teks Offline (`zoz_nllb_optimal_id_en_int8`)

Model AI penerjemah teks offline (*Machine Translation*) untuk menerjemahkan teks **Bahasa Indonesia ↔ Bahasa Inggris** secara lokal tanpa memerlukan koneksi internet maupun API berbayar.

Model ini berbasis arsitektur **Meta NLLB-200** (~600M parameter) yang telah di-*fine-tune* oleh **Zozi Atul Azimi** (`Zozi0999`), kemudian dikonversi ke format **ONNX Runtime** menggunakan Hugging Face Optimum dan dikompresi dengan **kuantisasi dinamis INT8 (`QUInt8`)** agar berjalan ringan dan cepat di CPU biasa tanpa membutuhkan GPU.

---

## Ringkasan & Atribusi

- **Nama Model / Paket:** `zoz_nllb_optimal_id_en_int8`
- **Fine-Tuning oleh:** **Zozi Atul Azimi** ([Zozi0999](https://github.com/Zozi0999))
- **Model Dasar:** Meta NLLB-200 (~600M parameter / `M2M100ForConditionalGeneration`)
- **Tugas:** Terjemahan Teks Offline (*Offline Neural Machine Translation*)
- **Pasangan Bahasa Utama:** Bahasa Indonesia (`ind_Latn`) ↔ Bahasa Inggris (`eng_Latn`)
- **Format & Optimasi:** ONNX Runtime + Dynamic INT8 Quantization (`QUInt8`) + KV-Cache

---

## Spesifikasi Teknis

Berdasarkan konfigurasi pada `config.json`, `ort_config.json`, dan `generation_config.json`:

| Parameter | Nilai |
| --- | --- |
| **Arsitektur** | `M2M100ForConditionalGeneration` (`model_type: m2m_100`) |
| **Encoder / Decoder Layers** | 12 encoder layers / 12 decoder layers |
| **Attention Heads** | 16 |
| **Hidden Size (`d_model`)** | 1024 |
| **FFN Dimension** | 4096 |
| **Vocabulary Size** | `256,206` (`NllbTokenizer` + SentencePiece) |
| **Max Position Embeddings** | `1024` |
| **Default Max Length** | `200` |
| **Format Runtime** | ONNX Runtime (Hugging Face Optimum) |
| **KV-Cache** | Aktif (`use_cache: true`, `decoder_with_past_model_quantized.onnx`) |
| **Kuantisasi** | Dynamic INT8 (`QUInt8`, format `QOperator`, mode `IntegerOps`, `per_channel: true`) |
| **Kode Bahasa Utama** | `ind_Latn` (Indonesia) ↔ `eng_Latn` (Inggris) |

---

## Daftar File dalam Repository

> **Catatan:** File bobot model berukuran besar (`*.onnx`) disimpan menggunakan **Git LFS**.

| Nama File | Ukuran | Keterangan |
| --- | --- | --- |
| `encoder_model_quantized.onnx` | ~419 MB (419.180.071 B) | Model encoder ONNX terkuantisasi INT8 (**Git LFS**) |
| `decoder_model_quantized.onnx` | ~734 MB (734.458.994 B) | Model decoder ONNX terkuantisasi INT8 (**Git LFS**) |
| `decoder_with_past_model_quantized.onnx` | ~709 MB (708.961.280 B) | Model decoder ONNX dengan *KV-cache* (**Git LFS**) |
| `tokenizer.json` | ~32,2 MB (32.240.136 B) | Konfigurasi & kosakata tokenizer cepat |
| `sentencepiece.bpe.model` | ~4,85 MB (4.852.054 B) | Model subword SentencePiece BPE |
| `tokenizer_config.json` | ~39,9 KB (39.891 B) | Pengaturan tokenizer NLLB |
| `special_tokens_map.json` | ~4,2 KB (4.232 B) | Pemetaan token khusus (`bos`, `eos`, `pad`, `unk`) |
| `config.json` | 836 B | Konfigurasi arsitektur model |
| `ort_config.json` | 763 B | Konfigurasi optimasi & kuantisasi Optimum ONNX Runtime |
| `generation_config.json` | 164 B | Parameter default generasi teks |

---

## Cara Clone & Instalasi

### 1. Clone Repository (dengan Git LFS)

Pastikan **Git LFS** sudah terpasang agar file `.onnx` ikut terunduh dengan benar:

```bash
git lfs install
git clone https://github.com/Zozi0999/model-AI-penerjemah-teks-offline-Machine-Translation-.git
cd model-AI-penerjemah-teks-offline-Machine-Translation-
```

### 2. Instalasi Dependensi Python

```bash
pip install "optimum[onnxruntime]" transformers sentencepiece
```

---

## Contoh Penggunaan (Python)

Berikut contoh skrip Python untuk menjalankan terjemahan offline dua arah (`ind_Latn` → `eng_Latn` dan `eng_Latn` → `ind_Latn`) di CPU:

```python
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

MODEL_DIR = "."

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = ORTModelForSeq2SeqLM.from_pretrained(MODEL_DIR)


def translate(text: str, src_lang: str = "ind_Latn", tgt_lang: str = "eng_Latn", max_length: int = 200) -> str:
    tokenizer.src_lang = src_lang
    inputs = tokenizer(text, return_tensors="pt")
    generated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lang),
        max_length=max_length,
    )
    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]


if __name__ == "__main__":
    teks_id = "Halo, model AI ini dapat menerjemahkan teks secara offline langsung di CPU."
    hasil_en = translate(teks_id, src_lang="ind_Latn", tgt_lang="eng_Latn")
    print("ID -> EN:", hasil_en)

    teks_en = "Offline machine translation helps protect user privacy."
    hasil_id = translate(teks_en, src_lang="eng_Latn", tgt_lang="ind_Latn")
    print("EN -> ID:", hasil_id)
```

---

## Lisensi & Catatan

- **Fine-Tuning & Optimasi:** Di-*fine-tune* dan dikemas oleh **Zozi Atul Azimi** (`Zozi0999`).
- **Lisensi Model Dasar:** Karena berbasis **Meta NLLB-200**, penggunaan model ini mengikuti ketentuan lisensi model dasar **CC-BY-NC-4.0** (non-komersial dengan atribusi).
