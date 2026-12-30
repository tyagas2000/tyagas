# Chessbot NNUE Eğitim Hattı (`bullet` + CUDA)

Bu klasör, ana satranç motorundan (`chessbot`) bağımsız bir Rust eğitim paketidir. Ana motor sıfır harici bağımlılıkla derlenmeye devam eder.

## Ağ Mimarisi (Motorla Birebir Uyumlu)
- Girdi özellikleri: `Chess768` (12 taş × 64 kare, iki perspektif)
- Katman yapısı: `(768 -> 256)x2 -> 1`
- Aktivasyon: **SCReLU** (`clamp(x, 0, 255)^2`)
- Kuantizasyon: `i16` (`QA = 255`, `QB = 64`, `SCALE = 400`)
- Çıktı dosya boyutu: `394 754` bayt (ham) veya `394 816` bayt (64-bayt hizalı)

## Gereksinimler (RTX 4060 / 8 GB VRAM)
- Rust toolchain (güncel stable)
- NVIDIA CUDA Toolkit (`nvcc --version` ile doğrulanmalı)
- İnternet bağlantısı (ilk derlemede `bullet_lib` GitHub'dan indirilir)

## Örnek Açık Veri Setleri
- Stockfish `.binpack` veri setleri (ör. `test80-*.binpack`)
- `bulletformat` `.data` dosyaları

## Eğitimi Başlatma ve Kaldığı Yerden Devam Etme

1. Sıfırdan başlatma (`.binpack` veya `.data`):
```bash
cd /home/tyagas/Chessbot/trainer
chmod +x run_train.sh
DATA_PATH=/yol/veri.binpack ./run_train.sh
```

2. `Ctrl+C` ile durdurduktan sonra kaldığı yerden devam etme:
Aynı komutu tekrar çalıştırmanız yeterlidir; `run_train.sh` `checkpoints/` içindeki en yüksek `chessbot-256-<N>` klasörünü bulup `START_SUPERBATCH=<N+1>` ve `LOAD_CHECKPOINT=checkpoints/chessbot-256-<N>` ile otomatik devam eder.

3. Özelleştirilebilir ortam değişkenleri:
- `NET_ID` (varsayılan: `chessbot-256`)
- `OUTPUT_DIR` (varsayılan: `checkpoints`)
- `SUPERBATCHES` (varsayılan: `400`)
- `SAVE_RATE` (varsayılan: `10`)
- `INITIAL_LR` (varsayılan: `0.001`)
- `FINAL_LR` (varsayılan: `0.00001`)
- `WDL_WEIGHT` (varsayılan: `0.75`)
- `THREADS` (varsayılan: `4`)
- `BINPACK_BUFFER_MB` (varsayılan: `1024`)

## Eğitilen Ağırlığı Motora Yükleme
Eğitim sırasında `checkpoints/<NET_ID>-<SB>/quantised.bin` (veya `.bin`) dosyası üretilir.

UCI üzerinden çalışma zamanında yüklemek için:
```text
uci
setoption name EvalFile value /home/tyagas/Chessbot/trainer/checkpoints/chessbot-256-400/quantised.bin
isready
d
```

`EvalFile` boş bırakılırsa (veya `value none` verilirse) motor otomatik olarak klasik PeSTO değerlendirmesine düşer.

> **Not:** `bullet_lib` Git reposunun en güncel sürümünde `trainer.load_from_checkpoint` imza adı commit'e göre değişiklik gösterebilir; ilk `cargo build --release` sırasında derleyici uyarı verirse ilgili tek satır mevcut `bullet_lib` sürümünün checkpoint yükleme metoduna uyarlanabilir.
