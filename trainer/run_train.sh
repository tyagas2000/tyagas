#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

NET_ID="${NET_ID:-tyagas-v8-kb8-512-ob8}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints}"
DATA_PATH="${DATA_PATH:-data/v8_selfplay}"
SUPERBATCHES="${SUPERBATCHES:-120}"
SAVE_RATE="${SAVE_RATE:-20}"
INITIAL_LR="${INITIAL_LR:-0.001}"
FINAL_LR="${FINAL_LR:-0.00001}"
WDL_WEIGHT="${WDL_WEIGHT:-0.50}"
THREADS="${THREADS:-6}"
BINPACK_BUFFER_MB="${BINPACK_BUFFER_MB:-1024}"

if [[ ! -e "$DATA_PATH" ]]; then
    echo "Hata: veri yolu bulunamadi: $DATA_PATH"
    echo "Kullanim: DATA_PATH=data/v8_selfplay ./run_train.sh"
    echo "   veya:  DATA_PATH=/yol/veri.binpack ./run_train.sh"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

publish_final() {
    local src="$OUTPUT_DIR/${NET_ID}-${SUPERBATCHES}/quantised.bin"
    local dst_dir="$OUTPUT_DIR/${NET_ID}"
    if [[ -f "$src" ]]; then
        mkdir -p "$dst_dir"
        cp -f "$src" "$dst_dir/quantised.bin"
        echo "Son agirlik kopyalandi: $dst_dir/quantised.bin"
    fi
}

# En son tamamlanan checkpoint klasorunu bul (or. checkpoints/tyagas-v8-kb8-512-ob8-40)
LATEST_SB=0
for dir in "$OUTPUT_DIR"/"${NET_ID}"-*; do
    if [[ -d "$dir" ]]; then
        base="$(basename "$dir")"
        sb="${base##*-}"
        if [[ "$sb" =~ ^[0-9]+$ ]] && (( sb > LATEST_SB )); then
            LATEST_SB="$sb"
        fi
    fi
done

if (( LATEST_SB >= SUPERBATCHES )); then
    echo "Egitim zaten $LATEST_SB/$SUPERBATCHES superbatch'e ulasmis."
    publish_final
    exit 0
fi

export NET_ID OUTPUT_DIR SUPERBATCHES SAVE_RATE INITIAL_LR FINAL_LR WDL_WEIGHT THREADS BINPACK_BUFFER_MB DATA_PATH
export START_SUPERBATCH=$((LATEST_SB + 1))

if (( LATEST_SB > 0 )); then
    export LOAD_CHECKPOINT="$OUTPUT_DIR/${NET_ID}-${LATEST_SB}"
    echo "Checkpoint bulundu: $LOAD_CHECKPOINT -> Superbatch $START_SUPERBATCH'ten devam ediliyor..."
else
    unset LOAD_CHECKPOINT || true
    echo "Checkpoint bulunamadi -> Superbatch 1'den sifirdan egitim basliyor..."
fi

cargo run --release
publish_final
