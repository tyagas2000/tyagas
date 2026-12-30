#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

NET_ID="${NET_ID:-tyagas-512-ob8}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints}"
SUPERBATCHES="${SUPERBATCHES:-160}"
SAVE_RATE="${SAVE_RATE:-20}"
THREADS="${THREADS:-4}"
BINPACK_BUFFER_MB="${BINPACK_BUFFER_MB:-1024}"

if [[ -z "${DATA_PATH:-}" ]]; then
    echo "Kullanim: DATA_PATH=/yol/veri.binpack ./run_train.sh"
    echo "   veya:  DATA_PATH=/yol/veri.data ./run_train.sh"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# En son tamamlanan checkpoint klasorunu bul (or. checkpoints/chessbot-256-120)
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
    exit 0
fi

export NET_ID OUTPUT_DIR SUPERBATCHES SAVE_RATE THREADS BINPACK_BUFFER_MB DATA_PATH
export START_SUPERBATCH=$((LATEST_SB + 1))

if (( LATEST_SB > 0 )); then
    export LOAD_CHECKPOINT="$OUTPUT_DIR/${NET_ID}-${LATEST_SB}"
    echo "Checkpoint bulundu: $LOAD_CHECKPOINT -> Superbatch $START_SUPERBATCH'ten devam ediliyor..."
else
    unset LOAD_CHECKPOINT || true
    echo "Checkpoint bulunamadi -> Superbatch 1'den sifirdan egitim basliyor..."
fi

cargo run --release
