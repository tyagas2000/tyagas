use std::env;
use std::path::Path;

use bullet_lib::{
    game::{
        inputs::{get_num_buckets, ChessBucketsMirrored},
        outputs::MaterialCount,
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        InitSettings, Shape,
    },
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{
        loader::{
            sfbinpack::{MoveType, PieceType, SfBinpackLoader, TrainingDataEntry},
            DirectSequentialDataLoader,
        },
        ValueTrainerBuilder,
    },
};

/// Must match `src/nnue.rs` exactly.
const HIDDEN_SIZE: usize = 512;
const OUTPUT_BUCKETS: usize = 8;
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;

/// Horizontally mirrored 8-king-bucket layout (ranks 1..=8, files a..=d; e..=h mirrored via `sq ^ 7`).
/// Must match `src/nnue.rs::KING_BUCKET_LAYOUT` identically.
#[rustfmt::skip]
const KING_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3, // Rank 1: a1/h1, b1/g1, c1/f1, d1/e1
    4, 4, 5, 5, // Rank 2: a2-b2/g2-h2, c2-d2/e2-f2
    6, 6, 6, 6, // Rank 3
    6, 6, 6, 6, // Rank 4
    7, 7, 7, 7, // Rank 5
    7, 7, 7, 7, // Rank 6
    7, 7, 7, 7, // Rank 7
    7, 7, 7, 7, // Rank 8
];
const NUM_INPUT_BUCKETS: usize = get_num_buckets(&KING_BUCKET_LAYOUT); // 8

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

fn filter_quiet(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10_000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn main() {
    let data_path = env::var("DATA_PATH").unwrap_or_else(|_| {
        eprintln!(
            "Hata: DATA_PATH ortam degiskeni tanimli degil.\n\
             Ornek: DATA_PATH=data/training.binpack ./run_train.sh\n\
             veya:  DATA_PATH=data/baseline.data ./run_train.sh"
        );
        std::process::exit(1);
    });

    if !Path::new(&data_path).exists() {
        eprintln!("Hata: veri dosyasi bulunamadi: {data_path}");
        std::process::exit(1);
    }

    let net_id: String =
        env::var("NET_ID").unwrap_or_else(|_| "tyagas-v8-kb8-512-ob8".to_string());
    let output_dir: String = env::var("OUTPUT_DIR").unwrap_or_else(|_| "checkpoints".to_string());
    let superbatches: usize = env_or("SUPERBATCHES", 120);
    let start_superbatch: usize = env_or("START_SUPERBATCH", 1);
    let save_rate: usize = env_or("SAVE_RATE", 20);
    let initial_lr: f32 = env_or("INITIAL_LR", 0.001);
    let final_lr: f32 = env_or("FINAL_LR", 0.00001);
    let wdl_weight: f32 = env_or("WDL_WEIGHT", 0.50);
    let threads: usize = env_or("THREADS", 6);
    let binpack_buffer_mb: usize = env_or("BINPACK_BUFFER_MB", 1024);

    if start_superbatch > superbatches {
        println!(
            "Egitim zaten tamamlanmis (start_superbatch={start_superbatch} > superbatches={superbatches})."
        );
        return;
    }

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(KING_BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            // Merge the input factoriser weights directly into `l0w` on export (zero runtime cost).
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights
                        .into_iter()
                        .zip(factoriser)
                        .map(|(a, b)| a + b)
                        .collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // Shared 768->HIDDEN factoriser accelerates learning across rarer king buckets.
            let l0f = builder.new_weights("l0f", Shape::new(HIDDEN_SIZE, 768), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(NUM_INPUT_BUCKETS);

            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, HIDDEN_SIZE);
            l0.weights = l0.weights + expanded_factoriser;

            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    // Guard against i16 quantisation overflow when `l0w + l0f` are merged.
    let stricter_clipping = AdamWParams {
        max_weight: 0.99,
        min_weight: -0.99,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", stricter_clipping);
    trainer.optimiser.set_params_for_weight("l0f", stricter_clipping);

    if let Ok(ckpt_path) = env::var("LOAD_CHECKPOINT") {
        let trimmed = ckpt_path.trim();
        if !trimmed.is_empty() {
            println!("Checkpoint yukleniyor: {trimmed}");
            trainer.load_from_checkpoint(trimmed);
        }
    }

    let schedule = TrainingSchedule {
        net_id: net_id.clone(),
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_weight },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: superbatches,
        },
        save_rate,
    };

    let settings = LocalSettings {
        threads,
        test_set: None,
        output_directory: &output_dir,
        batch_queue_size: 32,
    };

    println!(
        "Egitim basliyor: net_id={net_id}, arch=768x{NUM_INPUT_BUCKETS}hm->{HIDDEN_SIZE}x2->{OUTPUT_BUCKETS} (SCReLU+factoriser), \
         data={data_path}, sb={start_superbatch}..={superbatches}, lr={initial_lr}->{final_lr}, \
         wdl={wdl_weight}, save_rate={save_rate}, threads={threads}"
    );

    let path = Path::new(&data_path);
    if data_path.ends_with(".binpack") {
        let loader = SfBinpackLoader::new(&data_path, binpack_buffer_mb, threads, filter_quiet);
        trainer.run(&schedule, &settings, &loader);
    } else if path.is_dir() {
        let mut shard_paths = collect_data_shards(path);
        shard_paths.sort();
        if shard_paths.is_empty() {
            eprintln!("Hata: klasorde .data shard dosyasi bulunamadi: {data_path}");
            std::process::exit(1);
        }
        println!("{} adet .data shard yukleniyor...", shard_paths.len());
        let refs: Vec<&str> = shard_paths.iter().map(|s| s.as_str()).collect();
        let loader = DirectSequentialDataLoader::new(&refs);
        trainer.run(&schedule, &settings, &loader);
    } else {
        let data_paths = [data_path.as_str()];
        let loader = DirectSequentialDataLoader::new(&data_paths);
        trainer.run(&schedule, &settings, &loader);
    }

    println!("Egitim tamamlandi. Cikti klasoru: {output_dir}");
}

fn collect_data_shards(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("data") {
                if let Some(s) = p.to_str() {
                    out.push(s.to_string());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_sorted_data_shards_from_dir() {
        let tmp = std::env::temp_dir().join("tyagas_trainer_shard_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("shard_0001.data"), vec![0u8; 32]).unwrap();
        std::fs::write(tmp.join("shard_0000.data"), vec![0u8; 32]).unwrap();
        std::fs::write(tmp.join("notes.txt"), b"ignore").unwrap();

        let mut shards = collect_data_shards(&tmp);
        shards.sort();
        assert_eq!(shards.len(), 2);
        assert!(shards[0].ends_with("shard_0000.data"));
        assert!(shards[1].ends_with("shard_0001.data"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
