use std::env;
use std::path::Path;

use bullet_lib::{
    game::{inputs::Chess768, outputs::MaterialCount},
    nn::optimiser::AdamW,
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

    let net_id: String = env::var("NET_ID").unwrap_or_else(|_| "tyagas-512-ob8".to_string());
    let output_dir: String = env::var("OUTPUT_DIR").unwrap_or_else(|_| "checkpoints".to_string());
    let superbatches: usize = env_or("SUPERBATCHES", 160);
    let start_superbatch: usize = env_or("START_SUPERBATCH", 1);
    let save_rate: usize = env_or("SAVE_RATE", 20);
    let initial_lr: f32 = env_or("INITIAL_LR", 0.001);
    let final_lr: f32 = env_or("FINAL_LR", 0.00001);
    let wdl_weight: f32 = env_or("WDL_WEIGHT", 0.75);
    let threads: usize = env_or("THREADS", 4);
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
        .inputs(Chess768)
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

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
        "Egitim basliyor: net_id={net_id}, data={data_path}, sb={start_superbatch}..={superbatches}, \
         lr={initial_lr}->{final_lr}, wdl={wdl_weight}, save_rate={save_rate}, threads={threads}"
    );

    if data_path.ends_with(".binpack") {
        let loader = SfBinpackLoader::new(&data_path, binpack_buffer_mb, threads, filter_quiet);
        trainer.run(&schedule, &settings, &loader);
    } else {
        let data_paths = [data_path.as_str()];
        let loader = DirectSequentialDataLoader::new(&data_paths);
        trainer.run(&schedule, &settings, &loader);
    }

    println!("Egitim tamamlandi. Cikti klasoru: {output_dir}");
}
