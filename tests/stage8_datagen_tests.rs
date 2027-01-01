use std::fs;
use std::mem;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tyagas::attacks;
use tyagas::datagen::{
    self, BulletChessBoard, DatagenConfig, GameResult, ShuffleConfig, MAX_OPENING_EVAL_CP,
};
use tyagas::nnue;
use tyagas::position::Position;
use tyagas::types::{Color, PieceType, Square};

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("tyagas_{tag}_{ns}"))
}

#[test]
fn bullet_chess_board_layout_and_perspective_flip() {
    attacks::init();
    assert_eq!(mem::size_of::<BulletChessBoard>(), 32);

    // 1. Startpos (White to move): no flip.
    let sp = Position::startpos();
    let rec_w = BulletChessBoard::from_position(&sp, 42, GameResult::WhiteWin);
    rec_w.validate().expect("valid startpos record");
    assert_eq!(rec_w.occ.count_ones(), 32);
    assert_eq!(rec_w.score, 42);
    assert_eq!(rec_w.result, 2, "White win from White STM must be 2");
    assert_eq!(rec_w.result_f32(), 1.0);
    assert_eq!(rec_w.ksq, Square::E1.index() as u8);
    // Black king is on E8 (60); `bulletformat` stores opp_ksq ^ 56 = 60 ^ 56 = 4 (E1).
    assert_eq!(rec_w.opp_ksq, (Square::E8.index() ^ 56) as u8);
    assert_eq!(rec_w.extra, [0, 0, 0]);

    // Round-trip through exact 32-byte little-endian layout (what DirectSequentialDataLoader reads).
    let raw = rec_w.to_bytes();
    let decoded = BulletChessBoard::from_bytes(&raw);
    assert_eq!(decoded, rec_w);

    // Check every piece matches `nnue::feature_index` for `Chess768` (STM perspective).
    let pieces_w = decoded.decode_pieces().unwrap();
    assert_eq!(pieces_w.len(), 32);
    for &(sq_stm, is_opp, pt) in &pieces_w {
        let piece_color = if is_opp { Color::Black } else { Color::White };
        let feat = nnue::feature_index(Color::White, piece_color, pt, Square(sq_stm));
        assert!(feat < 768);
        let expected_piece = sp.mailbox[sq_stm as usize].expect("piece on sq");
        assert_eq!(expected_piece.color(), piece_color);
        assert_eq!(expected_piece.piece_type(), pt);
    }

    // 2. Asymmetric Black-to-move position: verifies vertical flip (`swap_bytes` / `^ 56`),
    // color inversion, STM-relative score, and WDL encoding.
    let fen = "4k3/8/8/8/3q4/8/4P3/4K3 b - - 0 1";
    let pos_b = Position::from_fen(fen).unwrap();
    let rec_b = BulletChessBoard::from_position(&pos_b, 350, GameResult::BlackWin);
    rec_b.validate().expect("valid Black-to-move record");
    assert_eq!(rec_b.score, 350);
    assert_eq!(rec_b.result, 2, "Black win from Black STM must be 2");
    assert_eq!(rec_b.ksq, (Square::E8.index() ^ 56) as u8);
    assert_eq!(rec_b.opp_ksq, Square::E1.index() as u8);

    let pieces_b = rec_b.decode_pieces().unwrap();
    assert_eq!(pieces_b.len(), 4);
    // Black queen on d4 (27) flipped to d5 (27^56=35) as `is_opp = false`.
    assert!(pieces_b.contains(&((Square::D4.index() ^ 56) as u8, false, PieceType::Queen)));
    // White pawn on e2 (12) flipped to e7 (12^56=52) as `is_opp = true`.
    assert!(pieces_b.contains(&((Square::E2.index() ^ 56) as u8, true, PieceType::Pawn)));

    // WhiteWin from Black STM must encode as 0 (loss); Draw as 1.
    let mut rec_loss = rec_b;
    rec_loss.set_result(Color::Black, GameResult::WhiteWin);
    assert_eq!(rec_loss.result, 0);
    assert_eq!(rec_loss.result_f32(), 0.0);

    let mut rec_draw = rec_b;
    rec_draw.set_result(Color::Black, GameResult::Draw);
    assert_eq!(rec_draw.result, 1);
    assert_eq!(rec_draw.result_f32(), 0.5);
}

#[test]
fn datagen_writes_valid_sharded_bulletformat_and_stops_cleanly() {
    let out_dir = unique_temp_dir("datagen_test");
    let cfg = DatagenConfig {
        threads: 2,
        nodes: 400,
        target_positions: 150,
        out_dir: out_dir.clone(),
        hash_mb: 8,
        shard_size: 60,
        seed: 0x1234_5678_9ABC_DEF0,
        time_limit_secs: Some(30),
    };

    let stats = datagen::run_datagen(&cfg, None).expect("datagen should succeed");
    assert_eq!(stats.positions_written, 150);
    assert_eq!(stats.bytes_written, 150 * 32);
    assert!(stats.games_completed >= 1);

    // Expect 3 shards: 60 + 60 + 30 positions.
    let mut shard_files: Vec<_> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("data"))
        .collect();
    shard_files.sort();
    assert_eq!(shard_files.len(), 3, "expected 3 shard files: {shard_files:?}");

    let mut total_records = 0usize;
    let mut wdl_seen = [false; 3];
    for path in &shard_files {
        let bytes = fs::read(path).unwrap();
        assert_eq!(bytes.len() % 32, 0, "shard {} misaligned", path.display());
        for chunk in bytes.chunks_exact(32) {
            let arr: &[u8; 32] = chunk.try_into().unwrap();
            let rec = BulletChessBoard::from_bytes(arr);
            rec.validate().expect("record must be structurally valid");
            assert!(
                (rec.score as i32).abs() < 3000,
                "score {} out of quiet filter bounds",
                rec.score
            );
            assert!(rec.result <= 2);
            wdl_seen[rec.result as usize] = true;
            total_records += 1;
        }
    }
    assert_eq!(total_records, 150);
    assert!(wdl_seen.iter().any(|&v| v));

    // Verify clean external stop leaves zero corrupt records and appends to a new shard index.
    let stop_flag = Arc::new(AtomicBool::new(true));
    let stopped_stats =
        datagen::run_datagen(&cfg, Some(stop_flag)).expect("stopped datagen should succeed");
    assert_eq!(stopped_stats.positions_written, 0);

    // Confirm all shards remain exact multiples of 32 bytes.
    for entry in fs::read_dir(&out_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("data") {
            assert_eq!(fs::metadata(&path).unwrap().len() % 32, 0);
        }
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn datagen_opening_eval_cap_is_balanced_300cp() {
    assert_eq!(MAX_OPENING_EVAL_CP, 300);
}

#[test]
fn shuffle_dataset_preserves_exact_multiset_and_shuffles_globally() {
    attacks::init();
    let in_dir = unique_temp_dir("shuffle_in");
    let out_dir = unique_temp_dir("shuffle_out");
    let out_single = unique_temp_dir("shuffle_single").join("all.data");
    fs::create_dir_all(&in_dir).unwrap();

    let sp = Position::startpos();
    let mut expected = Vec::with_capacity(1000);
    for i in 0..1000i16 {
        let res = match i % 3 {
            0 => GameResult::BlackWin,
            1 => GameResult::Draw,
            _ => GameResult::WhiteWin,
        };
        let rec = BulletChessBoard::from_position(&sp, i - 500, res);
        expected.push(rec.to_bytes());
    }

    // Write across 3 small shard files: 350 + 350 + 300.
    for (idx, slice) in [
        &expected[0..350],
        &expected[350..700],
        &expected[700..1000],
    ]
    .iter()
    .enumerate()
    {
        let mut buf = Vec::with_capacity(slice.len() * 32);
        for rec in *slice {
            buf.extend_from_slice(rec);
        }
        fs::write(in_dir.join(format!("shard_{idx:04}.data")), buf).unwrap();
    }

    // Sharded output test (400 + 400 + 200).
    let stats = datagen::shuffle_dataset(&ShuffleConfig {
        input: in_dir.clone(),
        output: out_dir.clone(),
        buckets: 8,
        shard_size: 400,
        seed: 0xDEAD_BEEF_1234_5678,
    })
    .expect("sharded shuffle should succeed");
    assert_eq!(stats.input_files, 3);
    assert_eq!(stats.output_files, 3);
    assert_eq!(stats.total_records, 1000);

    // Ensure no temp `.shuffle_tmp_*` directory remains.
    let entries: Vec<_> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        entries.len(),
        3,
        "expected only 3 shard files, got {entries:?}"
    );

    let mut actual_order = Vec::with_capacity(1000);
    let mut shard_paths: Vec<_> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    shard_paths.sort();
    assert_eq!(fs::metadata(&shard_paths[0]).unwrap().len(), 400 * 32);
    assert_eq!(fs::metadata(&shard_paths[1]).unwrap().len(), 400 * 32);
    assert_eq!(fs::metadata(&shard_paths[2]).unwrap().len(), 200 * 32);

    for p in shard_paths {
        let bytes = fs::read(p).unwrap();
        for chunk in bytes.chunks_exact(32) {
            let arr: [u8; 32] = chunk.try_into().unwrap();
            actual_order.push(arr);
        }
    }
    assert_ne!(actual_order, expected, "output order must be shuffled");

    let mut exp_sorted = expected.clone();
    let mut act_sorted = actual_order.clone();
    exp_sorted.sort();
    act_sorted.sort();
    assert_eq!(act_sorted, exp_sorted, "multiset mismatch after shuffle");

    // Single `.data` file output test.
    let single_stats = datagen::shuffle_dataset(&ShuffleConfig {
        input: in_dir.clone(),
        output: out_single.clone(),
        buckets: 4,
        shard_size: 5_000_000,
        seed: 0x0102_0304_0506_0708,
    })
    .expect("single-file shuffle should succeed");
    assert_eq!(single_stats.output_files, 1);
    assert_eq!(single_stats.total_records, 1000);
    let single_bytes = fs::read(&out_single).unwrap();
    assert_eq!(single_bytes.len(), 1000 * 32);
    let mut single_sorted: Vec<[u8; 32]> = single_bytes
        .chunks_exact(32)
        .map(|c| c.try_into().unwrap())
        .collect();
    single_sorted.sort();
    assert_eq!(single_sorted, exp_sorted);

    let _ = fs::remove_dir_all(&in_dir);
    let _ = fs::remove_dir_all(&out_dir);
    if let Some(parent) = out_single.parent() {
        let _ = fs::remove_dir_all(parent);
    }
}
