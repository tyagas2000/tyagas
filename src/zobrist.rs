pub struct ZobristKeys {
    pub piece_keys: [[[u64; 64]; 6]; 2],
    pub castling_keys: [u64; 16],
    pub ep_file_keys: [u64; 8],
    pub side_key: u64,
}

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl ZobristKeys {
    const fn new() -> ZobristKeys {
        let mut seed = 0x243F_6A88_85A3_08D3u64;

        let mut piece_keys = [[[0u64; 64]; 6]; 2];
        let mut c = 0;
        while c < 2 {
            let mut pt = 0;
            while pt < 6 {
                let mut sq = 0;
                while sq < 64 {
                    piece_keys[c][pt][sq] = splitmix64(&mut seed);
                    sq += 1;
                }
                pt += 1;
            }
            c += 1;
        }

        let mut castling_keys = [0u64; 16];
        let mut i = 0;
        while i < 16 {
            castling_keys[i] = splitmix64(&mut seed);
            i += 1;
        }

        let mut ep_file_keys = [0u64; 8];
        let mut f = 0;
        while f < 8 {
            ep_file_keys[f] = splitmix64(&mut seed);
            f += 1;
        }

        let side_key = splitmix64(&mut seed);

        ZobristKeys {
            piece_keys,
            castling_keys,
            ep_file_keys,
            side_key,
        }
    }
}

pub static ZOBRIST: ZobristKeys = ZobristKeys::new();
