use std::sync::OnceLock;

use crate::bitboard::Bitboard;
use crate::types::{Color, Square};

#[derive(Copy, Clone, Debug)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

pub struct AttackTables {
    knight_attacks: [Bitboard; 64],
    king_attacks: [Bitboard; 64],
    pawn_attacks: [[Bitboard; 64]; 2],
    rook_magics: [MagicEntry; 64],
    rook_attacks: Vec<Bitboard>,
    bishop_magics: [MagicEntry; 64],
    bishop_attacks: Vec<Bitboard>,
    between: [[Bitboard; 64]; 64],
    line: [[Bitboard; 64]; 64],
}

static TABLES: OnceLock<AttackTables> = OnceLock::new();

#[rustfmt::skip]
const ROOK_MAGICS: [u64; 64] = [
    0x0080008040002012, 0x0240200410004001, 0x0880100120010A80, 0x1100100004082100,
    0x3200200201041008, 0x0200100200043158, 0x0400080210008401, 0x2280004224800100,
    0x020A800180C00020, 0x0082002080410A0A, 0x0001004100102000, 0x4020800800100482,
    0x2802002004100A01, 0xC100800400020080, 0x0044000108441002, 0x0032800280004300,
    0x9880084000200040, 0x824D010021401280, 0x0080848020001000, 0x50C0090021001002,
    0x0008010004100900, 0x0810808002000400, 0x9011040088100201, 0x220002001D508401,
    0x0040400080102080, 0x0420200040085000, 0x0020820200204016, 0x0082080280100080,
    0x9190050100080011, 0x0802000200100508, 0x000A010400100802, 0x0000846200140081,
    0x10004002A2800080, 0x0000220882004100, 0x0800812002801004, 0x03A0800800801000,
    0x0101000801000410, 0x0000800200800400, 0x0008081184003032, 0x0000190882002044,
    0x0040002040808000, 0x0800200050004000, 0x0010001020008080, 0x0100081042020020,
    0x0080080004008080, 0x000B040002008080, 0x00C47088550C0002, 0x0041210C80420014,
    0x2010204080010100, 0x00020E8048230200, 0x8002082440108200, 0x0000801000080080,
    0x9224000800800480, 0x2201008204000900, 0x00010022000C6300, 0x0100304091040200,
    0x0050102100800041, 0xA004110682400021, 0x0000200102408813, 0x8804100020080501,
    0x00A2000508102082, 0x4805001814004281, 0x0202000100880402, 0x0080182104048042,
];

#[rustfmt::skip]
const BISHOP_MAGICS: [u64; 64] = [
    0x0488014118021080, 0x4010010A04004C80, 0x0004812202020100, 0x48820A02060041E4,
    0x0004050400001008, 0x0018282808000000, 0x0801211120200042, 0x5010210410210808,
    0x084804A0020A4211, 0x800005111A220200, 0x1084440112220801, 0x02801C10C2100001,
    0x1080420210280000, 0x000A42081D040210, 0x02020A0290A81840, 0x0601202088080901,
    0xC0C0085202082108, 0x0904C06004048220, 0x2008001018401020, 0x0004002202160010,
    0x0004202202010184, 0x1088080101111020, 0x0B20612082086000, 0x0202000147008800,
    0x4421440120042400, 0x002221019017121C, 0x2204480010008212, 0x0214040008010810,
    0x0855010002904002, 0x0061010052004101, 0x028801420D940400, 0x0004282085010110,
    0x1004501400382004, 0x0510822040892808, 0x8002004050040100, 0x0040E08020480200,
    0x0004040400081100, 0x0002008100020041, 0x4021022210888809, 0x90A8210024210080,
    0x0104C25040001002, 0x2804580434183020, 0xA0100C0404000200, 0x0000202019000800,
    0x0180C8110400C044, 0x0040100400200040, 0x8128901080840202, 0x0102140912000020,
    0x0010440420088080, 0x0062242404040000, 0x2002010088114200, 0x208088010409005A,
    0x0400802515040002, 0x0040440810010A08, 0x0222145009811020, 0x0B84B08C02408000,
    0x0400110108024010, 0x0020203402023000, 0x0000044048441000, 0x10005406E4C20881,
    0x2150200208103400, 0x2000002102020203, 0x2000084288082500, 0x004008410C028010,
];

#[inline(always)]
pub fn init() {
    let _ = TABLES.get_or_init(AttackTables::build);
}

#[inline(always)]
pub fn tables() -> &'static AttackTables {
    TABLES.get_or_init(AttackTables::build)
}

fn compute_knight_attacks(sq: Square) -> Bitboard {
    let b = sq.bit();
    let l1 = (b.0 & Bitboard::NOT_FILE_A.0) >> 1;
    let l2 = (b.0 & Bitboard::NOT_FILE_AB.0) >> 2;
    let r1 = (b.0 & Bitboard::NOT_FILE_H.0) << 1;
    let r2 = (b.0 & Bitboard::NOT_FILE_GH.0) << 2;
    let h1 = l1 | r1;
    let h2 = l2 | r2;
    Bitboard((h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8))
}

fn compute_king_attacks(sq: Square) -> Bitboard {
    let b = sq.bit();
    let mut attacks = b.east() | b.west();
    let wide = b | attacks;
    attacks |= wide.north() | wide.south();
    attacks
}

fn compute_pawn_attacks(color: Color, sq: Square) -> Bitboard {
    let b = sq.bit();
    match color {
        Color::White => b.north_east() | b.north_west(),
        Color::Black => b.south_east() | b.south_west(),
    }
}

pub fn rook_mask(sq: Square) -> Bitboard {
    let r = sq.rank() as i32;
    let f = sq.file() as i32;
    let mut mask = 0u64;

    for rr in (r + 1)..7 {
        mask |= 1u64 << ((rr << 3) | f);
    }
    for rr in 1..r {
        mask |= 1u64 << ((rr << 3) | f);
    }
    for ff in (f + 1)..7 {
        mask |= 1u64 << ((r << 3) | ff);
    }
    for ff in 1..f {
        mask |= 1u64 << ((r << 3) | ff);
    }

    Bitboard(mask)
}

pub fn bishop_mask(sq: Square) -> Bitboard {
    let r = sq.rank() as i32;
    let f = sq.file() as i32;
    let mut mask = 0u64;

    let dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    for (dr, df) in dirs {
        let mut rr = r + dr;
        let mut ff = f + df;
        while rr > 0 && rr < 7 && ff > 0 && ff < 7 {
            mask |= 1u64 << ((rr << 3) | ff);
            rr += dr;
            ff += df;
        }
    }

    Bitboard(mask)
}

pub fn rook_attacks_slow(sq: Square, occ: Bitboard) -> Bitboard {
    let r = sq.rank() as i32;
    let f = sq.file() as i32;
    let mut attacks = 0u64;

    let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    for (dr, df) in dirs {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let bit = 1u64 << ((rr << 3) | ff);
            attacks |= bit;
            if (occ.0 & bit) != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }

    Bitboard(attacks)
}

pub fn bishop_attacks_slow(sq: Square, occ: Bitboard) -> Bitboard {
    let r = sq.rank() as i32;
    let f = sq.file() as i32;
    let mut attacks = 0u64;

    let dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    for (dr, df) in dirs {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let bit = 1u64 << ((rr << 3) | ff);
            attacks |= bit;
            if (occ.0 & bit) != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }

    Bitboard(attacks)
}

fn init_magic_square(
    sq: Square,
    is_rook: bool,
    magic: u64,
    attack_storage: &mut Vec<Bitboard>,
) -> MagicEntry {
    let mask = if is_rook {
        rook_mask(sq).0
    } else {
        bishop_mask(sq).0
    };
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let num_subsets = 1usize << bits;
    let offset = attack_storage.len();
    attack_storage.resize(offset + num_subsets, Bitboard::EMPTY);

    let mut seen = vec![false; num_subsets];
    let mut sub = 0u64;
    loop {
        let attacks = if is_rook {
            rook_attacks_slow(sq, Bitboard(sub))
        } else {
            bishop_attacks_slow(sq, Bitboard(sub))
        };
        let magic_idx = (sub.wrapping_mul(magic) >> shift) as usize;
        if !seen[magic_idx] {
            seen[magic_idx] = true;
            attack_storage[offset + magic_idx] = attacks;
        } else {
            debug_assert_eq!(
                attack_storage[offset + magic_idx],
                attacks,
                "destructive magic collision at {sq}"
            );
        }
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }

    MagicEntry {
        mask,
        magic,
        shift,
        offset,
    }
}

impl AttackTables {
    fn build() -> AttackTables {
        let mut knight_attacks = [Bitboard::EMPTY; 64];
        let mut king_attacks = [Bitboard::EMPTY; 64];
        let mut pawn_attacks = [[Bitboard::EMPTY; 64]; 2];

        for i in 0..64 {
            let sq = Square(i as u8);
            knight_attacks[i] = compute_knight_attacks(sq);
            king_attacks[i] = compute_king_attacks(sq);
            pawn_attacks[Color::White.index()][i] = compute_pawn_attacks(Color::White, sq);
            pawn_attacks[Color::Black.index()][i] = compute_pawn_attacks(Color::Black, sq);
        }

        let dummy = MagicEntry {
            mask: 0,
            magic: 0,
            shift: 0,
            offset: 0,
        };
        let mut rook_magics = [dummy; 64];
        let mut rook_attacks = Vec::with_capacity(102_400);
        for i in 0..64 {
            rook_magics[i] =
                init_magic_square(Square(i as u8), true, ROOK_MAGICS[i], &mut rook_attacks);
        }

        let mut bishop_magics = [dummy; 64];
        let mut bishop_attacks = Vec::with_capacity(5_248);
        for i in 0..64 {
            bishop_magics[i] =
                init_magic_square(Square(i as u8), false, BISHOP_MAGICS[i], &mut bishop_attacks);
        }

        let mut between = [[Bitboard::EMPTY; 64]; 64];
        let mut line = [[Bitboard::EMPTY; 64]; 64];

        for s1_idx in 0..64 {
            let s1 = Square(s1_idx as u8);
            let r1_empty = rook_attacks_slow(s1, Bitboard::EMPTY);
            let b1_empty = bishop_attacks_slow(s1, Bitboard::EMPTY);

            for s2_idx in 0..64 {
                if s1_idx == s2_idx {
                    continue;
                }
                let s2 = Square(s2_idx as u8);
                if r1_empty.contains(s2) {
                    let r2_empty = rook_attacks_slow(s2, Bitboard::EMPTY);
                    line[s1_idx][s2_idx] = (r1_empty & r2_empty) | s1.bit() | s2.bit();
                    between[s1_idx][s2_idx] =
                        rook_attacks_slow(s1, s2.bit()) & rook_attacks_slow(s2, s1.bit());
                } else if b1_empty.contains(s2) {
                    let b2_empty = bishop_attacks_slow(s2, Bitboard::EMPTY);
                    line[s1_idx][s2_idx] = (b1_empty & b2_empty) | s1.bit() | s2.bit();
                    between[s1_idx][s2_idx] =
                        bishop_attacks_slow(s1, s2.bit()) & bishop_attacks_slow(s2, s1.bit());
                }
            }
        }

        AttackTables {
            knight_attacks,
            king_attacks,
            pawn_attacks,
            rook_magics,
            rook_attacks,
            bishop_magics,
            bishop_attacks,
            between,
            line,
        }
    }

    #[inline(always)]
    pub fn knight_attacks(&self, sq: Square) -> Bitboard {
        self.knight_attacks[sq.index()]
    }

    #[inline(always)]
    pub fn king_attacks(&self, sq: Square) -> Bitboard {
        self.king_attacks[sq.index()]
    }

    #[inline(always)]
    pub fn pawn_attacks(&self, color: Color, sq: Square) -> Bitboard {
        self.pawn_attacks[color.index()][sq.index()]
    }

    #[inline(always)]
    pub fn rook_attacks(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let entry = &self.rook_magics[sq.index()];
        let idx = ((occ.0 & entry.mask).wrapping_mul(entry.magic) >> entry.shift) as usize;
        self.rook_attacks[entry.offset + idx]
    }

    #[inline(always)]
    pub fn bishop_attacks(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let entry = &self.bishop_magics[sq.index()];
        let idx = ((occ.0 & entry.mask).wrapping_mul(entry.magic) >> entry.shift) as usize;
        self.bishop_attacks[entry.offset + idx]
    }

    #[inline(always)]
    pub fn queen_attacks(&self, sq: Square, occ: Bitboard) -> Bitboard {
        self.rook_attacks(sq, occ) | self.bishop_attacks(sq, occ)
    }

    #[inline(always)]
    pub fn between(&self, s1: Square, s2: Square) -> Bitboard {
        self.between[s1.index()][s2.index()]
    }

    #[inline(always)]
    pub fn line(&self, s1: Square, s2: Square) -> Bitboard {
        self.line[s1.index()][s2.index()]
    }
}
