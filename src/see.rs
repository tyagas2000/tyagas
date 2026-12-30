use crate::attacks::{self, AttackTables};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Color, Move, PieceType, Square};

/// Standard SEE piece values in centipawns.
pub const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

/// Returns a bitboard of all pieces (both colors) attacking `sq` under occupancy `occ`.
#[inline]
pub fn attackers_to(pos: &Position, sq: Square, occ: Bitboard, tables: &AttackTables) -> Bitboard {
    let w = Color::White.index();
    let b = Color::Black.index();

    let white_pawns = tables.pawn_attacks(Color::Black, sq) & pos.pieces[w][PieceType::Pawn.index()];
    let black_pawns = tables.pawn_attacks(Color::White, sq) & pos.pieces[b][PieceType::Pawn.index()];
    let knights = tables.knight_attacks(sq)
        & (pos.pieces[w][PieceType::Knight.index()] | pos.pieces[b][PieceType::Knight.index()]);
    let kings = tables.king_attacks(sq)
        & (pos.pieces[w][PieceType::King.index()] | pos.pieces[b][PieceType::King.index()]);

    let bishops_queens = pos.pieces[w][PieceType::Bishop.index()]
        | pos.pieces[b][PieceType::Bishop.index()]
        | pos.pieces[w][PieceType::Queen.index()]
        | pos.pieces[b][PieceType::Queen.index()];
    let rooks_queens = pos.pieces[w][PieceType::Rook.index()]
        | pos.pieces[b][PieceType::Rook.index()]
        | pos.pieces[w][PieceType::Queen.index()]
        | pos.pieces[b][PieceType::Queen.index()];

    let diag = tables.bishop_attacks(sq, occ) & bishops_queens;
    let ortho = tables.rook_attacks(sq, occ) & rooks_queens;

    white_pawns | black_pawns | knights | kings | diag | ortho
}

/// Returns the least valuable piece type and square belonging to `color` inside `attackers`.
#[inline]
fn pop_least_valuable_attacker(
    pos: &Position,
    attackers: Bitboard,
    color: Color,
) -> Option<(PieceType, Square)> {
    let ci = color.index();
    for pt_idx in 0..6 {
        let bb = attackers & pos.pieces[ci][pt_idx];
        if bb.is_not_empty() {
            return Some((PieceType::from_index(pt_idx), bb.lsb()));
        }
    }
    None
}

/// Static Exchange Evaluation (swap-off with x-ray battery discovery).
/// Returns `true` if executing `mv` achieves a net material gain `>= threshold`.
pub fn see(pos: &Position, mv: Move, threshold: i32) -> bool {
    if mv.is_castle() {
        return 0 >= threshold;
    }

    let from = mv.from();
    let to = mv.to();
    let Some(attacker_piece) = pos.mailbox[from.index()] else {
        return 0 >= threshold;
    };
    let attacker_pt = attacker_piece.piece_type();

    // Initial victim value (handling en passant and quiet moves).
    let mut gain = if mv.is_en_passant() {
        SEE_VALUES[PieceType::Pawn.index()]
    } else if let Some(victim) = pos.mailbox[to.index()] {
        SEE_VALUES[victim.piece_type().index()]
    } else {
        0
    };

    // Promotion bonus replaces pawn on target square with promoted piece.
    let mut last_piece_pt = attacker_pt;
    if let Some(promo_pt) = mv.promotion_piece() {
        gain += SEE_VALUES[promo_pt.index()] - SEE_VALUES[PieceType::Pawn.index()];
        last_piece_pt = promo_pt;
    }

    // Balance relative to threshold: positive means side-to-move is ahead of threshold.
    let mut swap = gain - threshold;
    if swap < 0 {
        return false;
    }

    // Even if the opponent recaptures our moved piece cleanly, do we still meet threshold?
    swap = SEE_VALUES[last_piece_pt.index()] - swap;
    if swap <= 0 {
        return true;
    }

    let tables = attacks::tables();
    let mut occ = pos.all_occupancy ^ from.bit();
    if mv.is_en_passant() {
        let ep_cap_sq = match pos.side_to_move {
            Color::White => Square(to.0 - 8),
            Color::Black => Square(to.0 + 8),
        };
        occ ^= ep_cap_sq.bit();
    }
    occ |= to.bit();

    let w = Color::White.index();
    let b = Color::Black.index();
    let bishops_queens = pos.pieces[w][PieceType::Bishop.index()]
        | pos.pieces[b][PieceType::Bishop.index()]
        | pos.pieces[w][PieceType::Queen.index()]
        | pos.pieces[b][PieceType::Queen.index()];
    let rooks_queens = pos.pieces[w][PieceType::Rook.index()]
        | pos.pieces[b][PieceType::Rook.index()]
        | pos.pieces[w][PieceType::Queen.index()]
        | pos.pieces[b][PieceType::Queen.index()];

    let mut attackers = attackers_to(pos, to, occ, tables) & occ;
    let mut stm = pos.side_to_move.flip();
    let mut res = 1; // 1 = original mover meets threshold, 0 = fails

    loop {
        let stm_attackers = attackers & pos.occupancy[stm.index()];
        if stm_attackers.is_empty() {
            break;
        }

        let Some((pt, sq)) = pop_least_valuable_attacker(pos, stm_attackers, stm) else {
            break;
        };

        res ^= 1;

        // King cannot recapture if the opponent still has any attacker on `to`.
        if pt == PieceType::King {
            let opp_attackers = attackers & pos.occupancy[stm.flip().index()];
            if opp_attackers.is_not_empty() {
                res ^= 1;
            }
            break;
        }

        let next_val = SEE_VALUES[pt.index()];
        swap = next_val - swap;
        if swap < res {
            break;
        }

        occ ^= sq.bit();

        // Uncover x-ray batteries behind the moved attacker.
        if matches!(pt, PieceType::Pawn | PieceType::Bishop | PieceType::Queen) {
            attackers |= tables.bishop_attacks(to, occ) & bishops_queens;
        }
        if matches!(pt, PieceType::Rook | PieceType::Queen) {
            attackers |= tables.rook_attacks(to, occ) & rooks_queens;
        }
        attackers &= occ;
        stm = stm.flip();
    }

    res != 0
}
