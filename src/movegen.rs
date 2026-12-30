use crate::attacks::{self, AttackTables};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{CastlingRights, Color, Move, MoveList, PieceType, Square};

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: Square, to: Square, is_capture: bool) {
    if is_capture {
        list.push(Move::new(from, to, Move::PROMO_CAP_QUEEN));
        list.push(Move::new(from, to, Move::PROMO_CAP_ROOK));
        list.push(Move::new(from, to, Move::PROMO_CAP_BISHOP));
        list.push(Move::new(from, to, Move::PROMO_CAP_KNIGHT));
    } else {
        list.push(Move::new(from, to, Move::PROMO_QUEEN));
        list.push(Move::new(from, to, Move::PROMO_ROOK));
        list.push(Move::new(from, to, Move::PROMO_BISHOP));
        list.push(Move::new(from, to, Move::PROMO_KNIGHT));
    }
}

#[inline(always)]
fn push_pawn_moves(
    list: &mut MoveList,
    mut targets: Bitboard,
    offset: i8,
    flags: u16,
    is_promo: bool,
    is_capture: bool,
) {
    while targets.is_not_empty() {
        let to = targets.pop_lsb();
        let from = Square((to.0 as i8 - offset) as u8);
        if is_promo {
            push_promotions(list, from, to, is_capture);
        } else {
            list.push(Move::new(from, to, flags));
        }
    }
}

#[inline(always)]
fn compute_pinned(
    pos: &Position,
    us: Color,
    them: Color,
    king_sq: Square,
    tables: &AttackTables,
) -> Bitboard {
    let us_occ = pos.occupancy[us.index()];
    let them_idx = them.index();
    let them_queens = pos.pieces[them_idx][PieceType::Queen.index()];
    let them_rq = pos.pieces[them_idx][PieceType::Rook.index()] | them_queens;
    let them_bq = pos.pieces[them_idx][PieceType::Bishop.index()] | them_queens;

    let mut snipers = (tables.rook_attacks(king_sq, Bitboard::EMPTY) & them_rq)
        | (tables.bishop_attacks(king_sq, Bitboard::EMPTY) & them_bq);
    let mut pinned = Bitboard::EMPTY;

    while snipers.is_not_empty() {
        let sniper_sq = snipers.pop_lsb();
        let blockers = tables.between(king_sq, sniper_sq) & pos.all_occupancy;
        if blockers.count() == 1 && (blockers & us_occ).is_not_empty() {
            pinned |= blockers;
        }
    }

    pinned
}

#[inline(always)]
fn is_ep_legal(
    pos: &Position,
    us: Color,
    them: Color,
    king_sq: Square,
    from: Square,
    ep_sq: Square,
    tables: &AttackTables,
) -> bool {
    let cap_sq = if us == Color::White {
        Square(ep_sq.0 - 8)
    } else {
        Square(ep_sq.0 + 8)
    };
    let occ_after = (pos.all_occupancy ^ from.bit() ^ cap_sq.bit()) | ep_sq.bit();
    let them_idx = them.index();

    let them_pawns = pos.pieces[them_idx][PieceType::Pawn.index()] ^ cap_sq.bit();
    if (tables.pawn_attacks(us, king_sq) & them_pawns).is_not_empty() {
        return false;
    }
    if (tables.knight_attacks(king_sq) & pos.pieces[them_idx][PieceType::Knight.index()])
        .is_not_empty()
    {
        return false;
    }
    let them_queens = pos.pieces[them_idx][PieceType::Queen.index()];
    let them_rq = pos.pieces[them_idx][PieceType::Rook.index()] | them_queens;
    if (tables.rook_attacks(king_sq, occ_after) & them_rq).is_not_empty() {
        return false;
    }
    let them_bq = pos.pieces[them_idx][PieceType::Bishop.index()] | them_queens;
    if (tables.bishop_attacks(king_sq, occ_after) & them_bq).is_not_empty() {
        return false;
    }
    true
}

#[inline(always)]
fn generate_pawns<const NOISY_ONLY: bool>(
    pos: &Position,
    list: &mut MoveList,
    us: Color,
    them: Color,
    king_sq: Square,
    pinned: Bitboard,
    check_mask: Bitboard,
    tables: &AttackTables,
) {
    let pawns = pos.pieces[us.index()][PieceType::Pawn.index()];
    let unpinned = pawns & !pinned;
    let mut pinned_pawns = pawns & pinned;
    let empty = !pos.all_occupancy;
    let them_occ = pos.occupancy[them.index()];

    if us == Color::White {
        let non_promo = unpinned & !Bitboard::RANK_7;
        let promo = unpinned & Bitboard::RANK_7;

        if !NOISY_ONLY {
            // Quiet single pushes
            let single_push = non_promo.north() & empty;
            push_pawn_moves(list, single_push & check_mask, 8, Move::QUIET, false, false);

            // Double pushes (from rank 2 -> rank 3 empty -> rank 4 empty)
            let double_push = ((non_promo & Bitboard::RANK_2).north() & empty).north() & empty;
            push_pawn_moves(
                list,
                double_push & check_mask,
                16,
                Move::DOUBLE_PAWN_PUSH,
                false,
                false,
            );
        }

        // Captures (non-promoting)
        let cap_right = non_promo.north_east() & them_occ & check_mask;
        let cap_left = non_promo.north_west() & them_occ & check_mask;
        push_pawn_moves(list, cap_right, 9, Move::CAPTURE, false, true);
        push_pawn_moves(list, cap_left, 7, Move::CAPTURE, false, true);

        // Promotions (unpinned)
        if promo.is_not_empty() {
            let p_push = promo.north() & empty & check_mask;
            let p_cap_r = promo.north_east() & them_occ & check_mask;
            let p_cap_l = promo.north_west() & them_occ & check_mask;
            push_pawn_moves(list, p_push, 8, Move::QUIET, true, false);
            push_pawn_moves(list, p_cap_r, 9, Move::CAPTURE, true, true);
            push_pawn_moves(list, p_cap_l, 7, Move::CAPTURE, true, true);
        }

        // Pinned pawns (restricted to line through king)
        while pinned_pawns.is_not_empty() {
            let from = pinned_pawns.pop_lsb();
            let valid = tables.line(king_sq, from) & check_mask;
            let from_bb = from.bit();
            let is_promo = from.rank() == 6;

            if !NOISY_ONLY || is_promo {
                let one = from_bb.north() & empty;
                if (one & valid).is_not_empty() {
                    let to = one.lsb();
                    if is_promo {
                        push_promotions(list, from, to, false);
                    } else {
                        list.push(Move::new(from, to, Move::QUIET));
                    }
                }
                if !NOISY_ONLY && from.rank() == 1 && one.is_not_empty() {
                    let two = one.north() & empty & valid;
                    if two.is_not_empty() {
                        list.push(Move::new(from, two.lsb(), Move::DOUBLE_PAWN_PUSH));
                    }
                }
            }
            let mut caps = tables.pawn_attacks(Color::White, from) & them_occ & valid;
            while caps.is_not_empty() {
                let to = caps.pop_lsb();
                if is_promo {
                    push_promotions(list, from, to, true);
                } else {
                    list.push(Move::new(from, to, Move::CAPTURE));
                }
            }
        }
    } else {
        let non_promo = unpinned & !Bitboard::RANK_2;
        let promo = unpinned & Bitboard::RANK_2;

        if !NOISY_ONLY {
            // Quiet single pushes
            let single_push = non_promo.south() & empty;
            push_pawn_moves(
                list,
                single_push & check_mask,
                -8,
                Move::QUIET,
                false,
                false,
            );

            // Double pushes (from rank 7 -> rank 6 empty -> rank 5 empty)
            let double_push = ((non_promo & Bitboard::RANK_7).south() & empty).south() & empty;
            push_pawn_moves(
                list,
                double_push & check_mask,
                -16,
                Move::DOUBLE_PAWN_PUSH,
                false,
                false,
            );
        }

        // Captures (non-promoting)
        let cap_right = non_promo.south_east() & them_occ & check_mask;
        let cap_left = non_promo.south_west() & them_occ & check_mask;
        push_pawn_moves(list, cap_right, -7, Move::CAPTURE, false, true);
        push_pawn_moves(list, cap_left, -9, Move::CAPTURE, false, true);

        // Promotions (unpinned)
        if promo.is_not_empty() {
            let p_push = promo.south() & empty & check_mask;
            let p_cap_r = promo.south_east() & them_occ & check_mask;
            let p_cap_l = promo.south_west() & them_occ & check_mask;
            push_pawn_moves(list, p_push, -8, Move::QUIET, true, false);
            push_pawn_moves(list, p_cap_r, -7, Move::CAPTURE, true, true);
            push_pawn_moves(list, p_cap_l, -9, Move::CAPTURE, true, true);
        }

        // Pinned pawns (restricted to line through king)
        while pinned_pawns.is_not_empty() {
            let from = pinned_pawns.pop_lsb();
            let valid = tables.line(king_sq, from) & check_mask;
            let from_bb = from.bit();
            let is_promo = from.rank() == 1;

            if !NOISY_ONLY || is_promo {
                let one = from_bb.south() & empty;
                if (one & valid).is_not_empty() {
                    let to = one.lsb();
                    if is_promo {
                        push_promotions(list, from, to, false);
                    } else {
                        list.push(Move::new(from, to, Move::QUIET));
                    }
                }
                if !NOISY_ONLY && from.rank() == 6 && one.is_not_empty() {
                    let two = one.south() & empty & valid;
                    if two.is_not_empty() {
                        list.push(Move::new(from, two.lsb(), Move::DOUBLE_PAWN_PUSH));
                    }
                }
            }
            let mut caps = tables.pawn_attacks(Color::Black, from) & them_occ & valid;
            while caps.is_not_empty() {
                let to = caps.pop_lsb();
                if is_promo {
                    push_promotions(list, from, to, true);
                } else {
                    list.push(Move::new(from, to, Move::CAPTURE));
                }
            }
        }
    }

    // En passant captures
    if let Some(ep_sq) = pos.ep_square {
        let mut candidates = tables.pawn_attacks(them, ep_sq) & pawns;
        while candidates.is_not_empty() {
            let from = candidates.pop_lsb();
            if is_ep_legal(pos, us, them, king_sq, from, ep_sq, tables) {
                list.push(Move::new(from, ep_sq, Move::EN_PASSANT));
            }
        }
    }
}

#[inline(always)]
fn push_piece_moves<const NOISY_ONLY: bool>(
    list: &mut MoveList,
    from: Square,
    targets: Bitboard,
    them_occ: Bitboard,
) {
    let mut captures = targets & them_occ;
    while captures.is_not_empty() {
        let to = captures.pop_lsb();
        list.push(Move::new(from, to, Move::CAPTURE));
    }
    if !NOISY_ONLY {
        let mut quiets = targets & !them_occ;
        while quiets.is_not_empty() {
            let to = quiets.pop_lsb();
            list.push(Move::new(from, to, Move::QUIET));
        }
    }
}

#[inline(always)]
fn generate_castling(pos: &Position, list: &mut MoveList, us: Color, tables: &AttackTables) {
    let occ = pos.all_occupancy;
    if us == Color::White {
        if pos.castling.has(CastlingRights::WHITE_KINGSIDE) {
            let between = Square::F1.bit() | Square::G1.bit();
            if (occ & between).is_empty()
                && !pos.is_square_attacked(Square::F1, Color::Black, tables)
                && !pos.is_square_attacked(Square::G1, Color::Black, tables)
            {
                list.push(Move::new(Square::E1, Square::G1, Move::KING_CASTLE));
            }
        }
        if pos.castling.has(CastlingRights::WHITE_QUEENSIDE) {
            let between = Square::B1.bit() | Square::C1.bit() | Square::D1.bit();
            if (occ & between).is_empty()
                && !pos.is_square_attacked(Square::D1, Color::Black, tables)
                && !pos.is_square_attacked(Square::C1, Color::Black, tables)
            {
                list.push(Move::new(Square::E1, Square::C1, Move::QUEEN_CASTLE));
            }
        }
    } else {
        if pos.castling.has(CastlingRights::BLACK_KINGSIDE) {
            let between = Square::F8.bit() | Square::G8.bit();
            if (occ & between).is_empty()
                && !pos.is_square_attacked(Square::F8, Color::White, tables)
                && !pos.is_square_attacked(Square::G8, Color::White, tables)
            {
                list.push(Move::new(Square::E8, Square::G8, Move::KING_CASTLE));
            }
        }
        if pos.castling.has(CastlingRights::BLACK_QUEENSIDE) {
            let between = Square::B8.bit() | Square::C8.bit() | Square::D8.bit();
            if (occ & between).is_empty()
                && !pos.is_square_attacked(Square::D8, Color::White, tables)
                && !pos.is_square_attacked(Square::C8, Color::White, tables)
            {
                list.push(Move::new(Square::E8, Square::C8, Move::QUEEN_CASTLE));
            }
        }
    }
}

#[inline(always)]
fn generate_moves<const NOISY_ONLY: bool>(pos: &Position, list: &mut MoveList) {
    let tables = attacks::tables();
    let us = pos.side_to_move;
    let them = us.flip();
    let us_idx = us.index();
    let us_occ = pos.occupancy[us_idx];
    let them_occ = pos.occupancy[them.index()];
    let king_sq = pos.king_square(us);

    let checkers = pos.attackers_to(king_sq, them, pos.all_occupancy, tables);

    // King moves: exclude king from occupancy so it cannot step back along a checking ray.
    let occ_no_king = pos.all_occupancy ^ king_sq.bit();
    let king_mask = if NOISY_ONLY { them_occ } else { !us_occ };
    let mut king_targets = tables.king_attacks(king_sq) & king_mask;
    while king_targets.is_not_empty() {
        let to = king_targets.pop_lsb();
        if !pos.is_square_attacked_with_occ(to, them, occ_no_king, tables) {
            let flag = if them_occ.contains(to) {
                Move::CAPTURE
            } else {
                Move::QUIET
            };
            list.push(Move::new(king_sq, to, flag));
        }
    }

    // In double check, only king moves are legal.
    let num_checkers = checkers.count();
    if num_checkers >= 2 {
        return;
    }

    let check_mask = if num_checkers == 0 {
        Bitboard::FULL
    } else {
        let checker_sq = checkers.lsb();
        tables.between(king_sq, checker_sq) | checker_sq.bit()
    };

    if !NOISY_ONLY && num_checkers == 0 {
        generate_castling(pos, list, us, tables);
    }

    let pinned = compute_pinned(pos, us, them, king_sq, tables);

    generate_pawns::<NOISY_ONLY>(pos, list, us, them, king_sq, pinned, check_mask, tables);

    let valid_base = if NOISY_ONLY {
        them_occ & check_mask
    } else {
        !us_occ & check_mask
    };

    // Knights (pinned knights can never move legally)
    let mut knights = pos.pieces[us_idx][PieceType::Knight.index()] & !pinned;
    while knights.is_not_empty() {
        let from = knights.pop_lsb();
        let targets = tables.knight_attacks(from) & valid_base;
        push_piece_moves::<NOISY_ONLY>(list, from, targets, them_occ);
    }

    // Bishops
    let queens = pos.pieces[us_idx][PieceType::Queen.index()];
    let mut bishops = pos.pieces[us_idx][PieceType::Bishop.index()];
    while bishops.is_not_empty() {
        let from = bishops.pop_lsb();
        let mut mask = valid_base;
        if pinned.contains(from) {
            mask &= tables.line(king_sq, from);
        }
        let targets = tables.bishop_attacks(from, pos.all_occupancy) & mask;
        push_piece_moves::<NOISY_ONLY>(list, from, targets, them_occ);
    }

    // Rooks
    let mut rooks = pos.pieces[us_idx][PieceType::Rook.index()];
    while rooks.is_not_empty() {
        let from = rooks.pop_lsb();
        let mut mask = valid_base;
        if pinned.contains(from) {
            mask &= tables.line(king_sq, from);
        }
        let targets = tables.rook_attacks(from, pos.all_occupancy) & mask;
        push_piece_moves::<NOISY_ONLY>(list, from, targets, them_occ);
    }

    // Queens
    let mut q = queens;
    while q.is_not_empty() {
        let from = q.pop_lsb();
        let mut mask = valid_base;
        if pinned.contains(from) {
            mask &= tables.line(king_sq, from);
        }
        let targets = tables.queen_attacks(from, pos.all_occupancy) & mask;
        push_piece_moves::<NOISY_ONLY>(list, from, targets, them_occ);
    }
}

/// Generates all strictly legal moves for the current side to move.
pub fn generate_legal_moves(pos: &Position, list: &mut MoveList) {
    generate_moves::<false>(pos, list);
}

/// Generates all strictly legal noisy moves (captures, en passant, and all promotions).
pub fn generate_noisy_moves(pos: &Position, list: &mut MoveList) {
    generate_moves::<true>(pos, list);
}

/// Parses a UCI coordinate move string (e.g. `"e2e4"`, `"e7e8q"`) against the legal moves
/// of the given position.
pub fn parse_uci_move(pos: &Position, uci: &str) -> Option<Move> {
    let mut list = MoveList::new();
    generate_legal_moves(pos, &mut list);
    list.as_slice().iter().copied().find(|m| m.to_uci() == uci)
}
