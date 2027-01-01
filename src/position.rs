use crate::attacks::AttackTables;
use crate::bitboard::Bitboard;
use crate::types::{CastlingRights, Color, Move, Piece, PieceType, Square, CASTLING_MASK};
use crate::zobrist::ZOBRIST;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[inline(always)]
fn is_minor_corr_piece(pt: PieceType) -> bool {
    matches!(pt, PieceType::Knight | PieceType::Bishop | PieceType::King)
}

#[derive(Copy, Clone, Debug)]
pub struct UndoState {
    pub captured: Option<PieceType>,
    pub castling: CastlingRights,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u16,
    pub hash: u64,
    pub pawn_key: u64,
    pub non_pawn_key: [u64; 2],
    pub minor_key: u64,
}

#[derive(Copy, Clone, Debug)]
pub struct NullUndoState {
    pub ep_square: Option<Square>,
    pub hash: u64,
}

#[derive(Clone, Debug)]
pub struct Position {
    pub pieces: [[Bitboard; 6]; 2],
    pub occupancy: [Bitboard; 2],
    pub all_occupancy: Bitboard,
    pub mailbox: [Option<Piece>; 64],
    pub side_to_move: Color,
    pub castling: CastlingRights,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub hash: u64,
    pub pawn_key: u64,
    pub non_pawn_key: [u64; 2],
    pub minor_key: u64,
}

impl Position {
    pub fn empty() -> Position {
        Position {
            pieces: [[Bitboard::EMPTY; 6]; 2],
            occupancy: [Bitboard::EMPTY; 2],
            all_occupancy: Bitboard::EMPTY,
            mailbox: [None; 64],
            side_to_move: Color::White,
            castling: CastlingRights::NONE,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
            pawn_key: 0,
            non_pawn_key: [0; 2],
            minor_key: 0,
        }
    }

    pub fn startpos() -> Position {
        Position::from_fen(STARTPOS_FEN).expect("valid startpos FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 || parts.len() > 6 {
            return Err(format!("invalid FEN field count: {}", parts.len()));
        }

        let mut pos = Position::empty();

        // 1. Piece placement
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("expected 8 ranks in FEN, got {}", ranks.len()));
        }

        for (i, rank_str) in ranks.iter().enumerate() {
            let rank = (7 - i) as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    if digit == 0 || file + (digit as u8) > 8 {
                        return Err(format!("invalid digit '{ch}' in rank '{rank_str}'"));
                    }
                    file += digit as u8;
                } else if let Some(piece) = Piece::from_char(ch) {
                    if file >= 8 {
                        return Err(format!("rank overflow in '{rank_str}'"));
                    }
                    let sq = Square::new(file, rank);
                    pos.put_piece(piece, sq);
                    file += 1;
                } else {
                    return Err(format!("invalid piece character '{ch}' in FEN"));
                }
            }
            if file != 8 {
                return Err(format!("rank '{rank_str}' has {file} squares instead of 8"));
            }
        }

        // Validate kings exist
        for color in Color::ALL {
            let king_count = pos.pieces[color.index()][PieceType::King.index()].count();
            if king_count != 1 {
                return Err(format!(
                    "expected 1 king for {:?}, found {}",
                    color, king_count
                ));
            }
        }

        // 2. Side to move
        pos.side_to_move = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("invalid side to move '{other}'")),
        };

        // 3. Castling rights
        let mut rights = 0u8;
        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => rights |= CastlingRights::WHITE_KINGSIDE,
                    'Q' => rights |= CastlingRights::WHITE_QUEENSIDE,
                    'k' => rights |= CastlingRights::BLACK_KINGSIDE,
                    'q' => rights |= CastlingRights::BLACK_QUEENSIDE,
                    other => return Err(format!("invalid castling right '{other}'")),
                }
            }
        }
        pos.castling = CastlingRights(rights);

        // 4. En passant square
        pos.ep_square = if parts[3] == "-" {
            None
        } else {
            let sq = Square::from_algebraic(parts[3])
                .ok_or_else(|| format!("invalid en passant square '{}'", parts[3]))?;
            if sq.rank() != 2 && sq.rank() != 5 {
                return Err(format!("invalid en passant rank for square '{sq}'"));
            }
            Some(sq)
        };

        // 5. Halfmove clock (optional)
        if parts.len() >= 5 {
            pos.halfmove_clock = parts[4]
                .parse::<u16>()
                .map_err(|_| format!("invalid halfmove clock '{}'", parts[4]))?;
        }

        // 6. Fullmove number (optional)
        if parts.len() >= 6 {
            pos.fullmove_number = parts[5]
                .parse::<u16>()
                .map_err(|_| format!("invalid fullmove number '{}'", parts[5]))?;
            if pos.fullmove_number == 0 {
                return Err("fullmove number must be >= 1".to_string());
            }
        }

        pos.hash = pos.compute_hash();
        pos.pawn_key = pos.compute_pawn_key();
        pos.non_pawn_key = pos.compute_non_pawn_keys();
        pos.minor_key = pos.compute_minor_key();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(96);

        for i in 0..8 {
            let rank = (7 - i) as u8;
            let mut empty_run = 0u8;
            for file in 0..8u8 {
                let sq = Square::new(file, rank);
                if let Some(piece) = self.mailbox[sq.index()] {
                    if empty_run > 0 {
                        s.push((b'0' + empty_run) as char);
                        empty_run = 0;
                    }
                    s.push(piece.to_char());
                } else {
                    empty_run += 1;
                }
            }
            if empty_run > 0 {
                s.push((b'0' + empty_run) as char);
            }
            if i < 7 {
                s.push('/');
            }
        }

        s.push(' ');
        s.push(match self.side_to_move {
            Color::White => 'w',
            Color::Black => 'b',
        });

        s.push(' ');
        if self.castling.0 == 0 {
            s.push('-');
        } else {
            if self.castling.has(CastlingRights::WHITE_KINGSIDE) {
                s.push('K');
            }
            if self.castling.has(CastlingRights::WHITE_QUEENSIDE) {
                s.push('Q');
            }
            if self.castling.has(CastlingRights::BLACK_KINGSIDE) {
                s.push('k');
            }
            if self.castling.has(CastlingRights::BLACK_QUEENSIDE) {
                s.push('q');
            }
        }

        s.push(' ');
        if let Some(ep) = self.ep_square {
            s.push_str(&ep.to_string());
        } else {
            s.push('-');
        }

        s.push(' ');
        s.push_str(&self.halfmove_clock.to_string());
        s.push(' ');
        s.push_str(&self.fullmove_number.to_string());
        s
    }

    #[inline(always)]
    fn put_piece(&mut self, piece: Piece, sq: Square) {
        let bit = sq.bit();
        let c = piece.color().index();
        let pt = piece.piece_type().index();
        self.pieces[c][pt] |= bit;
        self.occupancy[c] |= bit;
        self.all_occupancy |= bit;
        self.mailbox[sq.index()] = Some(piece);
    }

    #[inline(always)]
    fn remove_piece(&mut self, piece: Piece, sq: Square) {
        let bit = sq.bit();
        let c = piece.color().index();
        let pt = piece.piece_type().index();
        self.pieces[c][pt] ^= bit;
        self.occupancy[c] ^= bit;
        self.all_occupancy ^= bit;
        self.mailbox[sq.index()] = None;
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for c in 0..2 {
            for pt in 0..6 {
                let mut bb = self.pieces[c][pt];
                while bb.is_not_empty() {
                    let sq = bb.pop_lsb();
                    h ^= ZOBRIST.piece_keys[c][pt][sq.index()];
                }
            }
        }
        h ^= ZOBRIST.castling_keys[self.castling.index()];
        if let Some(ep) = self.ep_square {
            h ^= ZOBRIST.ep_file_keys[ep.file() as usize];
        }
        if self.side_to_move == Color::Black {
            h ^= ZOBRIST.side_key;
        }
        h
    }

    pub fn compute_pawn_key(&self) -> u64 {
        let mut pk = 0u64;
        for c in 0..2 {
            let mut bb = self.pieces[c][PieceType::Pawn.index()];
            while bb.is_not_empty() {
                let sq = bb.pop_lsb();
                pk ^= ZOBRIST.piece_keys[c][PieceType::Pawn.index()][sq.index()];
            }
        }
        pk
    }

    pub fn compute_non_pawn_keys(&self) -> [u64; 2] {
        let mut npk = [0u64; 2];
        for c in 0..2 {
            for pt in 1..6 {
                let mut bb = self.pieces[c][pt];
                while bb.is_not_empty() {
                    let sq = bb.pop_lsb();
                    npk[c] ^= ZOBRIST.piece_keys[c][pt][sq.index()];
                }
            }
        }
        npk
    }

    pub fn compute_minor_key(&self) -> u64 {
        let mut mk = 0u64;
        for c in 0..2 {
            for pt in [PieceType::Knight, PieceType::Bishop, PieceType::King] {
                let mut bb = self.pieces[c][pt.index()];
                while bb.is_not_empty() {
                    let sq = bb.pop_lsb();
                    mk ^= ZOBRIST.piece_keys[c][pt.index()][sq.index()];
                }
            }
        }
        mk
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces[color.index()][PieceType::King.index()].lsb()
    }

    #[inline(always)]
    pub fn make_move(&mut self, m: Move) -> UndoState {
        let us = self.side_to_move;
        let them = us.flip();
        let us_idx = us.index();
        let them_idx = them.index();

        let from = m.from();
        let to = m.to();
        let flags = m.flags();

        let moved_piece = self.mailbox[from.index()].expect("piece on source square");
        let moved_pt = moved_piece.piece_type();

        let mut captured = None;
        if flags == Move::EN_PASSANT {
            captured = Some(PieceType::Pawn);
        } else if m.is_capture() {
            let cap_piece = self.mailbox[to.index()].expect("captured piece on target square");
            captured = Some(cap_piece.piece_type());
        }

        let undo = UndoState {
            captured,
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
            pawn_key: self.pawn_key,
            non_pawn_key: self.non_pawn_key,
            minor_key: self.minor_key,
        };

        let mut h = self.hash;
        let mut pk = self.pawn_key;
        let mut npk = self.non_pawn_key;
        let mut mk = self.minor_key;

        // Clear old ep hash
        if let Some(old_ep) = self.ep_square {
            h ^= ZOBRIST.ep_file_keys[old_ep.file() as usize];
            self.ep_square = None;
        }

        // Remove moved piece from `from`
        self.remove_piece(moved_piece, from);
        let moved_key_delta = ZOBRIST.piece_keys[us_idx][moved_pt.index()][from.index()];
        h ^= moved_key_delta;
        if moved_pt == PieceType::Pawn {
            pk ^= moved_key_delta;
        } else {
            npk[us_idx] ^= moved_key_delta;
            if is_minor_corr_piece(moved_pt) {
                mk ^= moved_key_delta;
            }
        }

        // Remove captured piece
        if flags == Move::EN_PASSANT {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            let cap_piece = Piece::new(them, PieceType::Pawn);
            self.remove_piece(cap_piece, cap_sq);
            let pawn_key_delta = ZOBRIST.piece_keys[them_idx][PieceType::Pawn.index()][cap_sq.index()];
            h ^= pawn_key_delta;
            pk ^= pawn_key_delta;
        } else if let Some(cap_pt) = captured {
            let cap_piece = Piece::new(them, cap_pt);
            self.remove_piece(cap_piece, to);
            let cap_key_delta = ZOBRIST.piece_keys[them_idx][cap_pt.index()][to.index()];
            h ^= cap_key_delta;
            if cap_pt == PieceType::Pawn {
                pk ^= cap_key_delta;
            } else {
                npk[them_idx] ^= cap_key_delta;
                if is_minor_corr_piece(cap_pt) {
                    mk ^= cap_key_delta;
                }
            }
        }

        // Place moved (or promoted) piece on `to`
        let placed_pt = m.promotion_piece().unwrap_or(moved_pt);
        let placed_piece = Piece::new(us, placed_pt);
        self.put_piece(placed_piece, to);
        let placed_key_delta = ZOBRIST.piece_keys[us_idx][placed_pt.index()][to.index()];
        h ^= placed_key_delta;
        if placed_pt == PieceType::Pawn {
            pk ^= placed_key_delta;
        } else {
            npk[us_idx] ^= placed_key_delta;
            if is_minor_corr_piece(placed_pt) {
                mk ^= placed_key_delta;
            }
        }

        // Handle special moves
        match flags {
            Move::DOUBLE_PAWN_PUSH => {
                let ep_sq = if us == Color::White {
                    Square(from.0 + 8)
                } else {
                    Square(from.0 - 8)
                };
                self.ep_square = Some(ep_sq);
                h ^= ZOBRIST.ep_file_keys[ep_sq.file() as usize];
            }
            Move::KING_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                let rook = Piece::new(us, PieceType::Rook);
                self.remove_piece(rook, rook_from);
                self.put_piece(rook, rook_to);
                let rook_delta = ZOBRIST.piece_keys[us_idx][PieceType::Rook.index()][rook_from.index()]
                    ^ ZOBRIST.piece_keys[us_idx][PieceType::Rook.index()][rook_to.index()];
                h ^= rook_delta;
                npk[us_idx] ^= rook_delta;
            }
            Move::QUEEN_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                let rook = Piece::new(us, PieceType::Rook);
                self.remove_piece(rook, rook_from);
                self.put_piece(rook, rook_to);
                let rook_delta = ZOBRIST.piece_keys[us_idx][PieceType::Rook.index()][rook_from.index()]
                    ^ ZOBRIST.piece_keys[us_idx][PieceType::Rook.index()][rook_to.index()];
                h ^= rook_delta;
                npk[us_idx] ^= rook_delta;
            }
            _ => {}
        }

        // Update castling rights
        let new_rights = CastlingRights(
            self.castling.0 & CASTLING_MASK[from.index()] & CASTLING_MASK[to.index()],
        );
        if new_rights != self.castling {
            h ^= ZOBRIST.castling_keys[self.castling.index()];
            h ^= ZOBRIST.castling_keys[new_rights.index()];
            self.castling = new_rights;
        }

        // Update clocks
        if moved_pt == PieceType::Pawn || captured.is_some() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
        if us == Color::Black {
            self.fullmove_number += 1;
        }

        // Switch side to move
        self.side_to_move = them;
        h ^= ZOBRIST.side_key;
        self.hash = h;
        self.pawn_key = pk;
        self.non_pawn_key = npk;
        self.minor_key = mk;

        undo
    }

    #[inline(always)]
    pub fn unmake_move(&mut self, m: Move, undo: UndoState) {
        let them = self.side_to_move;
        let us = them.flip();
        self.side_to_move = us;

        let from = m.from();
        let to = m.to();
        let flags = m.flags();

        if us == Color::Black {
            self.fullmove_number -= 1;
        }

        // Remove moved (or promoted) piece from `to`
        let placed_piece = self.mailbox[to.index()].expect("piece on target square");
        self.remove_piece(placed_piece, to);

        // Restore original piece on `from`
        let orig_pt = if m.is_promotion() {
            PieceType::Pawn
        } else {
            placed_piece.piece_type()
        };
        self.put_piece(Piece::new(us, orig_pt), from);

        // Restore captured piece
        if flags == Move::EN_PASSANT {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            self.put_piece(Piece::new(them, PieceType::Pawn), cap_sq);
        } else if let Some(cap_pt) = undo.captured {
            self.put_piece(Piece::new(them, cap_pt), to);
        }

        // Undo castling rook movement
        match flags {
            Move::KING_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                let rook = Piece::new(us, PieceType::Rook);
                self.remove_piece(rook, rook_to);
                self.put_piece(rook, rook_from);
            }
            Move::QUEEN_CASTLE => {
                let (rook_from, rook_to) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                let rook = Piece::new(us, PieceType::Rook);
                self.remove_piece(rook, rook_to);
                self.put_piece(rook, rook_from);
            }
            _ => {}
        }

        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
        self.pawn_key = undo.pawn_key;
        self.non_pawn_key = undo.non_pawn_key;
        self.minor_key = undo.minor_key;
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = color.index();
        (self.pieces[c][PieceType::Knight.index()]
            | self.pieces[c][PieceType::Bishop.index()]
            | self.pieces[c][PieceType::Rook.index()]
            | self.pieces[c][PieceType::Queen.index()])
        .is_not_empty()
    }

    #[inline(always)]
    pub fn make_null_move(&mut self) -> NullUndoState {
        let undo = NullUndoState {
            ep_square: self.ep_square,
            hash: self.hash,
        };
        let mut h = self.hash;
        if let Some(old_ep) = self.ep_square {
            h ^= ZOBRIST.ep_file_keys[old_ep.file() as usize];
            self.ep_square = None;
        }
        self.side_to_move = self.side_to_move.flip();
        h ^= ZOBRIST.side_key;
        self.hash = h;
        undo
    }

    #[inline(always)]
    pub fn unmake_null_move(&mut self, undo: NullUndoState) {
        self.side_to_move = self.side_to_move.flip();
        self.ep_square = undo.ep_square;
        self.hash = undo.hash;
    }

    #[inline(always)]
    pub fn is_square_attacked_with_occ(
        &self,
        sq: Square,
        by_color: Color,
        occ: Bitboard,
        tables: &AttackTables,
    ) -> bool {
        let c = by_color.index();
        let opp_pawns = self.pieces[c][PieceType::Pawn.index()];
        if (tables.pawn_attacks(by_color.flip(), sq) & opp_pawns).is_not_empty() {
            return true;
        }
        if (tables.knight_attacks(sq) & self.pieces[c][PieceType::Knight.index()]).is_not_empty() {
            return true;
        }
        if (tables.king_attacks(sq) & self.pieces[c][PieceType::King.index()]).is_not_empty() {
            return true;
        }
        let queens = self.pieces[c][PieceType::Queen.index()];
        let rooks_queens = self.pieces[c][PieceType::Rook.index()] | queens;
        if (tables.rook_attacks(sq, occ) & rooks_queens).is_not_empty() {
            return true;
        }
        let bishops_queens = self.pieces[c][PieceType::Bishop.index()] | queens;
        if (tables.bishop_attacks(sq, occ) & bishops_queens).is_not_empty() {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: Square, by_color: Color, tables: &AttackTables) -> bool {
        self.is_square_attacked_with_occ(sq, by_color, self.all_occupancy, tables)
    }

    #[inline(always)]
    pub fn attackers_to(
        &self,
        sq: Square,
        by_color: Color,
        occ: Bitboard,
        tables: &AttackTables,
    ) -> Bitboard {
        let c = by_color.index();
        let queens = self.pieces[c][PieceType::Queen.index()];
        (tables.pawn_attacks(by_color.flip(), sq) & self.pieces[c][PieceType::Pawn.index()])
            | (tables.knight_attacks(sq) & self.pieces[c][PieceType::Knight.index()])
            | (tables.king_attacks(sq) & self.pieces[c][PieceType::King.index()])
            | (tables.rook_attacks(sq, occ) & (self.pieces[c][PieceType::Rook.index()] | queens))
            | (tables.bishop_attacks(sq, occ)
                & (self.pieces[c][PieceType::Bishop.index()] | queens))
    }

    #[inline(always)]
    pub fn in_check(&self, tables: &AttackTables) -> bool {
        let king_sq = self.king_square(self.side_to_move);
        self.is_square_attacked(king_sq, self.side_to_move.flip(), tables)
    }

    /// Validates internal board invariants (occupancies, mailbox, king counts, Zobrist hash).
    pub fn validate_state(&self) -> Result<(), String> {
        let mut calc_all = Bitboard::EMPTY;
        for c in Color::ALL {
            let mut calc_occ = Bitboard::EMPTY;
            for pt in PieceType::ALL {
                let bb = self.pieces[c.index()][pt.index()];
                if (calc_occ & bb).is_not_empty() {
                    return Err(format!("overlapping bitboards for color {c:?}, piece {pt:?}"));
                }
                calc_occ |= bb;

                let mut tmp = bb;
                while tmp.is_not_empty() {
                    let sq = tmp.pop_lsb();
                    let expected = Some(Piece::new(c, pt));
                    if self.mailbox[sq.index()] != expected {
                        return Err(format!(
                            "mailbox mismatch at {sq}: expected {expected:?}, got {:?}",
                            self.mailbox[sq.index()]
                        ));
                    }
                }
            }
            if calc_occ != self.occupancy[c.index()] {
                return Err(format!("occupancy mismatch for color {c:?}"));
            }
            if (calc_all & calc_occ).is_not_empty() {
                return Err("white and black occupancies overlap".to_string());
            }
            calc_all |= calc_occ;

            let king_cnt = self.pieces[c.index()][PieceType::King.index()].count();
            if king_cnt != 1 {
                return Err(format!("expected 1 king for {c:?}, found {king_cnt}"));
            }
        }

        if calc_all != self.all_occupancy {
            return Err("all_occupancy mismatch".to_string());
        }

        for sq_idx in 0..64 {
            let bit = Bitboard(1u64 << sq_idx);
            if self.mailbox[sq_idx].is_some() != (self.all_occupancy & bit).is_not_empty() {
                return Err(format!(
                    "mailbox occupancy mismatch at square {}",
                    Square(sq_idx as u8)
                ));
            }
        }

        let expected_hash = self.compute_hash();
        if self.hash != expected_hash {
            return Err(format!(
                "Zobrist hash mismatch: incremental={:#018x}, computed={:#018x}",
                self.hash, expected_hash
            ));
        }

        let expected_pawn_key = self.compute_pawn_key();
        if self.pawn_key != expected_pawn_key {
            return Err(format!(
                "Pawn Zobrist key mismatch: incremental={:#018x}, computed={:#018x}",
                self.pawn_key, expected_pawn_key
            ));
        }

        let expected_non_pawn_keys = self.compute_non_pawn_keys();
        if self.non_pawn_key != expected_non_pawn_keys {
            return Err(format!(
                "Non-pawn Zobrist key mismatch: incremental={:?}, computed={:?}",
                self.non_pawn_key, expected_non_pawn_keys
            ));
        }

        let expected_minor_key = self.compute_minor_key();
        if self.minor_key != expected_minor_key {
            return Err(format!(
                "Minor Zobrist key mismatch: incremental={:#018x}, computed={:#018x}",
                self.minor_key, expected_minor_key
            ));
        }

        Ok(())
    }
}
