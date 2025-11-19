
import io
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import chess
import chess.pgn


def boardToMatrix(board: chess.Board):
    """
    Returns a 30x8x8 tensor encoding:
    12 piece planes + 12 attack maps + 1 side-to-move + 4 castling + 1 en passant
    """
    matrix = np.zeros((30, 8, 8), dtype=np.float32)
    piece_map = board.piece_map()

    # --- 12 base planes: piece positions ---
    for square, piece in piece_map.items():
        row, col = divmod(square, 8)
        piece_type = piece.piece_type - 1
        piece_color = 0 if piece.color else 6
        matrix[piece_type + piece_color, row, col] = 1

    # --- 12 attack maps ---
    for square, piece in piece_map.items():
        attacks = board.attacks(square)
        piece_type = piece.piece_type - 1
        piece_color = 0 if piece.color else 6
        attack_layer = 12 + piece_type + piece_color
        for sq in attacks:
            r, c = divmod(sq, 8)
            matrix[attack_layer, r, c] = 1

    # --- Side to move ---
    matrix[24, :, :] = 1.0 if board.turn == chess.WHITE else 0.0

    # --- Castling rights ---
    if board.has_kingside_castling_rights(chess.WHITE):
        matrix[25, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        matrix[26, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        matrix[27, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        matrix[28, :, :] = 1.0

    # --- En passant target ---
    if board.ep_square is not None:
        r, c = divmod(board.ep_square, 8)
        matrix[29, r, c] = 1.0

    return matrix



def preprocess_board(board, legal_moves, move_to_idx):
    matrix = boardToMatrix(board)  # (30,8,8)
    X = torch.tensor(matrix, dtype=torch.float32).unsqueeze(0)  # add batch dim
    mask = torch.zeros(len(move_to_idx), dtype=torch.bool)
    for move in legal_moves:
        uci = move.uci()
        if uci in move_to_idx:
            mask[move_to_idx[uci]] = True
    return X, mask