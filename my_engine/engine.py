#!/usr/bin/env python3

import io
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import chess
import chess.pgn

# -----------------------------
# Board preprocessing utilities
# -----------------------------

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


# -----------------------------
# Model
# -----------------------------

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return F.relu(out)

class ChessModel(nn.Module):
    def __init__(self, output_dim, num_blocks=8):
        super().__init__()
        self.conv_in = nn.Conv2d(30, 128, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(128)
        
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(128) for _ in range(num_blocks)]
        )

        self.policy1 = nn.Linear(128*8*8,512)
        self.policy3 = nn.Linear(512,256)
        self.policy2 = nn.Linear(256, output_dim)

        self.value1 = nn.Linear(128 * 8 * 8, 512)
        self.value3 = nn.Linear(512,256)
        self.value2 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))
        x = self.res_blocks(x)

        
        x = x.view(x.size(0), -1)
        
        p = F.relu(self.policy1(x))
        p = F.relu(self.policy3(p))
        p = self.policy2(p)

        v = F.relu(self.value1(x))
        v = F.relu(self.value3(v))
        v = torch.tanh(self.value2(v))

        return p,v


# -----------------------------
# Move indexing
# -----------------------------

ALL_MOVES = []

for from_sq in chess.SQUARES:
    for to_sq in chess.SQUARES:
        from_rank = chess.square_rank(from_sq)
        to_rank = chess.square_rank(to_sq)
        if (from_sq==to_sq):continue
        if from_rank == 6 and to_rank == 7:
            for promo in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
                ALL_MOVES.append(chess.Move(from_sq, to_sq, promotion=promo))


        elif from_rank == 1 and to_rank == 0:
            for promo in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
                ALL_MOVES.append(chess.Move(from_sq, to_sq, promotion=promo))

for from_sq in chess.SQUARES:
    for to_sq in chess.SQUARES:
        if (from_sq==to_sq):continue
        ALL_MOVES.append(chess.Move(from_sq, to_sq))

ALL_MOVES = list({m.uci(): m for m in ALL_MOVES}.values())

MOVE_TO_IDX = {m.uci(): idx for idx, m in enumerate(ALL_MOVES)}
IDX_TO_MOVE = {idx: chess.Move.from_uci(m) for m, idx in MOVE_TO_IDX.items()}



# -----------------------------
# Load trained model
# -----------------------------

OUTPUT_DIM = len(MOVE_TO_IDX)
model = ChessModel(OUTPUT_DIM)
model.load_state_dict(torch.load("/home/sheky/Projects/chess AI/lichess-bot/engines/my_engine/model_chunk4.pth", map_location="cpu"))
model.eval()


# -----------------------------
# Move selection
# -----------------------------

def choose_move(fen):
    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)

    X, mask = preprocess_board(board, legal_moves, MOVE_TO_IDX)

    with torch.no_grad():
        scores,value = model(X)

    scores=scores.squeeze(0)
    scores[~mask] = -float("inf")
    best_idx = torch.argmax(scores).item()
    return IDX_TO_MOVE[best_idx]


# -----------------------------
# UCI Loop
# -----------------------------

def uci_loop():
    print("id name MyNNBot")
    print("id author Shashwat")
    print("uciok")
    sys.stdout.flush()

    board = chess.Board()

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()

        if line == "isready":
            print("readyok")
            sys.stdout.flush()

        elif line.startswith("position"):
            parts = line.split(" ")
            if "startpos" in line:
                board.set_fen(chess.STARTING_FEN)
                if "moves" in parts:
                    moves = parts[parts.index("moves")+1:]
                    for m in moves:
                        board.push(chess.Move.from_uci(m))
            elif "fen" in parts:
                # "position fen <FEN> moves ..."
                fen_index = parts.index("fen") + 1
                fen = " ".join(parts[fen_index:fen_index+6])
                board.set_fen(fen)
                if "moves" in parts:
                    moves = parts[parts.index("moves")+1:]
                    for m in moves:
                        board.push(chess.Move.from_uci(m))

        elif line.startswith("go"):
            move = choose_move(board.fen())
            print(f"bestmove {move.uci()}")
            sys.stdout.flush()

        elif line == "uci":
            print("id name MyNNBot")
            print("id author Shashwat")
            print("uciok")
            sys.stdout.flush()

        elif line == "quit":
            break


if __name__ == "__main__":
    uci_loop()
