import io
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import chess
import chess.pgn

from helper import preprocess_board
from helper import boardToMatrix




class Node:
    def __init__(self, board, model, move_to_idx, idx_to_move, parent=None):
        self.board = board
        self.parent = parent
        self.move_to_idx = move_to_idx
        self.idx_to_move = idx_to_move

        self.rep = np.array(boardToMatrix(board), dtype=np.float32)

        self.legal_mask = np.zeros(len(move_to_idx), dtype=bool)

        for move in board.legal_moves:
            if move.uci() in move_to_idx:
                self.legal_mask[move_to_idx[move.uci()]] = True

    

        with torch.no_grad():
            inp = torch.tensor(self.rep, dtype=torch.float32).unsqueeze(0)  # (1, 30, 8, 8)
            policy_logits, value = model(inp)
            policy = F.softmax(policy_logits, dim=1).detach().cpu().numpy()[0]
            self.prior = policy
            self.value = float(value.item())

        self.N = np.zeros(len(move_to_idx), dtype=np.float32)  # visit count
        self.W = np.zeros(len(move_to_idx), dtype=np.float32)  # total value
        self.Q = np.zeros(len(move_to_idx), dtype=np.float32)  # mean value


        self.child = []  # list of (move_idx, child_node)


    def isExpanded(self):
        return len(self.child) > 0



    def expand(self, model):
        """Expands the node by creating children for all legal moves."""
        for i, is_legal in enumerate(self.legal_mask):
            if not is_legal:
                continue

            move_uci = self.idx_to_move[i]
            move = chess.Move.from_uci(move_uci)
            temp_board = self.board.copy()
            temp_board.push(move)

            child = Node(temp_board, model, self.move_to_idx, self.idx_to_move, parent=self)
            self.child.append((i, child))



    def selectChildPuct(self, c_puct=1.5):
        """
        Selects the move (and child) with the highest PUCT score.
        Returns: (best_move_idx, existing_child or None)
        """
        total_N = np.sum(self.N)
        sqrt_total = np.sqrt(total_N + 1e-8)

        ucb = np.full(len(self.move_to_idx), -np.inf, dtype=np.float32)
        for i, is_legal in enumerate(self.legal_mask):
            if not is_legal:
                continue
            Q = self.Q[i]
            U = c_puct * self.prior[i] * sqrt_total / (1 + self.N[i])
            ucb[i] = Q + U

        best_move_idx = int(np.argmax(ucb))
        # Check if this child already exists
        for idx, child in self.child:
            if idx == best_move_idx:
                return best_move_idx, child

        return best_move_idx, None
