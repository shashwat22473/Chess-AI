import io
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import chess
import chess.pgn

from node import Node

class MCTS :

    def  __init__(self,simulation,numGames,model,move_to_idx, idx_to_move):
        self.simulation = simulation
        self.numGames = numGames
        self.model = model
        self.dataset = []
        self.move_to_idx = move_to_idx
        self.idx_to_move = idx_to_move
        pass
    
    def runGame(self):

        for game in range(self.numGames):
            board = chess.Board()
            game_memory = []
            while not board.is_game_over() :
                root = Node(board,self.model,self.move_to_idx,self.idx_to_move)

                for sim in range(self.simulation):
                
                    node = root
                    path = []

                    while node.isExpanded():
                        move_idx, next_node = node.selectChildPuct()
                        path.append((node, move_idx))
                        if next_node is None:
                            break
                        node = next_node

                    if next_node is None:
                        move_uci = node.idx_to_move[move_idx]
                        move = chess.Move.from_uci(move_uci)
                        new_board = node.board.copy()
                        new_board.push(move)
                        new_node = Node(new_board, self.model, node.move_to_idx, node.idx_to_move, parent=node)
                        node.child.append((move_idx, new_node))
                        value = new_node.value
                    else:

                        value = node.value

                    for parent, move_idx in reversed(path):
                        parent.N[move_idx] += 1
                        parent.W[move_idx] += value
                        parent.Q[move_idx] = parent.W[move_idx] / parent.N[move_idx]
                        value = -value  
                    
                
                visits = np.array(root.N, dtype=np.float32)
                if np.sum(visits) > 0:
                    pi = visits / np.sum(visits)
                else:
                    pi = root.prior 

                # Record training data
                rep = np.array(root.rep, dtype=np.float32)
                game_memory.append((rep, pi, board.turn))  # we store turn for correct z later

                # PICK MOVE proportional to π (for exploration)
                legal_idxs = np.where(root.legal_mask)[0]
                probs = pi[legal_idxs]
                probs /= np.sum(probs)
                move_idx = np.random.choice(legal_idxs, p=probs)
                move = chess.Move.from_uci(root.idx_to_move[move_idx])
                board.push(move)

            # After game ends, compute result z
            result = board.result()  # "1-0", "0-1", "1/2-1/2"
            if result == "1-0":
                z_final = 1
            elif result == "0-1":
                z_final = -1
            else:
                z_final = 0

            # Assign z to all positions from perspective of the player
            for rep, pi, turn in game_memory:
                z = z_final if turn == chess.WHITE else -z_final
                self.dataset.append((rep, pi, z))

        return self.dataset

                
 
                    
