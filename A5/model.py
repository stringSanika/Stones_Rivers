# In model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
# We no longer import Utils or hardcode sizes here

NUM_CHANNELS = 5 

class GameNetwork(nn.Module):
    """
    This is the AlphaZero-style network.
    It now must be initialized with the board size and action space size.
    """
    def __init__(self, rows: int, cols: int, total_possible_moves: int):
        super().__init__()
        self.board_rows = rows
        self.board_cols = cols

        # 1. A shared "body" of convolutional layers
        self.conv_body = nn.Sequential(
            nn.Conv2d(in_channels=NUM_CHANNELS, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # 2. A "Policy Head" to predict good moves
        # The input size of the Linear layer is now dynamic
        policy_input_features = 2 * self.board_rows * self.board_cols
        self.policy_head = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=2, kernel_size=1),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(policy_input_features, total_possible_moves),
            nn.LogSoftmax(dim=1) 
        )

        # 3. A "Value Head" to predict the chance of winning
        # The input size of the Linear layer is also dynamic
        value_input_features = 1 * self.board_rows * self.board_cols
        self.value_head = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(value_input_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh() 
        )

    def forward(self, board_tensor):
        x = self.conv_body(board_tensor)
        log_policy_output = self.policy_head(x)
        value_output = self.value_head(x)
        return log_policy_output, value_output