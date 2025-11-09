# In model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import Utils # <-- IMPORTED UTILS

# --- Constants ---
NUM_BOARD_CHANNELS = 5 
BOARD_HEIGHT = 17
BOARD_WIDTH = 16

# --- DYNAMICALLY GET ACTION SPACE SIZE ---
# Create a temporary Utils instance to get the true action space size
temp_utils = Utils()
TOTAL_POSSIBLE_MOVES = temp_utils.TOTAL_POSSIBLE_MOVES
print(f"Model loaded with action space size: {TOTAL_POSSIBLE_MOVES}")

class GameNetwork(nn.Module):
    """
    This is the AlphaZero-style network.
    """
    def __init__(self):
        super().__init__()
        # 1. A shared "body" of convolutional layers
        self.conv_body = nn.Sequential(
            nn.Conv2d(in_channels=NUM_BOARD_CHANNELS, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
            # Add more layers as needed
        )

        # 2. A "Policy Head" to predict good moves
        self.policy_head = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=2, kernel_size=1),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            # Uses the dynamic TOTAL_POSSIBLE_MOVES
            nn.Linear(2 * BOARD_HEIGHT * BOARD_WIDTH, TOTAL_POSSIBLE_MOVES),
            nn.LogSoftmax(dim=1) 
        )

        # 3. A "Value Head" to predict the chance of winning
        self.value_head = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1 * BOARD_HEIGHT * BOARD_WIDTH, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh() 
        )

    def forward(self, board_tensor):
        x = self.conv_body(board_tensor)
        log_policy_output = self.policy_head(x)
        value_output = self.value_head(x)
        return log_policy_output, value_output