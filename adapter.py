import torch
import torch.nn as nn
import torch.nn.functional as F

class DistributionFeatureAdapter(nn.Module):
    """
    Map small-model features into the large model's feature space:
    student features -> MLP projection -> scale and shift
    """
    def __init__(self, original_dim, aim_dim, hidden_dim=None):
        super(DistributionFeatureAdapter, self).__init__()

        self.expand_mlp = nn.Sequential(
            nn.Linear(original_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, aim_dim),
            nn.LeakyReLU()
        )

        # Learned scale (gamma).
        self.scale = nn.Parameter(torch.ones(aim_dim))

        # Learned shift (beta).
        self.shift = nn.Parameter(torch.zeros(aim_dim))

    def forward(self, student_feature):
        """
        student_feature: [batch_size, student_dim]
        return: [batch_size, teacher_dim]
        """
        feature = self.expand_mlp(student_feature)
        feature = self.scale * feature + self.shift
        return feature