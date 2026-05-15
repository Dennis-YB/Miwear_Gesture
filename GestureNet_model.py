"""
Multi-Modality Gesture Recognition for Portable Wearables:
A High-Integration System Combining Electromyography, Inertial Measurement Unit, and Photoplethysmography

Implementation of the multi-modal gesture recognition system for portable wearables
fusing EMG, IMU, and PPG sensing modalities.

Copyright (c) 2026 Xiaomi Corporation
All Rights Reserved.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F

class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)
    
class Feature_Branch(nn.Module):
    def __init__(self, in_chs=3, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_chs, 16, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),

            nn.Conv1d(16, 24, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            
            nn.Conv1d(24, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            SELayer(32, reduction=4),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),

            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            SELayer(64, reduction=4),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        x = self.features(x)
        return x

class GestureNet(nn.Module):
    def __init__(self, in_chs=1, seq_len=375, dropout=0.3, out_classes=5, with_norm=True):
        super().__init__()
        self.with_norm = with_norm
        
        self.ppg = Feature_Branch(in_chs=1, dropout=dropout)
        self.imu = Feature_Branch(in_chs=6, dropout=dropout)
        self.emg = Feature_Branch(in_chs=3, dropout=dropout)

        self.feature_dim = self._calculate_feature_dim(in_chs, seq_len)

        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim * 3, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 16),
            nn.BatchNorm1d(16),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(16, out_classes) 
        )

    def _calculate_feature_dim(self, n_features, seq_len):
        x = torch.randn(1, n_features, seq_len)
        x = self.ppg(x)
        return x.size(1)


    def forward(self, x):
        if self.with_norm:
            min_vals = torch.min(x, dim=-1, keepdim=True)[0]
            max_vals = torch.max(x, dim=-1, keepdim=True)[0]
            epsilon = 1e-9
            x = (x - min_vals) / (max_vals - min_vals + epsilon)

        ppg  = x[:, 0:1, :]      # PPG_Signal
        imu  = x[:, 1:7, :]      # IMU_Signal
        emg  = x[:, 7:10, :]     # EMG_Signal

        v_ppg = self.ppg(ppg)    # PPG_feature
        v_imu = self.imu(imu)    # IMU_feature
        v_emg = self.emg(emg)    # EMG_feature

        feat = torch.cat([v_ppg, v_imu, v_emg], dim=-1)  # Feature splicing
        
        logits = self.classifier(feat)                   # Classification

        return F.log_softmax(logits, dim=1)
