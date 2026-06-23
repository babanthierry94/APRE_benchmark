from sympy import trailing
import torch
import torch.nn as nn
import torch.nn.functional as F
from STGCN import STGCN
from TSA import SkeletonTSA



class SkeletonTSANet(nn.Module):
    def __init__(self, joint_num=25, num_classes=1, drop_rate=0.5):  
        super().__init__()
        self.stgcn = STGCN(joint_num=joint_num)
        
        self.norm = nn.LayerNorm(512)        
        
        self.tsa_layers = nn.ModuleList([
            SkeletonTSA(in_channels=512, groups=6)  
            for _ in range(2)
        ])
        
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),  
            nn.ReLU(),
            nn.Dropout2d(drop_rate),
            nn.Linear(128, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_pos, x_ori):

        x = self.stgcn(x_pos, x_ori)
        x = self.norm(x)

        for tsa in self.tsa_layers:
            x = tsa(x)
        
        x = x.mean(dim=[1, 2])  
        
        x = self.regressor(x)
        if not self.training:
            x = torch.nn.functional.dropout(x, 0, training=False)

        return x