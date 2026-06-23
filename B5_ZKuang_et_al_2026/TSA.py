import torch
import torch.nn as nn
import torch.nn.functional as F


class SkeletonTSA(nn.Module):
    """骨架数据专用的TSA模块"""
    def __init__(self, in_channels=512, num_heads=8, groups=6):  
        super().__init__()
        self.num_heads = num_heads
        self.groups = groups
        
        self.query = nn.Linear(in_channels, in_channels)
        self.key = nn.Linear(in_channels, in_channels)
        self.value = nn.Linear(in_channels, in_channels)
        
        
        self.mask_generator = nn.Sequential(
            nn.Conv1d(in_channels, in_channels//4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels//4, self.groups, kernel_size=1)
        )
        
        self.out_linear = nn.Linear(in_channels, in_channels)

    
    def forward(self, x):
        
        B, T, V, C = x.shape

        motion_energy = x.std(dim=1)           
        motion_energy = motion_energy.permute(0,2,1)  
        
        group_mask = self.mask_generator(motion_energy)  
        group_mask = F.softmax(group_mask, dim=1)
        
        x_group = torch.einsum('btvc,bgv->btgc', x, group_mask)  
        
        q = self.query(x_group).view(B, T, self.groups, self.num_heads, -1) 
        k = self.key(x_group).view(B, T, self.groups, self.num_heads, -1) 
        v = self.value(x_group).view(B, T, self.groups, self.num_heads, -1) 
        
        attn = torch.einsum('btghd,btgkd->btghk', q, k) / (C ** 0.5) 
        attn = F.softmax(attn, dim=-1)
        
        out = torch.einsum('btghk,btgkd->btghd', attn, v) 
        
        out = out.reshape(B, T, self.groups, -1)
        
        out = torch.einsum('btgc,bgv->btvc', out, group_mask)
        
        out = self.out_linear(out) + x
        return out