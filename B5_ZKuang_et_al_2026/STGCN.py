import torch
import torch.nn as nn
import torch.nn.functional as F

class STGCN_Layer(nn.Module):
    """时空图卷积层（Spatial-Temporal Graph Convolution Layer）"""
    def __init__(self, in_channels, out_channels, joint_num, temporal_stride=1, alpha=0.1):
        super().__init__()
        
        self.spatial_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        
        self.temporal_conv = nn.Conv2d(
            out_channels, out_channels, 
            kernel_size=(3, 1),  
            stride=(temporal_stride, 1), 
            padding=(1, 0)
        )
        
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(temporal_stride, 1)),
            nn.BatchNorm2d(out_channels)
        )
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.joint_num = joint_num
        self.dropout = nn.Dropout3d(p=0.3 * alpha) 

    def forward(self, x):
        
        residual = self.residual(x)
        
        x = self.spatial_conv(x)  
        
        channel_variation = x.std(dim=(0,2,3)).mean()  
        self.dropout.p = 0.3 * (1 + torch.sigmoid(channel_variation))  

        x = self.temporal_conv(x)  
        
        x = self.bn(x + residual)
        return F.relu(x)

class STGCN(nn.Module):
    """STGCN主干网络（输入：位置+方向特征）"""
    def __init__(self, in_channels_pos=3, in_channels_ori=4, joint_num=25, num_classes=1):
        super().__init__()
        
        self.stgcn_pos = nn.Sequential(
            STGCN_Layer(in_channels_pos, 64, joint_num),
            STGCN_Layer(64, 128, joint_num, temporal_stride=2),
            STGCN_Layer(128, 256, joint_num, temporal_stride=2)
        )
        
        self.stgcn_ori = nn.Sequential(
            STGCN_Layer(in_channels_ori, 64, joint_num),
            STGCN_Layer(64, 128, joint_num, temporal_stride=2),
            STGCN_Layer(128, 256, joint_num, temporal_stride=2)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_pos, x_ori):
        
        x_pos = x_pos.permute(0, 3, 1, 2).contiguous()
        x_pos = self.stgcn_pos(x_pos)  
        
        x_ori = x_ori.permute(0, 3, 1, 2).contiguous()
        x_ori = self.stgcn_ori(x_ori)  
        
        x = torch.cat([x_pos, x_ori], dim=1)
        
        x = x.permute(0, 2, 3, 1).contiguous()
        return x