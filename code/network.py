
import numpy as np
import torch
import torch.nn. functional as F
import torch.nn as nn
from torch.nn import init
from swimtrans import SwinUNETR
from VS import VSmixTUnet, Atten_gate_block
from mrna_branch_gcn_tf import gcn_encoder
from torch_geometric.nn import GATConv,GCNConv
from DF import DiffusionModel
from cross_relation_attn import CrossAttention
from pyradicom import catch_features
from MTLR import MTLR,  mtlr_neg_log_likelihood, mtlr_survival,mtlr_hazard,DiceLoss,FocalLoss,Dice_and_FocalLoss,dice,hausdorff_distance,mtlr_risk
from maketimebins import encode_survival, make_time_bins

class FusionDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )  # → (32,32,32)

        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x):
        x = self.conv1(x)        
        x = x.permute
        x = self.norm(x)
        x = x.permute

        return x
class DoubleConv(nn.Module):
    def __init__(self,in_channels,out_channels,num_groups=8):
        super(DoubleConv,self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels,out_channels,kernel_size=3,stride=1,padding=1),
            nn.GroupNorm(num_groups=num_groups,num_channels=out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels,out_channels,kernel_size=3,stride=1,padding=1),
            nn.GroupNorm(num_groups=num_groups,num_channels=out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self,x):
        return self.double_conv(x)
class Down(nn.Module): 
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.MaxPool3d(2, 2),
            DoubleConv(in_channels, out_channels)
        )
    def forward(self, x):
        return self.encoder(x)
class Up(nn.Module):  
    def __init__(self, in_channels, out_channels, trilinear=True):
        super().__init__()
        if trilinear: 
            self.up = nn.Upsample(scale_factor=2, mode='trilinear',align_corners=True) 
        else:  
            self.up = nn.ConvTranspose3d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):  
        x1 = self.up(x1)  
        diffZ = x2.size()[2] - x1.size()[2]  
        diffY = x2.size()[3] - x1.size()[3]  
        diffX = x2.size()[4] - x1.size()[4] 
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2, diffZ // 2, diffZ - diffZ // 2])  
        x = torch.cat([x2, x1], dim=1)    
        return self.conv(x)
    
class Out(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class DenseNet3D(nn.Module):
    def __init__(self,  droprate=0.05):
        super(DenseNet3D, self).__init__()
        self.droprate = droprate

        self.initial_conv = nn.Conv3d(2, 24, kernel_size=3, stride=2, padding=1)  
        self.pool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)  

      
        self.dense_block1 = self._make_dense_block(24, 4)
        self.trans_conv1 = self._make_transition(24 + 4 * 16, 16)  
        self._transition_out1 = self._transition_out(16)

        self.dense_block2 = self._make_dense_block(16, 8)
        self.trans_conv2 = self._make_transition(16 + 8 * 16, 32) 
        self._transition_out2 = self._transition_out(32)
     
        self.dense_block3 = self._make_dense_block(32, 16)
        self.trans_conv3 = self._make_transition(32 + 16 * 16, 64) 
        self._transition_out3 = self._transition_out(64)
        self.avg_pool = nn.AvgPool3d(kernel_size=2, stride=2)
     

    def _make_dense_block(self, in_channels, num_layers):
        layers = []
        for i in range(num_layers):
            layers.append(DenseLayer3D(in_channels + i * 16, 16, self.droprate))
        return nn.Sequential(*layers)  

    def _make_transition(self, in_channels, out_channels):
        return nn.Sequential(
            nn.BatchNorm3d(in_channels),  
            nn.ReLU(inplace=True),  
            nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0), 
            nn.Dropout(self.droprate),  

        )

    def _transition_out(self, in_channels):
        return nn.Sequential(
            nn.BatchNorm3d(in_channels),  
            nn.ReLU(inplace=True),  
        )

    def forward(self, x_ct, x_seg):
        x_ct = x_ct
       
        x_seg = torch.softmax(x_seg, dim=1) 
        x_seg = x_seg[:, 1, :, :, :].unsqueeze(1) 
        x = torch.cat((x_ct, x_seg), dim=1) 
     
        x = self.initial_conv(x)
        x = self.pool(x)

        x = self.dense_block1(x)
        x = self.trans_conv1(x) 
        x_out1 = self._transition_out1(x)               
        x = self.avg_pool(x)  

      
        x = self.dense_block2(x)
        x = self.trans_conv2(x)  
        x_out2 = self._transition_out2(x)              
        x = self.avg_pool(x)  
        x = self.dense_block3(x)
        x = self.trans_conv3(x)  
        x_out3 = self._transition_out3(x)               
        return x_out1, x_out2, x_out3

class DenseLayer3D(nn.Module):
    def __init__(self, in_channels, out_channels, droprate):
        super(DenseLayer3D, self).__init__()
        self.out_channels = 16
        self.norm1 = nn.BatchNorm3d(in_channels)  
        self.relu = nn.ReLU(inplace=True) 
        self.conv1 = nn.Conv3d(in_channels, out_channels * 4, kernel_size=1, stride=1, padding=0, bias=False)  
        self.norm2 = nn.BatchNorm3d(out_channels * 4)  
        self.conv2 = nn.Conv3d(out_channels * 4, out_channels, kernel_size=3, stride=1, padding=1, bias=False) 
        self.drop = nn.Dropout(droprate)  

    def forward(self, x):
        
        out = self.norm1(x) 
        out = self.relu(out)  
        out = self.conv1(out)  
        out = self.drop(out)
        out = self.norm2(out) 
        out = self.relu(out)  
        out = self.conv2(out)  
        out = self.drop(out)

        return torch.cat([x, out], 1)

class MPL(nn.Module):
    def __init__(self,in_channal,out_channal):
        super(MPL, self).__init__()
        self.deepsurv = nn.Sequential(
            nn.Linear(in_channal,out_channal),
        )

        for m in self.modules():
            if isinstance(m,nn.Linear):
                init.kaiming_uniform_(m.weight,mode='fan_out',nonlinearity='relu')

    def forward(self,features):
        out3 = self.deepsurv(features)
        return out3



class GATNet(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GATNet, self).__init__()
        self.conv1 = GATConv(in_channels, out_channels, heads=4, concat=True)

    def forward(self, x, edge_index):
        x, edge_index = x, edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        return x

class LR(nn.Module):
    def __init__(self, mtlr_time_bins):
        super().__init__()
        self.mtlr = MTLR(128, mtlr_time_bins)

    def forward(self, x):
        out = self.mtlr(x)
        return out

class BuildModel(nn.Module):
    def __init__(self, ndim,mtlr_time_bins):

        super(BuildModel, self).__init__()
      
        self.GAT = GATNet(ndim, int(ndim / 4))  
        self.DiffusionModel = DiffusionModel(timesteps=200, time_emb_dim=32)
        self.LR = LR(mtlr_time_bins)
        self.fc = nn.Sequential(
            nn.Linear(int(ndim)*4, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.1),
            nn.Linear(32, 4)
        )
        self.DiffusionModel = self.DiffusionModel.to('cuda')           
        self.DiffusionModel.load_state_dict(torch.load(r"C:\Users\diffusion_model5.pth", map_location='cuda'))  
    @staticmethod
    def create_fully_connected_graph(num_nodes, ct_emb, clinic_emb,radio_emb, mix_emb):  
      
        edge_index = [[i, j] for i in range(num_nodes) for j in range(num_nodes) if i != j]  
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous().to(ct_emb.device)
        ct_emb = ct_emb.unsqueeze(0)  
        clinic_emb = clinic_emb.unsqueeze(0) 
        radio_emb = radio_emb.unsqueeze(0)  
        mix_emb = mix_emb.unsqueeze(0) 
        x = torch.concat((ct_emb,  clinic_emb, radio_emb, mix_emb), dim=0).to(ct_emb.device)
        return x, edge_index

    def forward(self, num_nodes, ct_emb,  clinic_emb, radio_emb , mix_emb):
        after_GAT = []
        for idx in range(ct_emb.size(0)):  
            x, edge_index = self.create_fully_connected_graph(
                num_nodes, ct_emb[idx, :],
                clinic_emb[idx, :],radio_emb[idx, :], mix_emb[idx, :]
            )
            out = self.GAT(x, edge_index).flatten().unsqueeze(0)  
            after_GAT.append(out)

        after_GAT = torch.concat(after_GAT, dim=0).to(ct_emb.device)  
       
        self.DiffusionModel.eval()        
        with torch.no_grad():
            after_GAT1 = after_GAT.unsqueeze(1).unsqueeze(2) 
            after_GAT1 = after_GAT1.repeat(1, 1, 128, 1)  
            x0 = after_GAT1
            t = torch.full((x0.size(0),), 0, device=after_GAT.device, dtype=torch.long)  
            x0 = x0.to('cuda')
            x_t, noise = self.DiffusionModel.q_sample(x0, t)
            pred_noise = self.DiffusionModel(x_t, t)  
            alpha_cumprod_t = self.DiffusionModel.alpha_cumprod.gather(0, t).view(-1, 1, 1, 1) 
            sqrt_alpha_cumprod_t = torch.sqrt(alpha_cumprod_t)
            sqrt_one_minus_alpha_cumprod_t = torch.sqrt(1 - alpha_cumprod_t)
            x0_hat = (x_t - sqrt_one_minus_alpha_cumprod_t * pred_noise) / sqrt_alpha_cumprod_t
            x0_hat = F.relu(x0_hat)  
           
            y = x0_hat.squeeze(1)  
            D_after_GAT= y.mean(dim=1)  
  
        after_GAT = 0.8 * after_GAT + 0.2 * D_after_GAT
        out_logits =self.LR(after_GAT)
        class_logits = self.fc(after_GAT) 
        return  out_logits,class_logits,after_GAT



class Classifier(nn.Module):
    def __init__(self,  clinic_size,  Radio_size,  num_node,  droprate,mtlr_time_bins):
      
        super(Classifier, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)
        self.catch_features = catch_features()  
        self.fc1 = nn.Linear(124, num_node)  
        self.bn1 = nn.BatchNorm1d(num_node )
        self.fc2 = nn.Linear(112, num_node)  
        self.bn2 = nn.BatchNorm1d(num_node )
        self.fc3 = nn.Linear(num_node * 2, num_node) 
        self.bn3 = nn.BatchNorm1d(num_node)
        self.fc4 = nn.Linear(10, num_node)  
        self.bn4 = nn.BatchNorm1d(num_node)
        self.fc5 = nn.Linear(1051, num_node)  
        self.bn5 = nn.BatchNorm1d(num_node)    
        self.dropout = nn.Dropout(droprate)  
        self.fc6 = nn.Linear(768 , num_node) 
        self.bn6 = nn.BatchNorm1d(num_node)
        self.HGA = BuildModel(num_node,mtlr_time_bins) 


    def forward(self,x_in1, x_in2,  Radio_data, clinic_out, fusion_out):     
        x_concat1 = []
        for x in x_in1:
            pooled_x = self.global_avg_pool(x)  
            x_concat1.append(pooled_x.view(pooled_x.size(0), -1))  
        x_concat1 = torch.cat(x_concat1, dim=1)  
        x_concat2 = []
        for x in x_in2:
            pooled_x = self.global_avg_pool(x)  
            x_concat2.append(pooled_x.view(pooled_x.size(0), -1))  
        x_concat2 = torch.cat(x_concat2, dim=1) 

        x_1 = self.dropout(x_concat1) 
        x_1 = self.fc1(x_1)
        x_1 = F.relu(self.bn1(x_1)) 
        x_2 = self.dropout(x_concat2) 
        x_2 = self.fc2(x_2)
        x_2 = F.relu(self.bn2(x_2))  
        ct_features = torch.cat([x_1, x_2], dim=1) 
        x = self.dropout(ct_features)  
        x = self.fc3(x)  
        ct_features = F.relu(self.bn3(x)) 
        clinic_data = clinic_out
        x = self.dropout(clinic_data)  
        x = self.fc4(x)  
        clinic_feature = F.relu(self.bn4(x)) 
        Radio_feature = Radio_data
        x = self.dropout(Radio_feature)  
        x = self.fc5(x)  
        Radio_feature = F.relu(self.bn5(x))  
        fusion_data =fusion_out
        pool = self.global_avg_pool(fusion_data)  
        combined_features = pool.view(pool.size(0), -1)
        x = self.dropout(combined_features) 
        x = self.fc6(x)  
        combined_features= F.relu(self.bn6(x)) 
        survival_pred, class_pred,after_GAT = self.HGA(4, ct_features,  clinic_feature, Radio_feature ,combined_features)  
        return survival_pred.squeeze() ,class_pred.squeeze(),after_GAT                 


class DeepMTS(nn.Module):
    def __init__(self,  clinic_size,Radio_size, num_node,  droprate, mtlr_time_bins):

        super(DeepMTS, self).__init__()
        self.VSmixTUnet =VSmixTUnet(img_size=(32, 64, 64),in_channels=1,out_channels=2,feature_size=48 ,split_size=[1,2,4,8],window_size=2,depths=(2,1,1,1),num_heads=(3,3,3,3),patch_size=(2,2,2),norm_name="instance",qkv_bias=True,drop_rate=0.1,attn_drop_rate=0.1,drop_path_rate=0.1,spatial_dims=3,do_ds=False)  
        self.densenet = DenseNet3D()  
        self.classifier = Classifier( clinic_size, Radio_size,num_node, droprate, mtlr_time_bins)                 
        self.gcn_encoder = gcn_encoder(in_channels=8, hidden_channels=16)           

    def forward(self, ct, clinic_data, Radio):
        seg_pred, x_out1, x_out2, x_out3, x_out4, x_out5, clinic_out, fusion_out = self.VSmixTUnet(ct,clinic_data) 
        x_out6, x_out7, x_out8 = self.densenet(ct, seg_pred)                    
        x_in1 = [x_out1, x_out2, x_out3, x_out4, x_out5]
        x_in2 = [x_out6, x_out7, x_out8]
        survival_pred, class_pred,after_GAT = self.classifier(x_in1, x_in2, Radio,clinic_data,fusion_out)  
        return seg_pred,survival_pred, class_pred ,after_GAT                           

