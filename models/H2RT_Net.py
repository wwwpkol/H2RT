'''
base Net of design
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import math
import os
import copy
from utils import utils_transform
from models.module import fk_module, trunc_normal_, local2global_pose, fk_shape_module, skele_module, fk_skele_module
import collections



def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class Swish(nn.Module):
    def __init__(self, beta=1.0):
        super(Swish, self).__init__()
        if isinstance(beta, float):
            self.beta = nn.Parameter(torch.tensor(beta))
        else:
            self.beta = beta

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        """
        初始化位置编码矩阵

        参数:
        d_model -- 模型的维度（即嵌入向量的大小）
        max_len -- 序列的最大长度，默认为5000
        """
        super(PositionalEncoding, self).__init__()

        # 创建一个位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 计算位置编码
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [max_len, 1, d_model]

        # 将位置编码注册为缓冲区，而不是参数，因为我们不需要计算梯度
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        添加位置编码到输入张量

        参数:
        x -- 输入张量，形状为 [seq_len, batch_size, d_model]
        """
        # 截取与输入张量长度相匹配的部分位置编码
        return x + self.pe[:x.size(0), :]

class SWANet(nn.Module):
    def __init__(self, input = 54 + 27, output = 132, frame = 21, betas = 16, position = 66, hid_dim = 512, layers = 6, nhead = 8, skele = 63//3,
                  Isbone = 0, body_model = None, device = None):
        super(SWANet, self).__init__()

        #shape
        self.device = device
        self.skele = skele
        self.ShapeNet = nn.Sequential(
                            nn.Linear(input, hid_dim//2),
                            nn.LeakyReLU(0.1),
                            nn.Linear(hid_dim//2, betas)
            )

        #skele
        self.SkeleNet = nn.Sequential(
            nn.Linear(66, hid_dim // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(hid_dim // 2, skele)
        )

        #pos
        self.PosNet = nn.Sequential(
                            nn.Linear(input, hid_dim),
                            # nn.Linear(input, hid_dim//2),
                            Swish(0.1),
                            nn.Conv1d(in_channels=frame, out_channels=frame, kernel_size=1),
                            nn.Linear(hid_dim, hid_dim//2),
                            nn.Dropout(0.1),
                            nn.Linear(hid_dim//2, position)
            )

        # emb
        self.FuseNet = nn.Sequential(
                            nn.Linear(position + skele + input, hid_dim//2),
                            nn.LeakyReLU(0.1),
                            nn.Linear(hid_dim//2, hid_dim)
            )
        self.positional_encoding = PositionalEncoding(hid_dim)
        # Inv
        encoder_layer = nn.TransformerEncoderLayer(hid_dim, nhead=nhead, batch_first=True)
        self.InvNet = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        # MLP
        self.MLP = nn.Sequential(
                            nn.Linear(hid_dim, hid_dim//2),
                            nn.LeakyReLU(0.1),
                            nn.Dropout(0.1),
                            nn.Linear(hid_dim//2, output)
            )

        self.body_model = body_model
        self.Isbone = Isbone
    def head_align(self, joint_position, gt_head_position):
        head2root = joint_position[:, :, 15].clone()
        root_transl = gt_head_position - head2root
        global_position = root_transl[:, :, None] + joint_position
        return global_position, root_transl

    def head_align_E(self, joint_position, gt_head_position):
        head2root = joint_position[:, :, 15].clone()
        root_transl = gt_head_position[:, -1].clone()[:, None] - head2root
        global_position = root_transl[:, :, None] + joint_position
        return global_position


    def forward(self, data):
        '''
        :param data: [B, F, J, f]
        :return:
        '''
        outputs = collections.defaultdict(list)
        batch, seq_len, joint, feature = data.shape #[B, 41, 22, 6*2 + 3*2]
        input_tensor_HMD = data[:, :, [15, 20, 21], ...].reshape(batch, seq_len, -1).clone()
        input_tensor_Low = data[:, :, [0, 7, 8], 6:15].reshape(batch, seq_len, -1).clone()
        gt_head_position = data[:, :, [15], 12:15].clone().reshape(batch, seq_len, -1)
        input_tensor = torch.concat((input_tensor_HMD, input_tensor_Low), dim=2)

        #shape
        betas = self.ShapeNet(input_tensor)

        #position
        position = self.PosNet(input_tensor)
        #w/o position
        # position = position.zero_()

        # Skele
        if self.Isbone:
            T_pose = torch.zeros(batch, seq_len, 132).to(self.device)
            T_position = fk_shape_module(T_pose[..., :6].reshape(batch * seq_len, -1),
                                         T_pose[..., 6:].reshape(batch * seq_len, -1),
                                         betas.reshape(batch * seq_len, -1),
                                         self.body_model)[:, :22].reshape(batch, seq_len, -1)
            skele = self.SkeleNet(T_position)
        else:
            skele = torch.zeros(batch, seq_len, self.skele).to(self.device)
            # skele = skele.zero_()

        # T_pose = torch.zeros(batch, seq_len, 22, 3).to(self.device)
        # skele = skele_module(T_pose[..., 0, :].reshape(batch * seq_len, -1),
        #                      T_pose[..., 1:, :].reshape(batch * seq_len, -1),
        #                      betas.reshape(batch * seq_len, -1),
        #                      self.body_model).reshape(batch, seq_len, -1)
        # skele = torch.randn(batch, seq_len, self.skele)

        # rot
        rot_input = torch.concat((position, skele, input_tensor), 2)
        rot_feature = self.FuseNet(rot_input)
        rot_emb = self.positional_encoding(rot_feature)
        rot_tf = self.InvNet(rot_emb)
        rot = self.MLP(rot_tf)
        global_orientation, joint_rotation = rot[..., :6], rot[..., 6:]
        joint_position = fk_shape_module(global_orientation.reshape(batch * seq_len, -1),
                                         joint_rotation.reshape(batch * seq_len, -1),
                                         betas.reshape(batch * seq_len, -1), self.body_model)[:, :22].reshape(batch, -1, 22, 3)
        global_position, root_transl = self.head_align(joint_position, gt_head_position)
        outputs['pred_global_orientation'].append(global_orientation)
        outputs['pred_joint_rotation'].append(joint_rotation)
        outputs['pred_global_position'].append(global_position.reshape(batch, seq_len, -1))
        outputs['pred_joint_position'].append(joint_position.reshape(batch, seq_len, -1))
        outputs['pred_betas'].append(betas)
        outputs['pred_relative_position'].append(position)
        outputs['pred_skele'].append(skele)
        return outputs



class H2RT(nn.Module):
    def __init__(self, input = 54 + 27, output = 132, frame = 21, betas = 16, position = 66, hid_dim = 512, layers = 6, nhead = 8, skele = 63//3,
                  Isbone = 1, IsRP = 0, body_model = None, device = None):
        super(H2RT, self).__init__()

        #shape
        self.device = device
        self.skele = skele
        self.ShapeNet = nn.Sequential(
                            nn.Linear(input, hid_dim//2),
                            nn.LeakyReLU(0.1),
                            nn.Linear( hid_dim//2, betas)
            )

        self.ShapeEncoder = nn.Sequential(
                            nn.Linear(input, hid_dim//2),
                            nn.LeakyReLU(0.1),
                            nn.Linear( hid_dim//2, hid_dim//2)
            )

        self.ShapeDecoder = nn.Sequential(
                            nn.Linear( hid_dim//2, betas)
            )
        #skele

        self.SkeleEncoder = nn.Sequential(
            nn.Linear(input + 21, hid_dim),
            Swish(0.1),
            nn.Dropout(0.1),
            nn.Conv1d(in_channels=frame, out_channels=frame, kernel_size=1),
            nn.Linear(hid_dim, hid_dim // 2),
        )

        self.SkeleDecoder = nn.Sequential(
            nn.Linear(hid_dim // 2, hid_dim // 2),
            nn.Dropout(0.1),
            nn.Linear(hid_dim // 2, position - 3)
        )
        # self.PosDecoder = nn.Sequential(
        #     nn.Linear(hid_dim // 2, hid_dim // 2),
        #     nn.Dropout(0.1),
        #     nn.Linear(hid_dim // 2, position)
        # )




        # emb
        self.FuseNet = nn.Sequential(
                            nn.Linear(position + input - 3, hid_dim),
            )
        # base
        # self.FuseNet = nn.Sequential(
        #                     nn.Linear(input, hid_dim),
        #     )

        # Inv
        encoder_layer = nn.TransformerEncoderLayer(hid_dim, nhead=nhead, batch_first=True)
        self.InvNet = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        # MLP
        self.MLP = nn.Sequential(
                            nn.Linear(hid_dim, hid_dim//2),
                            nn.LeakyReLU(0.1),
                            nn.Dropout(0.1),
                            nn.Linear(hid_dim//2, output)
            )

        self.body_model = body_model
        self.Isbone = Isbone
        self.IsRP = IsRP
    def head_align(self, joint_position, gt_head_position):
        head2root = joint_position[:, :, 15].clone()
        root_transl = gt_head_position - head2root
        global_position = root_transl[:, :, None] + joint_position
        return global_position, root_transl

    def head_align_E(self, joint_position, gt_head_position):
        head2root = joint_position[:, :, 15].clone()
        root_transl = gt_head_position[:, -1].clone()[:, None] - head2root
        global_position = root_transl[:, :, None] + joint_position
        return global_position


    def forward(self, data):
        '''
        :param data: [B, F, J, f]
        :return:
        '''
        outputs = collections.defaultdict(list)
        batch, seq_len, joint, feature = data.shape #[B, 41, 22, 6*2 + 3*2]
        input_tensor_HMD = data[:, :, [15, 20, 21], ...].reshape(batch, seq_len, -1).clone()
        # input_tensor_HMD[..., :18] = 0
        # input_tensor_HMD[..., 18:] = 0
        input_tensor_Low = data[:, :, [0, 7, 8], 6:15].reshape(batch, seq_len, -1).clone()
        # input_tensor_Low[..., 9:] = 0
        gt_head_position = data[:, :, [15], 12:15].clone().reshape(batch, seq_len, -1)
        input_tensor = torch.concat((input_tensor_HMD, input_tensor_Low), dim=2)

        #shape
        betas_feature = self.ShapeEncoder(input_tensor)
        betas = self.ShapeDecoder(betas_feature)
        # Skele
        if self.Isbone:
            T_pose = torch.zeros(batch, seq_len, 132).to(self.device)
            skele_ = fk_skele_module(T_pose[..., :6].reshape(batch * seq_len, -1),
                                         T_pose[..., 6:].reshape(batch * seq_len, -1),
                                         betas.reshape(batch * seq_len, -1),
                                         self.body_model).reshape(batch, seq_len, -1)  #[:, :22]
            # skele = self.SkeleNet(torch.concat((skele_, input_tensor), -1))
            # skele_ = torch.zeros(batch, seq_len, 22).to(self.device)
            skele_feat = self.SkeleEncoder(torch.concat((skele_, input_tensor), -1))
            # skele_feat = self.SkeleEncoder(input_tensor)
            skele = self.SkeleDecoder(skele_feat)
            # skele = self.PosDecoder(skele)
        else:
            # skele = torch.zeros(batch, seq_len, self.skele).to(self.device)
            skele = torch.zeros(batch, seq_len, 63).to(self.device)

        position = None

        # rot
        # rot_input = torch.concat((skele, input_tensor, skele_), 2)
        # v6
        rot_input = torch.concat((skele, input_tensor), 2)
        rot_feature = self.FuseNet(rot_input)

        # rot_feature = self.FuseNet(input_tensor)
        # rot_emb = self.positional_encoding(rot_feature)
        rot_tf = self.InvNet(rot_feature)
        rot = self.MLP(rot_tf)
        global_orientation, joint_rotation = rot[..., :6], rot[..., 6:]
        joint_position = fk_shape_module(global_orientation.reshape(batch * seq_len, -1),
                                         joint_rotation.reshape(batch * seq_len, -1),
                                         betas.reshape(batch * seq_len, -1), self.body_model)[:, :22].reshape(batch, -1, 22, 3)
        global_position, root_transl = self.head_align(joint_position, gt_head_position)
        outputs['pred_global_orientation'].append(global_orientation)
        outputs['pred_joint_rotation'].append(joint_rotation)
        outputs['pred_global_position'].append(global_position.reshape(batch, seq_len, -1))
        outputs['pred_joint_position'].append(joint_position.reshape(batch, seq_len, -1))
        outputs['pred_betas'].append(betas)
        outputs['pred_relative_position'].append(position)
        outputs['pred_skele'].append(skele)
        return outputs
