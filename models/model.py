from collections import OrderedDict
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.optim import Adam
from models.select_model import define_G
from models.model_base import ModelBase
from models.module import fk_module, fk_shape_module, fk_skele_module, fk_directions_module
from models.loss import velocityLoss, footContactLoss, penetrationLoss, footHeightLoss
from utils import utils_transform
import collections
import numpy as np


class HRT(ModelBase):
    def __init__(self, opt):
        super(HRT, self).__init__(opt)
        # ------------------------------------
        # define network
        # ------------------------------------
        self.opt_train = self.opt['train']  # training option
        self.netG = define_G(opt)
        self.netG = self.model_to_device(self.netG)
        if self.opt_train['E_decay'] > 0:
            self.netE = define_G(opt).to(self.device).eval()
        self.window_size = self.opt['netG']['window_size']
        self.bm = self.netG.module.body_model
        self.model_param = self.opt['netG']
        # self.mask_prob = self.opt['netG']['mask']
        # self.predictions = collections.defaultdict(list)

    """
    # ----------------------------------------
    # Preparation before training with data
    # Save model during training
    # ----------------------------------------
    """

    # ----------------------------------------
    # initialize training
    # ----------------------------------------
    def init_train(self):
        self.load()  # load model
        self.netG.train()  # set training mode,for BN
        self.define_loss()  # define loss
        self.define_optimizer()  # define optimizer
        self.load_optimizers()  # load optimizer
        self.define_scheduler()  # define scheduler
        self.log_dict = OrderedDict()  # log

    def init_test(self):
        self.load(test=True)  # load model
        self.log_dict = OrderedDict()  # log

    # ----------------------------------------
    # load pre-trained G model
    # ----------------------------------------
    def load(self, test=False):
        load_path_G = self.opt['path']['pretrained_netG'] if test == False else self.opt['path']['pretrained']
        if load_path_G is not None:
            print('Loading model for G [{:s}] ...'.format(load_path_G))
            self.load_network(load_path_G, self.netG, strict=self.opt_train['G_param_strict'], param_key='params')
        load_path_E = self.opt['path']['pretrained_netE']
        if self.opt_train['E_decay'] > 0:
            if load_path_E is not None:
                print('Loading model for E [{:s}] ...'.format(load_path_E))
                self.load_network(load_path_E, self.netE, strict=self.opt_train['pred_param_strict'],
                                  param_key='params_ema')
            else:
                print('Copying model for E ...')
                self.update_E(0)
            self.netE.eval()

    # ----------------------------------------
    # load optimizer
    # ----------------------------------------
    def load_optimizers(self):
        load_path_optimizerG = self.opt['path']['pretrained_optimizerG']
        if load_path_optimizerG is not None and self.opt_train['G_optimizer_reuse']:
            print('Loading optimizerG [{:s}] ...'.format(load_path_optimizerG))
            self.load_optimizer(load_path_optimizerG, self.G_optimizer)

    # ----------------------------------------
    # save model / optimizer(optional)
    # ----------------------------------------
    def save(self, iter_label, seed):
        self.save_network(self.save_dir, self.netG, 'MCP_P2_NoPen_Nobone_{}'.format(seed), iter_label)
        if self.opt_train['E_decay'] > 0:
            self.save_network(self.save_dir, self.netE, 'E', iter_label)
        if self.opt_train['G_optimizer_reuse']:
            self.save_optimizer(self.save_dir, self.G_optimizer, 'optimizerG', iter_label)

    # ----------------------------------------
    # define loss
    # ----------------------------------------
    def define_loss(self):
        G_lossfn_type = self.opt_train['G_lossfn_type']
        if G_lossfn_type == 'l1':
            self.G_lossfn = nn.L1Loss().to(self.device)
            self.G_lossfn2 = nn.MSELoss().to(self.device)
        elif G_lossfn_type == 'l2':
            self.G_lossfn = nn.MSELoss().to(self.device)
        elif G_lossfn_type == 'l2sum':
            self.G_lossfn = nn.MSELoss(reduction='sum').to(self.device)
        else:
            raise NotImplementedError('Loss type [{:s}] is not found.'.format(G_lossfn_type))
        self.G_lossfn_weight = self.opt_train['G_lossfn_weight']

    # ----------------------------------------
    # define optimizer
    # ----------------------------------------
    def define_optimizer(self):
        G_optim_params = []
        for k, v in self.netG.named_parameters():
            if v.requires_grad:
                G_optim_params.append(v)
            else:
                print('Params [{:s}] will not optimize.'.format(k))
        self.G_optimizer = Adam(G_optim_params, lr=self.opt_train['G_optimizer_lr'], weight_decay=0)

    # ----------------------------------------
    # define scheduler, only "MultiStepLR"
    # ----------------------------------------
    def define_scheduler(self):
        self.schedulers.append(lr_scheduler.MultiStepLR(self.G_optimizer,
                                                        self.opt_train['G_scheduler_milestones'],
                                                        self.opt_train['G_scheduler_gamma']
                                                        ))

    # 定义一个函数来添加高斯噪声到数据中
    def add_gaussian_noise(self, tensor, mean=0.0, std=0.015):
        noise = torch.randn_like(tensor) * std + mean
        noisy_tensor = tensor + noise
        return noisy_tensor

    def apply_random_mask(self, tensor, dim1, dim2, mask_prob=0.0):

        if not (0 <= mask_prob <= 1):
            raise ValueError("mask_prob  [0, 1] ")


        if mask_prob == 0:
            return tensor


        mask_dim1 = torch.rand(tensor.size(dim1)) < mask_prob

        expanded_mask_dim1 = mask_dim1.unsqueeze(0).unsqueeze(2).unsqueeze(3).expand_as(tensor)

        mask_dim2 = torch.rand(tensor.size(dim2)) < mask_prob

        expanded_mask_dim2 = mask_dim2.unsqueeze(0).unsqueeze(1).unsqueeze(2).expand_as(tensor)


        combined_mask = expanded_mask_dim1 & expanded_mask_dim2
        combined_mask = expanded_mask_dim2

        # 应用掩码到原始张量
        masked_tensor = tensor * combined_mask.float()

        return masked_tensor

    """
    # ----------------------------------------
    # Optimization during training with data
    # Testing/evaluation
    # ----------------------------------------
    """

    # ----------------------------------------
    # feed L/H data
    # ----------------------------------------
    def feed_data(self, data, test=False):
        # (batch, window_size, 54=18+18+9+9)
        self.input_signal = data['input_signal']
        batch, seq_len = self.input_signal.shape[0], self.input_signal.shape[1]
        rotation = self.input_signal[:, :, :22 * 6].reshape(batch, seq_len, 22, 6)
        velocity_rotation = self.input_signal[:, :, 22 * 6:22 * 6 * 2].reshape(batch, seq_len, 22, 6)
        position = self.input_signal[:, :, 22 * 6 * 2:22 * 6 * 2 + 3 * 22].reshape(batch, seq_len, 22, 3)
        velocity_position = self.input_signal[:, :, 22 * 6 * 2 + 3 * 22:].reshape(batch, seq_len, 22, 3)
        self.input_signal = torch.cat((rotation, velocity_rotation, position, velocity_position), dim=3)

        # self.input_signal_hand = data['re_h'][..., :36].reshape(batch, seq_len, -1, self.input_signal.shape[-1])
        self.shape = data['shape'].to(self.device)
        # self.input_signal = torch.concat((self.input_signal.clone(), self.input_signal_hand), dim=2).to(self.device)
        # --------------------------------------
        # self.gt_floor_height = data['floor_height'].to(self.device)
        self.gt_global_orientation = data['rotation_local_full'][:, :, :6].to(self.device)
        self.gt_joint_rotation = data['rotation_local_full'][:, :, 6:].to(self.device)
        # self.gt_joint_position = fk_module(self.gt_global_orientation.reshape(batch * seq_len, -1),
        #                                    self.gt_joint_rotation.reshape(batch * seq_len, -1), self.bm).reshape(batch,
        #                                                                                                          seq_len,
        #                                                                                                          -1)
        self.gt_joint_position = fk_shape_module(self.gt_global_orientation.reshape(batch * seq_len, -1),
                                           self.gt_joint_rotation.reshape(batch * seq_len, -1), self.shape.reshape(batch * seq_len, -1),
                                                 self.bm).reshape(batch, seq_len, -1)
        #skele
        # self.gt_skele = fk_skele_module(self.gt_global_orientation.reshape(batch * seq_len, -1),
        #                                    self.gt_joint_rotation.reshape(batch * seq_len, -1), self.shape.reshape(batch * seq_len, -1),
        #                                          self.bm).reshape(batch, seq_len, -1)
        # if self.opt['netG']['net_type']=='FIDv5':
        #     #skele_directions
        #     self.gt_skele = fk_directions_module(self.gt_global_orientation.reshape(batch * seq_len, -1),
        #                                        self.gt_joint_rotation.reshape(batch * seq_len, -1), self.shape.reshape(batch * seq_len, -1),
        #                                              self.bm).reshape(batch, seq_len, -1)

        self.gt_skele = fk_directions_module(self.gt_global_orientation.reshape(batch * seq_len, -1),
                                             self.gt_joint_rotation.reshape(batch * seq_len, -1),
                                             self.shape.reshape(batch * seq_len, -1),
                                             self.bm).reshape(batch, seq_len, -1)

        #Joint range
        joint_range_min, joint_range_max = utils_transform.Joint_range()
        self.max_angle = joint_range_max.to(self.device)
        self.min_angle = joint_range_min.to(self.device)
        # training only
        if not test:
            self.gt_floor_contact = data['foot_contact'].to(self.device)
            self.gt_global_root_trans = data['pos_pelvis_gt'].to(self.device)
            # training only

            if 1:  #tianjia noise
                tmp = self.input_signal.clone()
                # masked_tmp = self.apply_random_mask(tmp, 1, 3, mask_prob=self.opt['netG']['mask'])
                # self.input_signal = self.add_gaussian_noise(masked_tmp)
                self.input_signal = self.add_gaussian_noise(tmp)

        # testing only
        if test:
            self.gt_global_head_trans = data['global_head_trans'].to(self.device)
            self.gt_body_param_list = data['body_param_list']
            for k, v in self.gt_body_param_list.items():
                self.gt_body_param_list[k] = v.squeeze().to(self.device)

    # ----------------------------------------
    # feed L to netG
    # ----------------------------------------
    def netG_forward(self):
        # Predictions = self.netG(self.input_signal)
        self.predictions = self.netG(self.input_signal)


    # ----------------------------------------
    # update parameters and get loss
    # ----------------------------------------
    def optimize_parameters(self, current_step):

        self.netG_forward()
        loss = 0
        batch, seq_len, _ = self.predictions['pred_joint_position'][-1].shape

        for i in range(len(self.predictions['pred_global_orientation'])):
            global_orientation_loss = self.G_lossfn(self.predictions['pred_global_orientation'][i],
                                                    self.gt_global_orientation)
            self.log_dict[f'global_orientation_loss_{i}'] = global_orientation_loss.item()
            loss += global_orientation_loss * 0.1

        for i in range(len(self.predictions['pred_joint_rotation'])):
            rotation_error_rate = 1
            joint_rotation_loss = self.G_lossfn(self.predictions['pred_joint_rotation'][i],
                                                self.gt_joint_rotation) * rotation_error_rate
            self.log_dict[f'joint_rotation_loss_{i}'] = joint_rotation_loss.item()
            loss += joint_rotation_loss

        for i in range(len(self.predictions['pred_joint_position'])):
            pose_error_rate = 2
            joint_position_loss = self.G_lossfn(self.predictions['pred_joint_position'][i][:, :, :22 * 3],
                                                self.gt_joint_position[:, :, :22 * 3]) * pose_error_rate
            loss += joint_position_loss
            self.log_dict[f'joint_position_loss_{i}'] = joint_position_loss.item()




        # betas
        for i in range(len(self.predictions['pred_betas'])):
            betas_loss_scale = 1.5     #1.5
            # betas_loss_scale = 0
            betas_loss = self.G_lossfn(
                self.predictions['pred_betas'][i],
                self.shape[:, :]) * betas_loss_scale
            loss += betas_loss
            self.log_dict[f'betas_loss_{i}'] = betas_loss.item()
        #relative pos
        # for i in range(len(self.predictions['pred_relative_position'])):
        #     # relative_pose_error_rate = 1
        #     relative_pose_error_rate = self.model_param['relative_position_loss']
        #     gt_position = self.gt_joint_position[:, :, :22 * 3].reshape(batch, seq_len, 22, -1)
        #     gt_relative_position = (gt_position - gt_position[:, :, [0], :]).reshape(batch, seq_len, -1)
        #     relative_position_loss = self.G_lossfn(self.predictions['pred_relative_position'][i][:, :, :22 * 3],
        #                                         gt_relative_position) * relative_pose_error_rate
        #     loss += relative_position_loss
        #     self.log_dict[f'pred_relative_position{i}'] = relative_position_loss.item()

        # penalty loss
        for i in range(len(self.predictions['pred_joint_rotation'])):
            penalty_error_rate = self.model_param['penalty_loss']
            # joint_range_min,  joint_range_max = utils_transform.Joint_range().to(self.device)
            pred_joint_rotation_penalty = self.predictions['pred_joint_rotation'][i].mean(dim=(0, 1))
            over_limit = torch.clamp(pred_joint_rotation_penalty - self.max_angle, min=0)  # 超出最大值的部分
            under_limit = torch.clamp(self.min_angle - pred_joint_rotation_penalty, min=0)  # 低于最小值的部分
            penalty_loss = (over_limit ** 2 + under_limit ** 2).mean() * penalty_error_rate

            loss += penalty_loss
            self.log_dict[f'pred_penalty{i}'] = penalty_loss.item()

        # skele
        for i in range(len(self.predictions['pred_skele'])):
            skele_error_rate = self.model_param['skele_loss'] * self.model_param['Isbone']
            skele_loss = self.G_lossfn(self.predictions['pred_skele'][i], self.gt_skele) * skele_error_rate
            loss += skele_loss
            self.log_dict[f'pred_skele{i}'] = skele_loss.item()

        self.log_dict['total_loss'] = loss.item()
        self.G_optimizer.zero_grad()
        loss.backward()

        # ------------------------------------
        # clip_grad
        # ------------------------------------
        # `clip_grad_norm` helps prevent the exploding gradient problem.
        G_optimizer_clipgrad = self.opt_train['G_optimizer_clipgrad'] if self.opt_train['G_optimizer_clipgrad'] else 0
        if G_optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=self.opt_train['G_optimizer_clipgrad'],
                                           norm_type=2)

        self.G_optimizer.step()

        if self.opt_train['E_decay'] > 0:
            self.update_E(self.opt_train['E_decay'])

    # ----------------------------------------
    # test / inference
    # ----------------------------------------
    def test(self):
        self.netG.eval()
        self.input_signal = self.input_signal.squeeze()
        self.gt_global_head_trans = self.gt_global_head_trans.squeeze()
        window_size = self.opt['datasets']['test']['window_size']
        pred_frame = -1
        with torch.no_grad():
            if self.input_signal.shape[0] <= window_size:
                pred_global_orientation_list = []
                pred_joint_rotation_list = []
                pred_betas_list = []
                for frame_idx in range(0, self.input_signal.shape[0]):
                    left_pad, right_pad = 0, 0
                    left_pad = window_size - frame_idx-1
                    input_data = self.input_signal[0:frame_idx + 1].clone()
                    input_data_ = np.pad(input_data.cpu(), ((left_pad, right_pad), (0, 0), (0, 0)), 'edge')
                    input_data = torch.from_numpy(input_data_).cuda()
                    outputs = self.netG(input_data.unsqueeze(0))
                    # outputs = self.netG(self.input_signal[0:frame_idx + 1].unsqueeze(0))
                    pred_global_orientation, pred_joint_rotation, pred_betas = outputs['pred_global_orientation'][-1][:, -1], \
                    outputs['pred_joint_rotation'][-1][:, -1], outputs['pred_betas'][-1][:, -1]
                    pred_global_orientation_list.append(pred_global_orientation)
                    pred_joint_rotation_list.append(pred_joint_rotation)
                    pred_betas_list.append(pred_betas)
                pred_global_orientation_tensor = torch.cat(pred_global_orientation_list, dim=0)
                pred_joint_rotation_tensor = torch.cat(pred_joint_rotation_list, dim=0)
                pred_betas_tensor = torch.cat(pred_betas_list, dim=0)
            else:
                input_list_2 = []
                pred_global_orientation_list_1 = []
                pred_joint_rotation_list_1 = []
                pred_betas_list_1 = []
                # input with the frame number less than the window size
                for frame_idx in range(0, window_size):
                    left_pad, right_pad = 0, 0
                    left_pad = window_size - frame_idx-1
                    input_data = self.input_signal[0:frame_idx + 1].clone()
                    input_data_ = np.pad(input_data.cpu(), ((left_pad, right_pad), (0, 0), (0, 0)), 'edge')
                    input_data = torch.from_numpy(input_data_).cuda()
                    outputs = self.netG(input_data.unsqueeze(0))
                    pred_global_orientation, pred_joint_rotation, pred_betas = outputs['pred_global_orientation'][-1][:, -1], \
                    outputs['pred_joint_rotation'][-1][:, -1], outputs['pred_betas'][-1][:, -1]
                    pred_global_orientation_list_1.append(pred_global_orientation)
                    pred_joint_rotation_list_1.append(pred_joint_rotation)
                    pred_betas_list_1.append(pred_betas)
                pred_global_orientation_1 = torch.cat(pred_global_orientation_list_1, dim=0)
                pred_joint_rotation_1 = torch.cat(pred_joint_rotation_list_1, dim=0)
                pred_betas_list_1 = torch.cat(pred_betas_list_1, dim=0)

                for frame_idx in range(window_size, self.input_signal.shape[0]):
                    input_list_2.append(self.input_signal[frame_idx - window_size + 1:frame_idx + 1, ...].unsqueeze(0))
                input_tensor_2 = torch.cat(input_list_2, dim=0)

                # divide into many parts to reduce memory
                part_size = 30
                part_num = (input_tensor_2.shape[0] - 1) // part_size + 1
                pred_global_orientation_list = [pred_global_orientation_1]
                pred_joint_rotation_list = [pred_joint_rotation_1]
                pred_betas_list = [pred_betas_list_1]
                for part_idx in range(part_num):
                    outputs = self.netG(
                        input_tensor_2[part_size * part_idx:min(part_size * (part_idx + 1), input_tensor_2.shape[0])])
                    pred_global_orientation_this_part, pred_joint_rotation_this_part,  pred_betas_this_part= \
                    outputs['pred_global_orientation'][-1][:, -1], outputs['pred_joint_rotation'][-1][:, -1], \
                        outputs['pred_betas'][-1][:, -1]
                    pred_global_orientation_list.append(pred_global_orientation_this_part)
                    pred_joint_rotation_list.append(pred_joint_rotation_this_part)
                    pred_betas_list.append(pred_betas_this_part)
                pred_global_orientation_tensor = torch.cat(pred_global_orientation_list, dim=0)
                pred_joint_rotation_tensor = torch.cat(pred_joint_rotation_list, dim=0)
                pred_betas_tensor = torch.cat(pred_betas_list, dim=0)

        self.pred_global_orientation = pred_global_orientation_tensor
        self.pred_joint_rotation = pred_joint_rotation_tensor
        self.pred_betas = pred_betas_tensor
        self.pred = torch.cat([pred_global_orientation_tensor, pred_joint_rotation_tensor], dim=-1).to(self.device)
        predicted_angle = utils_transform.sixd2aa(self.pred[:, :132].reshape(-1, 6).detach()).reshape(
            self.pred[:, :132].shape[0], -1).float()

        # Calculate global translation
        T_head2world = self.gt_global_head_trans.clone()
        t_head2world = T_head2world[:, :3, 3].clone()
        body_pose_local = self.bm(**{'pose_body': predicted_angle[..., 3:66], 'root_orient': predicted_angle[..., :3], 'betas': self.pred_betas})
        position_global_full_local = body_pose_local.Jtr[:, :22, :]
        t_head2root = position_global_full_local[:, 15, :]
        t_root2world = -t_head2root + t_head2world.cuda()

        self.predicted_body = self.bm(
            **{'pose_body': predicted_angle[..., 3:66], 'root_orient': predicted_angle[..., :3], 'trans': t_root2world, 'betas': self.pred_betas})
        self.predicted_vertex = self.predicted_body.v
        self.predicted_position = self.predicted_body.Jtr[:, :22, :]
        self.predicted_angle = predicted_angle
        self.predicted_translation = t_root2world

        self.gt_body = self.bm(
            **{k: v for k, v in self.gt_body_param_list.items() if k in ['pose_body', 'trans', 'root_orient', 'betas']})
        self.gt_position = self.gt_body.Jtr[:, :22, :]
        self.gt_vertex = self.gt_body.v
        self.gt_local_angle = self.gt_body_param_list['pose_body']
        self.gt_global_translation = self.gt_body_param_list['trans']
        self.gt_global_orientation = self.gt_body_param_list['root_orient']
        self.gt_betas = self.gt_body_param_list['betas']

        self.netG.train()

    # ----------------------------------------
    # get log_dict
    # ----------------------------------------
    def current_log(self):
        return self.log_dict

    # ----------------------------------------
    # get L, E, H batch images
    # ----------------------------------------
    def current_prediction(self, ):
        body_parms = OrderedDict()
        body_parms['pose_body'] = self.predicted_angle[..., 3:66]
        body_parms['root_orient'] = self.predicted_angle[..., :3]
        body_parms['trans'] = self.predicted_translation
        body_parms['position'] = self.predicted_position
        body_parms['body'] = self.predicted_body
        body_parms['vertex'] = self.predicted_vertex
        body_parms['betas'] = self.pred_betas
        return body_parms

    def current_gt(self, ):
        body_parms = OrderedDict()
        body_parms['pose_body'] = self.gt_local_angle
        body_parms['root_orient'] = self.gt_global_orientation
        body_parms['trans'] = self.gt_global_translation
        body_parms['position'] = self.gt_position
        body_parms['body'] = self.gt_body
        # body_parms['floor_height'] = self.gt_floor_height
        body_parms['vertex'] = self.gt_vertex
        body_parms['betas'] = self.gt_betas
        return body_parms

    """
    # ----------------------------------------
    # Information of netG
    # ----------------------------------------
    """

    # ----------------------------------------
    # print network
    # ----------------------------------------
    def print_network(self):
        msg = self.describe_network(self.netG)
        print(msg)

    # ----------------------------------------
    # print params
    # ----------------------------------------
    def print_params(self):
        msg = self.describe_params(self.netG)
        print(msg)

    # ----------------------------------------
    # network information
    # ----------------------------------------
    def info_network(self):
        msg = self.describe_network(self.netG)
        return msg

    # ----------------------------------------
    # params information
    # ----------------------------------------
    def info_params(self):
        msg = self.describe_params(self.netG)
        return msg
