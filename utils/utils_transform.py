import numpy as np
from torch.nn import functional as F
from human_body_prior.tools import tgm_conversion as tgm
from human_body_prior.tools.rotation_tools import aa2matrot, local2global_pose, matrot2aa

import torch


def bgs(d6s):
    d6s = d6s.reshape(-1, 2, 3).permute(0, 2, 1)
    bsz = d6s.shape[0]
    b1 = F.normalize(d6s[:,:,0], p=2, dim=1)
    a2 = d6s[:,:,1]
    c = torch.bmm(b1.view(bsz,1,-1),a2.view(bsz,-1,1)).view(bsz,1)*b1
    b2 = F.normalize(a2-c,p=2,dim=1)
    b3=torch.cross(b1,b2,dim=1)
    return torch.stack([b1,b2,b3],dim=-1)

def matrot2sixd(pose_matrot):
    '''
    :param pose_matrot: Nx3x3
    :return: pose_6d: Nx6
    '''
    pose_6d = torch.cat([pose_matrot[:,:3,0], pose_matrot[:,:3,1]], dim=1)
    return pose_6d


def aa2sixd(pose_aa):
    '''
    :param pose_aa Nx3
    :return: pose_6d: Nx6
    '''
    pose_matrot = aa2matrot(pose_aa)
    pose_6d = matrot2sixd(pose_matrot)
    return pose_6d

def sixd2matrot(pose_6d):
    '''
    :param pose_6d: Nx6
    :return: pose_matrot: Nx3x3
    '''
    rot_vec_1 = pose_6d[:,:3]
    rot_vec_2 = pose_6d[:,3:6]
    rot_vec_3 = torch.cross(rot_vec_1, rot_vec_2)
    pose_matrot = torch.stack([rot_vec_1,rot_vec_2,rot_vec_3],dim=-1)
    return pose_matrot

def sixd2aa(pose_6d, batch = False):
    '''
    :param pose_6d: Nx6
    :return: pose_aa: Nx3
    '''
    if batch:
        B,J,C = pose_6d.shape
        pose_6d = pose_6d.reshape(-1,6)
    pose_matrot = sixd2matrot(pose_6d)
    pose_aa = matrot2aa(pose_matrot)
    if batch:
        pose_aa = pose_aa.reshape(B,J,3)
    return pose_aa

def sixd2quat(pose_6d):
    '''
    :param pose_6d: Nx6
    :return: pose_quaternion: Nx4
    '''
    pose_mat = sixd2matrot(pose_6d)
    pose_mat_34 = torch.cat((pose_mat, torch.zeros(pose_mat.size(0), pose_mat.size(1), 1)), dim=-1)
    pose_quaternion = tgm.rotation_matrix_to_quaternion(pose_mat_34)
    return pose_quaternion

def quat2aa(pose_quat):
    '''
    :param pose_quat: Nx4
    :return: pose_aa: Nx3
    '''
    return tgm.quaternion_to_angle_axis(pose_quat)

def Joint_range():
    pelvis_0 = [0, 0, 0]
    left_hip_1_min,  left_hip_1_max= [-2.0, -1.0, -1.0], [2.5, 1.0, 1.0]
    right_hip_2_min, right_hip_2_max = [-2.0, -1.0, -1.0], [2.5, 1.0, 1.0]
    spine1_3_min, spine1_3_max = [-0.7, -0.5, -0.7], [0.7, 0.5, 0.7]
    left_knee_4_min, left_knee_4_max = [0, -0.17, -0.17], [3, 0.17, 0.17]
    right_knee_5_min, right_knee_5_max = [0, -0.17, -0.17], [3, 0.17, 0.17]
    spine2_6_min, spine2_6_max = [-0.5, -0.4, -0.5], [0.5, 0.4, 0.5]
    left_ankle_7_min, left_ankle_7_max = [-0.7, -0.5, -0.17], [1.0, 0.5, 0.17]
    right_ankle_8_min, right_ankle_8_max = [-0.7, -0.5, -0.17], [1.0, 0.5, 0.17]
    spine3_9_min, spine3_9_max = [-0.4, -0.3, -0.4], [0.4, 0.3, 0.4]
    left_foot_10_min, left_foot_10_max = [-1.0, -0.17, -0.17], [1.0, 0.17, 0.17]
    right_foot_11_min, right_foot_11_max = [-1.0, -0.17, -0.17], [1.0, 0.17, 0.17]
    neck_12_min, neck_12_max = [-1.2, -0.9, -1.2], [1.2, 0.9, 1.2]
    left_collar_13_min, left_collar_13_max = [-0.5, -0.5, -0.17], [0.5, 0.5, 0.17]
    right_collar_14_min, right_collar_14_max = [-0.5, -0.5, -0.17], [0.5, 0.5, 0.17]
    head_15_min, head_15_max = [-0.7, -0.4, -0.7], [0.7, 0.4, 0.7]
    left_shoulder_16_min, left_shoulder_16_max = [-3.14, -1.8, -1.8], [3.14, 1.8, 1.8]
    right_shoulder_17_min, right_shoulder_17_max = [-3.14, -1.8, -1.8], [3.14, 1.8, 1.8]
    left_elbow_18_min, left_elbow_18_max = [0, -1.8, -0.17], [3.14, 1.8, 0.17]
    right_elbow_19_min, right_elbow_19_max = [0, -1.8, -0.17], [3.14, 1.8, 0.17]
    left_wrist_20_min, left_wrist_20_max = [-1.57, -0.87, -0.17], [1.57, 0.87,  0.17]
    right_wrist_21_min, right_wrist_21_max = [-1.57, -0.87, -0.17], [1.57, 0.87, 0.17]
    left_hand_22_min, left_hand_22_max = [-0.87, -0.87, -0.87], [0.87, 0.87, 0.87]
    right_hand_23_min, right_hand_23_max = [-0.87, -0.87, -0.87], [0.87, 0.87, 0.87]
    min_angle = pelvis_0 + left_hip_1_min + right_hip_2_min + spine1_3_min + left_knee_4_min + right_knee_5_min + spine2_6_min +\
                left_ankle_7_min + right_ankle_8_min + spine3_9_min + left_foot_10_min + right_foot_11_min + neck_12_min + left_collar_13_min + \
                right_collar_14_min + head_15_min + left_shoulder_16_min + right_shoulder_17_min + left_elbow_18_min + right_elbow_19_min + \
                left_wrist_20_min + right_wrist_21_min + left_hand_22_min + right_hand_23_min

    max_angle = pelvis_0 + left_hip_1_max + right_hip_2_max + spine1_3_max + left_knee_4_max + right_knee_5_max + spine2_6_max + \
                left_ankle_7_max + right_ankle_8_max + spine3_9_max + left_foot_10_max + right_foot_11_max + neck_12_max + left_collar_13_max + \
                right_collar_14_max + head_15_max + left_shoulder_16_max + right_shoulder_17_max + left_elbow_18_max + right_elbow_19_max + \
                left_wrist_20_max + right_wrist_21_max + left_hand_22_max + right_hand_23_max

    min_angle = torch.Tensor(min_angle[3:66]).reshape(-1, 3)
    max_angle = torch.Tensor(max_angle[3:66]).reshape(-1, 3)
    min_6d = aa2sixd(min_angle).reshape(-1)
    max_6d = aa2sixd(max_angle).reshape(-1)
    return min_6d, max_6d