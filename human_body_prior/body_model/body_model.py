# -*- coding: utf-8 -*-
#
# Copyright (C) 2019 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG),
# acting on behalf of its Max Planck Institute for Intelligent Systems and the
# Max Planck Institute for Biological Cybernetics. All rights reserved.
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights
# on this computer program. You can only use this computer program if you have closed a license agreement
# with MPG or you get the right to use the computer program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and liable to prosecution.
# Contact: ps-license@tuebingen.mpg.de
#
#
# If you use this code in a research publication please consider citing the following:
#
# Expressive Body Capture: 3D Hands, Face, and Body from a Single Image <https://arxiv.org/abs/1904.05866>
#
#
# Code Developed by:
# Nima Ghorbani <https://nghorbani.github.io/>
#
# 2018.12.13

import numpy as np
import torch
import torch.nn as nn

# from smplx.lbs import lbs
from human_body_prior.body_model.lbs import lbs
import sys
import pickle
import constants

class BodyModel_phy(nn.Module):

    def __init__(self,
                 bm_fname,
                 num_betas=10,
                 num_dmpls=None, dmpl_fname=None,
                 num_expressions=None,
                 use_posedirs=True,
                 model_type=None,
                 dtype=torch.float32,
                 persistant_buffer=False,
                 phy_path = False):

        super(BodyModel_phy, self).__init__()

        '''
        :param bm_fname: path to a SMPL model as pkl file
        :param num_betas: number of shape parameters to include.
        :param device: default on gpu
        :param dtype: float precision of the computations
        :return: verts, trans, pose, betas 
        '''

        self.dtype = dtype


        # -- Load SMPL params --
        if bm_fname.endswith('.npz'):
            smpl_dict = np.load(bm_fname, encoding='latin1')
        else:
            raise ValueError(f'bm_fname must be a .npz file: {bm_fname}')

        # -- Physics --
        with open(phy_path, 'rb') as f:
            physics_data = pickle.load(f)

        # these are supposed for later convenient look up
        self.num_betas = num_betas
        self.num_dmpls = num_dmpls
        self.num_expressions = num_expressions

        npose_params = smpl_dict['posedirs'].shape[2] // 3
        if model_type:
            self.model_type = model_type
        else:
            self.model_type = {12:'flame', 69: 'smpl', 153: 'smplh', 162: 'smplx', 45: 'mano',
                           105: 'animal_horse', 102: 'animal_dog'}[npose_params]

        assert self.model_type in ['smpl', 'smplh', 'smplx', 'mano', 'mano', 'animal_horse', 'animal_dog', 'flame', 'animal_rat'], ValueError(
            'model_type should be in smpl/smplh/smplx/mano.')

        self.use_dmpl = False
        if num_dmpls is not None:
            if dmpl_fname is not None:
                self.use_dmpl = True
            else:
                raise (ValueError('dmpl_fname should be provided when using dmpls!'))

        if self.use_dmpl and self.model_type in ['smplx', 'mano', 'animal_horse', 'animal_dog']: raise (
            NotImplementedError('DMPLs only work with SMPL/SMPLH models for now.'))

        self.use_expression = self.model_type in ['smplx','flame'] and num_expressions is not None

        # Mean template vertices
        self.comp_register('init_v_template', torch.tensor(smpl_dict['v_template'][None], dtype=dtype), persistent=persistant_buffer)

        self.comp_register('f', torch.tensor(smpl_dict['f'].astype(np.int32), dtype=torch.int32), persistent=persistant_buffer)

        num_total_betas = smpl_dict['shapedirs'].shape[-1]
        if num_betas < 1:
            num_betas = num_total_betas

        shapedirs = smpl_dict['shapedirs'][:, :, :num_betas]
        self.comp_register('shapedirs', torch.tensor(shapedirs, dtype=dtype), persistent=persistant_buffer)

        if self.use_expression:
            if smpl_dict['shapedirs'].shape[-1] > 300:
                begin_shape_id = 300
            else:
                begin_shape_id = 10
                num_expressions = smpl_dict['shapedirs'].shape[-1] - 10

            exprdirs = smpl_dict['shapedirs'][:, :, begin_shape_id:(begin_shape_id + num_expressions)]
            self.comp_register('exprdirs', torch.tensor(exprdirs, dtype=dtype), persistent=persistant_buffer)

            expression = torch.tensor(np.zeros((1, num_expressions)), dtype=dtype)
            self.comp_register('init_expression', expression, persistent=persistant_buffer)

        if self.use_dmpl:
            dmpldirs = np.load(dmpl_fname)['eigvec']

            dmpldirs = dmpldirs[:, :, :num_dmpls]
            self.comp_register('dmpldirs', torch.tensor(dmpldirs, dtype=dtype), persistent=persistant_buffer)

        # Regressor for joint locations given shape - 6890 x 24
        self.comp_register('J_regressor', torch.tensor(smpl_dict['J_regressor'], dtype=dtype), persistent=persistant_buffer)

        # Pose blend shape basis: 6890 x 3 x 207, reshaped to 6890*30 x 207
        if use_posedirs:
            posedirs = smpl_dict['posedirs']
            # print(self.model_type, posedirs.shape)
            posedirs = posedirs.reshape([posedirs.shape[0] * 3, -1]).T
            self.comp_register('posedirs', torch.tensor(posedirs, dtype=dtype), persistent=persistant_buffer)
        else:
            self.posedirs = None

        # indices of parents for each joints
        kintree_table = smpl_dict['kintree_table'].astype(np.int32)
        self.comp_register('kintree_table', torch.tensor(kintree_table, dtype=torch.int32), persistent=persistant_buffer)

        # LBS weights
        # weights = np.repeat(smpl_dict['weights'][np.newaxis], batch_size, axis=0)
        weights = smpl_dict['weights']
        self.comp_register('weights', torch.tensor(weights, dtype=dtype), persistent=persistant_buffer)

        self.comp_register('init_trans', torch.zeros((1,3), dtype=dtype), persistent=persistant_buffer)
        # self.register_parameter('trans', nn.Parameter(trans, requires_grad=True))

        # root_orient
        # if self.model_type in ['smpl', 'smplh']:
        self.comp_register('init_root_orient', torch.zeros((1,3), dtype=dtype), persistent=persistant_buffer)

        # pose_body
        if self.model_type in ['smpl', 'smplh', 'smplx']:
            self.comp_register('init_pose_body', torch.zeros((1,63), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type == 'animal_horse':
            self.comp_register('init_pose_body', torch.zeros((1,105), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type == 'flame':
            self.comp_register('init_pose_body', torch.zeros((1,3), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type in ['animal_dog','animal_rat']:
            self.comp_register('init_pose_body', torch.zeros((1,102), dtype=dtype), persistent=persistant_buffer)

        # pose_hand
        if self.model_type in ['smpl']:
            self.comp_register('init_pose_hand', torch.zeros((1,1*3*2), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type in ['smplh', 'smplx']:
            self.comp_register('init_pose_hand', torch.zeros((1,15*3*2), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type in ['mano']:
            self.comp_register('init_pose_hand', torch.zeros((1,15*3), dtype=dtype), persistent=persistant_buffer)

        # face poses
        if self.model_type in ['smplx','flame']:
            self.comp_register('init_pose_jaw', torch.zeros((1,1*3), dtype=dtype), persistent=persistant_buffer)
            self.comp_register('init_pose_eye', torch.zeros((1,2*3), dtype=dtype), persistent=persistant_buffer)

        self.comp_register('init_betas', torch.zeros((1,num_betas), dtype=dtype), persistent=persistant_buffer)

        if self.use_dmpl:
            self.comp_register('init_dmpls', torch.zeros((1,num_dmpls), dtype=dtype), persistent=persistant_buffer)


        # ------------------------------- physics ------------------------------
        self.bodypart_faceid = physics_data['bodypart_faceid']
        self.bodypart_vertexid = physics_data['bodypart_vertexid']

        self.mass = torch.from_numpy(physics_data['mass']).type(torch.float32).unsqueeze(0)
        self.mass_scaling = torch.from_numpy(physics_data['mass_scaling']).type(torch.float32).unsqueeze(0)
        self.volumn = torch.from_numpy(physics_data['volumn']).type(torch.float32).unsqueeze(0)
        self.inertia = torch.from_numpy(physics_data['inertia']).type(torch.float32).unsqueeze(0)

        self.axis = torch.from_numpy(physics_data['h']).type(torch.float32).unsqueeze(0)  # 1,3,75
        self.rotation_parent = physics_data['h_rotation_parents']  # 71

        self.parent_chain_part = physics_data['parent_chain_part']

        self.gravitational_force = torch.tensor([[[0, 0, -9.81]]]).type(torch.float32)  # 1, 1, 3

        self.contact_vertexidx = physics_data['contact_vertexidx']
        self.contact_vertexidxall = physics_data['contact_vertexidxall']

        self.contact_facevertex_idx0 = self.contact_vertexidxall
        self.contact_facevertex_idx1 = physics_data['contact_facevertex_idx1']
        self.contact_facevertex_idx2 = physics_data['contact_facevertex_idx2']
    def compute_massinertia(self, v_shaped, joints_smpl):
        N = v_shaped.size()[0]
        mass = self.mass.clone().repeat(N, 1)
        volume = self.volumn.clone().repeat(N, 1)
        inertia = self.inertia.clone().repeat(N, 1, 1, 1)

        vertices_all = torch.cat([v_shaped, joints_smpl], dim=1)
        for n_b in range(24):
            vertex_list = self.bodypart_vertexid[n_b]
            centroid = torch.mean(vertices_all[:, vertex_list], dim=1, keepdims=True)

            # update volumn
            triangle_list = np.concatenate(self.bodypart_faceid[n_b])
            triangles = (vertices_all[:, triangle_list] - centroid).reshape([-1, 3, 3])  # N*N_face, 3, 3
            volume_triangle = (torch.abs(torch.det(triangles)) / 6).reshape(N, len(triangle_list) // 3)
            volume[:, n_b] = torch.sum(volume_triangle, dim=1)  # in m^3

            # update mass
            mass[:, n_b] = (volume[:, n_b] / self.volumn[:, n_b].clone() - 1) * self.mass[:,
                                                                                n_b].clone() * self.mass_scaling[:,
                                                                                               n_b].clone() + self.mass[
                                                                                                              :,
                                                                                                              n_b].clone()

            # update inertia
            triangles_batch = triangles.reshape([N, len(triangle_list) // 3, 3, 3])  # N, N_face, 3, 3
            triangles_x = triangles_batch[:, :, :, 0]  # N, N_face, 3
            triangles_y = triangles_batch[:, :, :, 1]  # N, N_face, 3
            triangles_z = triangles_batch[:, :, :, 2]  # N, N_face, 3
            inertia[:, n_b, 2, 2] = torch.sum((triangles_x[:, :, 0] ** 2 + triangles_y[:, :, 0] ** 2 + \
                                               triangles_x[:, :, 1] ** 2 + triangles_y[:, :, 1] ** 2 + \
                                               triangles_x[:, :, 2] ** 2 + triangles_y[:, :, 2] ** 2 + \
                                               (triangles_x[:, :, 0] + triangles_x[:, :, 1] + triangles_x[:, :,
                                                                                              2]) ** 2 + (
                                                           triangles_y[:, :, 0] + triangles_y[:, :, 1] + triangles_y[:,
                                                                                                         :, 2]) ** 2) * \
                                              volume_triangle, dim=1)

            inertia[:, n_b, 1, 1] = torch.sum((triangles_x[:, :, 0] ** 2 + triangles_z[:, :, 0] ** 2 + \
                                               triangles_x[:, :, 1] ** 2 + triangles_z[:, :, 1] ** 2 + \
                                               triangles_x[:, :, 2] ** 2 + triangles_z[:, :, 2] ** 2 + \
                                               (triangles_x[:, :, 0] + triangles_x[:, :, 1] + triangles_x[:, :,
                                                                                              2]) ** 2 + (
                                                           triangles_z[:, :, 0] + triangles_z[:, :, 1] + triangles_z[:,
                                                                                                         :, 2]) ** 2) * \
                                              volume_triangle, dim=1)

            inertia[:, n_b, 0, 0] = torch.sum((triangles_y[:, :, 0] ** 2 + triangles_z[:, :, 0] ** 2 + \
                                               triangles_y[:, :, 1] ** 2 + triangles_z[:, :, 1] ** 2 + \
                                               triangles_y[:, :, 2] ** 2 + triangles_z[:, :, 2] ** 2 + \
                                               (triangles_y[:, :, 0] + triangles_y[:, :, 1] + triangles_y[:, :,
                                                                                              2]) ** 2 + (
                                                           triangles_z[:, :, 0] + triangles_z[:, :, 1] + triangles_z[:,
                                                                                                         :, 2]) ** 2) * \
                                              volume_triangle, dim=1)

            inertia[:, n_b, 0, 1] = -torch.sum((triangles_x[:, :, 0] * triangles_y[:, :, 0] + \
                                                triangles_x[:, :, 1] * triangles_y[:, :, 1] + \
                                                triangles_x[:, :, 2] * triangles_y[:, :, 2] + \
                                                (triangles_x[:, :, 0] + triangles_x[:, :, 1] + triangles_x[:, :, 2]) * (
                                                            triangles_y[:, :, 0] + triangles_y[:, :, 1] + triangles_y[:,
                                                                                                          :, 2])) * \
                                               volume_triangle, dim=1)
            inertia[:, n_b, 1, 0] = inertia[:, n_b, 0, 1]

            inertia[:, n_b, 0, 2] = -torch.sum((triangles_x[:, :, 0] * triangles_z[:, :, 0] + \
                                                triangles_x[:, :, 1] * triangles_z[:, :, 1] + \
                                                triangles_x[:, :, 2] * triangles_z[:, :, 2] + \
                                                (triangles_x[:, :, 0] + triangles_x[:, :, 1] + triangles_x[:, :, 2]) * (
                                                            triangles_z[:, :, 0] + triangles_z[:, :, 1] + triangles_z[:,
                                                                                                          :, 2])) * \
                                               volume_triangle, dim=1)
            inertia[:, n_b, 2, 0] = inertia[:, n_b, 0, 2]

            inertia[:, n_b, 1, 2] = -torch.sum((triangles_y[:, :, 0] * triangles_z[:, :, 0] + \
                                                triangles_y[:, :, 1] * triangles_z[:, :, 1] + \
                                                triangles_y[:, :, 2] * triangles_z[:, :, 2] + \
                                                (triangles_y[:, :, 0] + triangles_y[:, :, 1] + triangles_y[:, :, 2]) * (
                                                            triangles_z[:, :, 0] + triangles_z[:, :, 1] + triangles_z[:,
                                                                                                          :, 2])) * \
                                               volume_triangle, dim=1)
            inertia[:, n_b, 2, 1] = inertia[:, n_b, 1, 2]

        inertia = inertia / 20 * mass[:, :, None, None] / volume[:, :, None, None]

        return mass, volume, inertia

    def compute_contact_status(self, vertices, dt, T=16):
        contact_normal = torch.cross(
            vertices[:, self.contact_facevertex_idx1] - vertices[:, self.contact_facevertex_idx0],
            vertices[:, self.contact_facevertex_idx2] - vertices[:, self.contact_facevertex_idx0],
            dim=2)
        contact_normal = contact_normal / torch.norm(contact_normal, dim=2, keepdim=True)

        contact_z = vertices[:, self.contact_facevertex_idx0, 2]

        if T is None:
            vertices_T = vertices[:, self.contact_facevertex_idx0]
            contact_v = (vertices_T[1:] - vertices_T[:-1]) / dt
        else:
            vertices_T = vertices[:, self.contact_facevertex_idx0].reshape([-1, T, 29, 3])
            contact_v = (vertices_T[:, 1:] - vertices_T[:, :-1]) / dt
        return contact_normal, contact_z, contact_v

    def compute_contactJacobian(self, vertices, joints, rotMat_individual, q_dot, dt, T=None):
        # rotMat_individual, B, 72, 3, 3

        N = vertices.shape[0]
        vertices_all = torch.cat([vertices.clone(), joints.clone()], dim=1)
        # compute the axes in world
        world_n = self.axis.clone().repeat(N, 1, 1)

        world_rotation = [rotMat_individual[:, 0]]
        for i in range(71):
            world_rotation.append(rotMat_individual[:, i + 1] @ world_rotation[self.rotation_parent[i]])
            world_n[:, :, i + 4:i + 5] = world_rotation[i] @ world_n[:, :, i + 4:i + 5].clone()

        JcT = []
        Jp_com = torch.zeros([N, 24, 3, 75]).float().to(self.device)
        Jp_com[:, :, 0, 0], Jp_com[:, :, 1, 1], Jp_com[:, :, 2, 2] = 1., 1., 1.
        Jr_com = torch.zeros([N, 24, 3, 75]).float().to(self.device)
        for n_b in range(24):
            # body joint chain
            parent_chain_joint = np.repeat(self.parent_chain_part[n_b], 3)
            parent_chain_j = parent_chain_joint.copy() * 3 + 3
            parent_chain_j[1::3] = parent_chain_j[1::3] + 1
            parent_chain_j[2::3] = parent_chain_j[2::3] + 2

            # compute the contact Jacobian
            for vertex_i in self.contact_vertexidx[n_b]:
                contact_v_i = vertices[:, vertex_i:vertex_i + 1]
                r_v_i = contact_v_i - joints[:, parent_chain_joint]

                JcT_v_i = torch.zeros([N, 3, 75]).float().to(self.device)
                JcT_v_i[:, 0, 0], JcT_v_i[:, 1, 1], JcT_v_i[:, 2, 2] = 1, 1, 1

                JcT_v_i[:, :, parent_chain_j] = torch.cross(world_n[:, :, parent_chain_j], r_v_i.transpose(1, 2), dim=1)
                JcT.append(JcT_v_i)

            # compute the Generalized mass
            # linear term
            com_n_b = torch.mean(vertices_all[:, self.bodypart_vertexid[n_b]], dim=1, keepdims=True)  # N, 1, 3
            r_com_n_b = com_n_b - joints[:, parent_chain_joint]
            Jp_com[:, n_b, :, parent_chain_j] = torch.cross(world_n[:, :, parent_chain_j], r_com_n_b.transpose(1, 2),
                                                            dim=1)
            # angular term
            Jr_com[:, n_b, :, parent_chain_j] = world_n[:, :, parent_chain_j]

        JcT = torch.stack(JcT, dim=1)
        return JcT

    def compute_Euler_Lagrange(self, mass, inertia, vertices, joints, rotMat_individual, q_dot, dt, T=None):
        # rotMat_individual, B, 72, 3, 3

        N = vertices.shape[0]
        vertices_all = torch.cat([vertices.clone(), joints.clone()], dim=1)
        # compute the axes in world
        world_n = self.axis.clone().repeat(N, 1, 1)

        world_rotation = [rotMat_individual[:, 0]]
        for i in range(71):
            world_rotation.append(rotMat_individual[:, i + 1] @ world_rotation[self.rotation_parent[i]])
            world_n[:, :, i + 4:i + 5] = world_rotation[i] @ world_n[:, :, i + 4:i + 5].clone()

        JcT = []
        Jp_com = torch.zeros([N, 24, 3, 75]).float().to(self.device)
        Jp_com[:, :, 0, 0], Jp_com[:, :, 1, 1], Jp_com[:, :, 2, 2] = 1., 1., 1.
        Jr_com = torch.zeros([N, 24, 3, 75]).float().to(self.device)
        for n_b in range(24):
            # body joint chain
            parent_chain_joint = np.repeat(self.parent_chain_part[n_b], 3)
            parent_chain_j = parent_chain_joint.copy() * 3 + 3
            parent_chain_j[1::3] = parent_chain_j[1::3] + 1
            parent_chain_j[2::3] = parent_chain_j[2::3] + 2

            # compute the contact Jacobian
            for vertex_i in self.contact_vertexidx[n_b]:
                contact_v_i = vertices[:, vertex_i:vertex_i + 1]
                r_v_i = contact_v_i - joints[:, parent_chain_joint]

                JcT_v_i = torch.zeros([N, 3, 75]).float().to(self.device)
                JcT_v_i[:, 0, 0], JcT_v_i[:, 1, 1], JcT_v_i[:, 2, 2] = 1, 1, 1

                JcT_v_i[:, :, parent_chain_j] = torch.cross(world_n[:, :, parent_chain_j], r_v_i.transpose(1, 2), dim=1)
                JcT.append(JcT_v_i)

            # compute the Generalized mass
            # linear term
            com_n_b = torch.mean(vertices_all[:, self.bodypart_vertexid[n_b]], dim=1, keepdims=True)  # N, 1, 3
            r_com_n_b = com_n_b - joints[:, parent_chain_joint]
            Jp_com[:, n_b, :, parent_chain_j] = torch.cross(world_n[:, :, parent_chain_j], r_com_n_b.transpose(1, 2),
                                                            dim=1)
            # angular term
            Jr_com[:, n_b, :, parent_chain_j] = world_n[:, :, parent_chain_j]

        Mq_linear = torch.einsum('nbij,nbjk->nbik', Jp_com.transpose(2, 3), Jp_com) * mass.clone()[:, :, None, None]
        world_rotation_joint = torch.stack(world_rotation[2::3], dim=1)
        world_inertia = torch.einsum('nbij,nbjk,nbkm->nbim', world_rotation_joint, inertia,
                                     world_rotation_joint.transpose(2, 3))
        Mq_angular = torch.einsum('nbij,nbjk,nbkm->nbim', Jr_com.transpose(2, 3), world_inertia, Jr_com)

        Mq = Mq_linear.sum(1) + Mq_angular.sum(1)

        # gravitational force
        G = -(torch.einsum('nbij,nbj->nbi', Jp_com.transpose(2, 3),
                           self.gravitational_force.repeat(N, 24, 1)) * mass.clone()[:, :, None]).sum(1)

        # compute C
        # q_dot: N,T-1,75
        # lienar
        if T is None:
            Jp_com_T = Jp_com
            Jp_com_T_dot = (Jp_com_T[1:] - Jp_com_T[:-1]) / dt

            C_linear = torch.einsum('nbij,nbjk->nbik', Jp_com_T[:-1].transpose(2, 3), Jp_com_T_dot) * mass.clone()[
                                                                                                      :-1].unsqueeze(
                2).unsqueeze(3)

            # angular
            Jr_com_T = Jr_com
            Jr_com_T_dot = (Jr_com_T[1:] - Jr_com_T[:-1]) / dt

            C_angular_term1 = torch.einsum('nbij,nbjk,nbkm->nbim', Jr_com_T[:-1].transpose(2, 3), world_inertia[:-1],
                                           Jr_com_T_dot)

            world_angularvelocity_joint_T = torch.einsum('nbij,nbj->nbi', Jr_com_T[:-1],
                                                         q_dot[:, constants.smpl2q].unsqueeze(1).repeat(1, 24, 1))
            world_angularvelocity_joint_skew_T = torch.zeros([N - 1, 24, 3, 3]).float().to(self.device)
            world_angularvelocity_joint_skew_T[:, :, 0, 1], world_angularvelocity_joint_skew_T[:, :, 0,
                                                            2] = -world_angularvelocity_joint_T[:, :,
                                                                  2], world_angularvelocity_joint_T[:, :, 1]
            world_angularvelocity_joint_skew_T[:, :, 1, 0], world_angularvelocity_joint_skew_T[:, :, 1,
                                                            2] = world_angularvelocity_joint_T[:, :,
                                                                 2], -world_angularvelocity_joint_T[:, :, 0]
            world_angularvelocity_joint_skew_T[:, :, 2, 0], world_angularvelocity_joint_skew_T[:, :, 2,
                                                            1] = -world_angularvelocity_joint_T[:, :,
                                                                  1], world_angularvelocity_joint_T[:, :, 0]

            C_angular_term2 = torch.einsum('nbij,nbjk,nbkm,nbm->nbi', Jr_com_T[:-1].transpose(2, 3),
                                           world_angularvelocity_joint_skew_T, world_inertia[:-1],
                                           world_angularvelocity_joint_T)

            C = torch.einsum('nij,nj->ni', (C_linear + C_angular_term1).sum(1),
                             q_dot[:, constants.smpl2q]) + C_angular_term2.sum(1)

        else:
            world_inertia_T = world_inertia.reshape([-1, T, 24, 3, 3])
            Jp_com_T = Jp_com.reshape([-1, T, 24, 3, 75])
            Jp_com_T_dot = (Jp_com_T[:, 1:] - Jp_com_T[:, :-1]) / dt

            C_linear = torch.einsum('ntbij,ntbjk->ntbik', Jp_com_T[:, :-1].transpose(3, 4),
                                    Jp_com_T_dot) * mass.clone().reshape([-1, T, 24, 1, 1])[:, :-1]

            # angular
            Jr_com_T = Jr_com.reshape([-1, T, 24, 3, 75])
            Jr_com_T_dot = (Jr_com_T[:, 1:] - Jr_com_T[:, :-1]) / dt

            C_angular_term1 = torch.einsum('ntbij,ntbjk,ntbkm->ntbim', Jr_com_T[:, :-1].transpose(3, 4),
                                           world_inertia_T[:, :-1], Jr_com_T_dot)

            world_angularvelocity_joint_T = torch.einsum('ntbij,ntbj->ntbi', Jr_com_T[:, :-1],
                                                         q_dot[:, :, constants.smpl2q].unsqueeze(2).repeat(1, 1, 24, 1))
            world_angularvelocity_joint_skew_T = torch.zeros([N // T, T - 1, 24, 3, 3]).float().to(self.device)
            world_angularvelocity_joint_skew_T[:, :, :, 0, 1], world_angularvelocity_joint_skew_T[:, :, :, 0,
                                                               2] = -world_angularvelocity_joint_T[:, :, :,
                                                                     2], world_angularvelocity_joint_T[:, :, :, 1]
            world_angularvelocity_joint_skew_T[:, :, :, 1, 0], world_angularvelocity_joint_skew_T[:, :, :, 1,
                                                               2] = world_angularvelocity_joint_T[:, :, :,
                                                                    2], -world_angularvelocity_joint_T[:, :, :, 0]
            world_angularvelocity_joint_skew_T[:, :, :, 2, 0], world_angularvelocity_joint_skew_T[:, :, :, 2,
                                                               1] = -world_angularvelocity_joint_T[:, :, :,
                                                                     1], world_angularvelocity_joint_T[:, :, :, 0]

            C_angular_term2 = torch.einsum('ntbij,ntbjk,ntbkm,ntbm->ntbi', Jr_com_T[:, :-1].transpose(3, 4),
                                           world_angularvelocity_joint_skew_T, world_inertia_T[:, :-1],
                                           world_angularvelocity_joint_T)

            C = torch.einsum('ntij,ntj->nti', (C_linear + C_angular_term1).sum(2),
                             q_dot[:, :, constants.smpl2q]) + C_angular_term2.sum(2)

        JcT = torch.stack(JcT, dim=1)
        return JcT, Mq, G, C, world_rotation_joint

    def comp_register(self, name, value, persistent=False):
        if sys.version_info[0] > 2:
            self.register_buffer(name, value, persistent)
        else:
            self.register_buffer(name, value)

    def r(self):
        from human_body_prior.tools.omni_tools import copy2cpu as c2c
        return c2c(self.forward().v)

    def forward(self, root_orient=None, pose_body=None, pose_hand=None, pose_jaw=None, pose_eye=None, betas=None,
                trans=None, dmpls=None, expression=None, v_template =None, joints=None, v_shaped=None, return_dict=False,  **kwargs):
        '''

        :param root_orient: Nx3
        :param pose_body:
        :param pose_hand:
        :param pose_jaw:
        :param pose_eye:
        :param kwargs:
        :return:
        '''
        batch_size = 1
        # compute batchsize by any of the provided variables
        for arg in [root_orient,pose_body,pose_hand,pose_jaw,pose_eye,betas,trans, dmpls,expression, v_template,joints]:
            if arg is not None:
                batch_size = arg.shape[0]
                break

        # assert not (v_template is not None and betas is not None), ValueError('vtemplate and betas could not be used jointly.')
        assert self.model_type in ['smpl', 'smplh', 'smplx', 'mano', 'animal_horse', 'animal_dog', 'flame', 'animal_rat'], ValueError(
            'model_type should be in smpl/smplh/smplx/mano')
        if root_orient is None:  root_orient = self.init_root_orient.expand(batch_size, -1)
        if self.model_type in ['smplh', 'smpl']:
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)
            if pose_hand is None:  pose_hand = self.init_pose_hand.expand(batch_size, -1)
        elif self.model_type == 'smplx':
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)
            if pose_hand is None:  pose_hand = self.init_pose_hand.expand(batch_size, -1)
            if pose_jaw is None:  pose_jaw = self.init_pose_jaw.expand(batch_size, -1)
            if pose_eye is None:  pose_eye = self.init_pose_eye.expand(batch_size, -1)
        elif self.model_type == 'flame':
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)
            if pose_jaw is None:  pose_jaw = self.init_pose_jaw.expand(batch_size, -1)
            if pose_eye is None:  pose_eye = self.init_pose_eye.expand(batch_size, -1)
        elif self.model_type in ['mano',]:
            if pose_hand is None:  pose_hand = self.init_pose_hand.expand(batch_size, -1)
        elif self.model_type in ['animal_horse','animal_dog', 'animal_rat']:
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)

        if pose_hand is None and self.model_type not in ['animal_horse', 'animal_dog', 'animal_rat','flame']:
            pose_hand = self.init_pose_hand.expand(batch_size, -1)

        if trans is None: trans = self.init_trans.expand(batch_size, -1)
        if v_template is None: v_template = self.init_v_template.expand(batch_size, -1,-1)
        if betas is None: betas = self.init_betas.expand(batch_size, -1)

        if self.model_type in ['smplh', 'smpl']:
            full_pose = torch.cat([root_orient, pose_body, pose_hand], dim=-1)
        elif self.model_type == 'smplx':
            full_pose = torch.cat([root_orient, pose_body, pose_jaw, pose_eye, pose_hand], dim=-1)  # orient:3, body:63, jaw:3, eyel:3, eyer:3, handl, handr
        elif self.model_type == 'flame':
            full_pose = torch.cat([root_orient, pose_body, pose_jaw, pose_eye], dim=-1)  # orient:3, body:63, jaw:3, eyel:3, eyer:3, handl, handr
        elif self.model_type in ['mano', ]:
            full_pose = torch.cat([root_orient, pose_hand], dim=-1)
        elif self.model_type in ['animal_horse', 'animal_dog', 'animal_rat']:
            full_pose = torch.cat([root_orient, pose_body], dim=-1)

        if self.use_dmpl:
            if dmpls is None: dmpls = self.init_dmpls.expand(batch_size, -1)
            shape_components = torch.cat([betas, dmpls], dim=-1)
            shapedirs = torch.cat([self.shapedirs, self.dmpldirs], dim=-1)
        elif self.use_expression:
            if expression is None: expression = self.init_expression.expand(batch_size, -1)
            shape_components = torch.cat([betas, expression], dim=-1)
            shapedirs = torch.cat([self.shapedirs, self.exprdirs], dim=-1)
        else:
            shape_components = betas
            shapedirs = self.shapedirs

        verts, Jtr = lbs(betas=shape_components, pose=full_pose, v_template=v_template,
                            shapedirs=shapedirs, posedirs=self.posedirs,
                            J_regressor=self.J_regressor, parents=self.kintree_table[0].long(),
                            lbs_weights=self.weights, joints=joints, v_shaped=v_shaped,
                            dtype=self.dtype)

        Jtr = Jtr + trans.unsqueeze(dim=1)
        verts = verts + trans.unsqueeze(dim=1)

        res = {}
        res['v'] = verts
        res['f'] = self.f
        res['Jtr'] = Jtr  # Todo: ik can be made with vposer
        # res['bStree_table'] = self.kintree_table

        # if self.model_type == 'smpl':
        #     res['pose_body'] = pose_body
        # elif self.model_type == 'smplh':
        #     res['pose_body'] = pose_body
        #     res['pose_hand'] = pose_hand
        # elif self.model_type == 'smplx':
        #     res['pose_body'] = pose_body
        #     res['pose_hand'] = pose_hand
        #     res['pose_jaw'] = pose_jaw
        #     res['pose_eye'] = pose_eye
        # elif self.model_type in ['mano', 'mano']:
        #     res['pose_hand'] = pose_hand
        res['full_pose'] = full_pose

        if not return_dict:
            class result_meta(object):
                pass

            res_class = result_meta()
            for k, v in res.items():
                res_class.__setattr__(k, v)
            res = res_class

        return res

class BodyModel(nn.Module):

    def __init__(self,
                 bm_fname,
                 num_betas=10,
                 num_dmpls=None, dmpl_fname=None,
                 num_expressions=None,
                 use_posedirs=True,
                 model_type=None,
                 dtype=torch.float32,
                 persistant_buffer=False):

        super(BodyModel, self).__init__()

        '''
        :param bm_fname: path to a SMPL model as pkl file
        :param num_betas: number of shape parameters to include.
        :param device: default on gpu
        :param dtype: float precision of the computations
        :return: verts, trans, pose, betas 
        '''

        self.dtype = dtype


        # -- Load SMPL params --
        if bm_fname.endswith('.npz'):
            smpl_dict = np.load(bm_fname, encoding='latin1')
        else:
            raise ValueError(f'bm_fname must be a .npz file: {bm_fname}')

        # these are supposed for later convenient look up
        self.num_betas = num_betas
        self.num_dmpls = num_dmpls
        self.num_expressions = num_expressions

        npose_params = smpl_dict['posedirs'].shape[2] // 3
        if model_type:
            self.model_type = model_type
        else:
            self.model_type = {12:'flame', 69: 'smpl', 153: 'smplh', 162: 'smplx', 45: 'mano',
                           105: 'animal_horse', 102: 'animal_dog'}[npose_params]

        assert self.model_type in ['smpl', 'smplh', 'smplx', 'mano', 'mano', 'animal_horse', 'animal_dog', 'flame', 'animal_rat'], ValueError(
            'model_type should be in smpl/smplh/smplx/mano.')

        self.use_dmpl = False
        if num_dmpls is not None:
            if dmpl_fname is not None:
                self.use_dmpl = True
            else:
                raise (ValueError('dmpl_fname should be provided when using dmpls!'))

        if self.use_dmpl and self.model_type in ['smplx', 'mano', 'animal_horse', 'animal_dog']: raise (
            NotImplementedError('DMPLs only work with SMPL/SMPLH models for now.'))

        self.use_expression = self.model_type in ['smplx','flame'] and num_expressions is not None

        # Mean template vertices
        self.comp_register('init_v_template', torch.tensor(smpl_dict['v_template'][None], dtype=dtype), persistent=persistant_buffer)

        self.comp_register('f', torch.tensor(smpl_dict['f'].astype(np.int32), dtype=torch.int32), persistent=persistant_buffer)

        num_total_betas = smpl_dict['shapedirs'].shape[-1]
        if num_betas < 1:
            num_betas = num_total_betas

        shapedirs = smpl_dict['shapedirs'][:, :, :num_betas]
        self.comp_register('shapedirs', torch.tensor(shapedirs, dtype=dtype), persistent=persistant_buffer)

        if self.use_expression:
            if smpl_dict['shapedirs'].shape[-1] > 300:
                begin_shape_id = 300
            else:
                begin_shape_id = 10
                num_expressions = smpl_dict['shapedirs'].shape[-1] - 10

            exprdirs = smpl_dict['shapedirs'][:, :, begin_shape_id:(begin_shape_id + num_expressions)]
            self.comp_register('exprdirs', torch.tensor(exprdirs, dtype=dtype), persistent=persistant_buffer)

            expression = torch.tensor(np.zeros((1, num_expressions)), dtype=dtype)
            self.comp_register('init_expression', expression, persistent=persistant_buffer)

        if self.use_dmpl:
            dmpldirs = np.load(dmpl_fname)['eigvec']

            dmpldirs = dmpldirs[:, :, :num_dmpls]
            self.comp_register('dmpldirs', torch.tensor(dmpldirs, dtype=dtype), persistent=persistant_buffer)

        # Regressor for joint locations given shape - 6890 x 24
        self.comp_register('J_regressor', torch.tensor(smpl_dict['J_regressor'], dtype=dtype), persistent=persistant_buffer)

        # Pose blend shape basis: 6890 x 3 x 207, reshaped to 6890*30 x 207
        if use_posedirs:
            posedirs = smpl_dict['posedirs']
            # print(self.model_type, posedirs.shape)
            posedirs = posedirs.reshape([posedirs.shape[0] * 3, -1]).T
            self.comp_register('posedirs', torch.tensor(posedirs, dtype=dtype), persistent=persistant_buffer)
        else:
            self.posedirs = None

        # indices of parents for each joints
        kintree_table = smpl_dict['kintree_table'].astype(np.int32)
        self.comp_register('kintree_table', torch.tensor(kintree_table, dtype=torch.int32), persistent=persistant_buffer)

        # LBS weights
        # weights = np.repeat(smpl_dict['weights'][np.newaxis], batch_size, axis=0)
        weights = smpl_dict['weights']
        self.comp_register('weights', torch.tensor(weights, dtype=dtype), persistent=persistant_buffer)

        self.comp_register('init_trans', torch.zeros((1,3), dtype=dtype), persistent=persistant_buffer)
        # self.register_parameter('trans', nn.Parameter(trans, requires_grad=True))

        # root_orient
        # if self.model_type in ['smpl', 'smplh']:
        self.comp_register('init_root_orient', torch.zeros((1,3), dtype=dtype), persistent=persistant_buffer)

        # pose_body
        if self.model_type in ['smpl', 'smplh', 'smplx']:
            self.comp_register('init_pose_body', torch.zeros((1,63), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type == 'animal_horse':
            self.comp_register('init_pose_body', torch.zeros((1,105), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type == 'flame':
            self.comp_register('init_pose_body', torch.zeros((1,3), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type in ['animal_dog','animal_rat']:
            self.comp_register('init_pose_body', torch.zeros((1,102), dtype=dtype), persistent=persistant_buffer)

        # pose_hand
        if self.model_type in ['smpl']:
            self.comp_register('init_pose_hand', torch.zeros((1,1*3*2), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type in ['smplh', 'smplx']:
            self.comp_register('init_pose_hand', torch.zeros((1,15*3*2), dtype=dtype), persistent=persistant_buffer)
        elif self.model_type in ['mano']:
            self.comp_register('init_pose_hand', torch.zeros((1,15*3), dtype=dtype), persistent=persistant_buffer)

        # face poses
        if self.model_type in ['smplx','flame']:
            self.comp_register('init_pose_jaw', torch.zeros((1,1*3), dtype=dtype), persistent=persistant_buffer)
            self.comp_register('init_pose_eye', torch.zeros((1,2*3), dtype=dtype), persistent=persistant_buffer)

        self.comp_register('init_betas', torch.zeros((1,num_betas), dtype=dtype), persistent=persistant_buffer)

        if self.use_dmpl:
            self.comp_register('init_dmpls', torch.zeros((1,num_dmpls), dtype=dtype), persistent=persistant_buffer)

    def comp_register(self, name, value, persistent=False):
        if sys.version_info[0] > 2:
            self.register_buffer(name, value, persistent)
        else:
            self.register_buffer(name, value)

    def r(self):
        from human_body_prior.tools.omni_tools import copy2cpu as c2c
        return c2c(self.forward().v)

    def forward(self, root_orient=None, pose_body=None, pose_hand=None, pose_jaw=None, pose_eye=None, betas=None,
                trans=None, dmpls=None, expression=None, v_template =None, joints=None, v_shaped=None, return_dict=False,  **kwargs):
        '''

        :param root_orient: Nx3
        :param pose_body:
        :param pose_hand:
        :param pose_jaw:
        :param pose_eye:
        :param kwargs:
        :return:
        '''
        batch_size = 1
        # compute batchsize by any of the provided variables
        for arg in [root_orient,pose_body,pose_hand,pose_jaw,pose_eye,betas,trans, dmpls,expression, v_template,joints]:
            if arg is not None:
                batch_size = arg.shape[0]
                break

        # assert not (v_template is not None and betas is not None), ValueError('vtemplate and betas could not be used jointly.')
        assert self.model_type in ['smpl', 'smplh', 'smplx', 'mano', 'animal_horse', 'animal_dog', 'flame', 'animal_rat'], ValueError(
            'model_type should be in smpl/smplh/smplx/mano')
        if root_orient is None:  root_orient = self.init_root_orient.expand(batch_size, -1)
        if self.model_type in ['smplh', 'smpl']:
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)
            if pose_hand is None:  pose_hand = self.init_pose_hand.expand(batch_size, -1)
        elif self.model_type == 'smplx':
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)
            if pose_hand is None:  pose_hand = self.init_pose_hand.expand(batch_size, -1)
            if pose_jaw is None:  pose_jaw = self.init_pose_jaw.expand(batch_size, -1)
            if pose_eye is None:  pose_eye = self.init_pose_eye.expand(batch_size, -1)
        elif self.model_type == 'flame':
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)
            if pose_jaw is None:  pose_jaw = self.init_pose_jaw.expand(batch_size, -1)
            if pose_eye is None:  pose_eye = self.init_pose_eye.expand(batch_size, -1)
        elif self.model_type in ['mano',]:
            if pose_hand is None:  pose_hand = self.init_pose_hand.expand(batch_size, -1)
        elif self.model_type in ['animal_horse','animal_dog', 'animal_rat']:
            if pose_body is None:  pose_body = self.init_pose_body.expand(batch_size, -1)

        if pose_hand is None and self.model_type not in ['animal_horse', 'animal_dog', 'animal_rat','flame']:
            pose_hand = self.init_pose_hand.expand(batch_size, -1)

        if trans is None: trans = self.init_trans.expand(batch_size, -1)
        if v_template is None: v_template = self.init_v_template.expand(batch_size, -1,-1)
        if betas is None: betas = self.init_betas.expand(batch_size, -1)

        if self.model_type in ['smplh', 'smpl']:
            full_pose = torch.cat([root_orient, pose_body, pose_hand], dim=-1)
        elif self.model_type == 'smplx':
            full_pose = torch.cat([root_orient, pose_body, pose_jaw, pose_eye, pose_hand], dim=-1)  # orient:3, body:63, jaw:3, eyel:3, eyer:3, handl, handr
        elif self.model_type == 'flame':
            full_pose = torch.cat([root_orient, pose_body, pose_jaw, pose_eye], dim=-1)  # orient:3, body:63, jaw:3, eyel:3, eyer:3, handl, handr
        elif self.model_type in ['mano', ]:
            full_pose = torch.cat([root_orient, pose_hand], dim=-1)
        elif self.model_type in ['animal_horse', 'animal_dog', 'animal_rat']:
            full_pose = torch.cat([root_orient, pose_body], dim=-1)

        if self.use_dmpl:
            if dmpls is None: dmpls = self.init_dmpls.expand(batch_size, -1)
            shape_components = torch.cat([betas, dmpls], dim=-1)
            shapedirs = torch.cat([self.shapedirs, self.dmpldirs], dim=-1)
        elif self.use_expression:
            if expression is None: expression = self.init_expression.expand(batch_size, -1)
            shape_components = torch.cat([betas, expression], dim=-1)
            shapedirs = torch.cat([self.shapedirs, self.exprdirs], dim=-1)
        else:
            shape_components = betas
            shapedirs = self.shapedirs

        verts, Jtr = lbs(betas=shape_components, pose=full_pose, v_template=v_template,
                            shapedirs=shapedirs, posedirs=self.posedirs,
                            J_regressor=self.J_regressor, parents=self.kintree_table[0].long(),
                            lbs_weights=self.weights, joints=joints, v_shaped=v_shaped,
                            dtype=self.dtype)

        Jtr = Jtr + trans.unsqueeze(dim=1)
        verts = verts + trans.unsqueeze(dim=1)

        res = {}
        res['v'] = verts
        res['f'] = self.f
        res['Jtr'] = Jtr  # Todo: ik can be made with vposer
        # res['bStree_table'] = self.kintree_table

        # if self.model_type == 'smpl':
        #     res['pose_body'] = pose_body
        # elif self.model_type == 'smplh':
        #     res['pose_body'] = pose_body
        #     res['pose_hand'] = pose_hand
        # elif self.model_type == 'smplx':
        #     res['pose_body'] = pose_body
        #     res['pose_hand'] = pose_hand
        #     res['pose_jaw'] = pose_jaw
        #     res['pose_eye'] = pose_eye
        # elif self.model_type in ['mano', 'mano']:
        #     res['pose_hand'] = pose_hand
        res['full_pose'] = full_pose

        if not return_dict:
            class result_meta(object):
                pass

            res_class = result_meta()
            for k, v in res.items():
                res_class.__setattr__(k, v)
            res = res_class

        return res


