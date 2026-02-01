import os
import torch.utils.data
from torch.nn.functional import relu
from torch.nn.utils.rnn import *
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import *

class RNN(torch.nn.Module):
    r"""
    An RNN net including a linear input layer, an RNN, and a linear output layer.
    """
    def __init__(self, input_size: int, output_size: int, hidden_size: int, num_rnn_layer: int,
                 rnn_type='lstm', bidirectional=False, dropout=0., load_weight_file: str = None):
        r"""
        Init an RNN.

        :param input_size: Input size.
        :param output_size: Output size.
        :param hidden_size: Hidden size for RNN.
        :param num_rnn_layer: Number of RNN layers.
        :param rnn_type: Select from 'rnn', 'lstm', 'gru'.
        :param bidirectional: Whether if the RNN is bidirectional.
        :param dropout: Dropout after the input linear layer and in the rnn.
        :param load_weight_file: If not None and exists, weights will be loaded.
        """
        super().__init__()
        self.rnn = getattr(torch.nn, rnn_type.upper())(hidden_size, hidden_size, num_rnn_layer,
                                                       bidirectional=bidirectional, dropout=dropout)
        self.linear1 = torch.nn.Linear(input_size, hidden_size)
        self.linear2 = torch.nn.Linear(hidden_size * (2 if bidirectional else 1), output_size)
        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity()

        # if load_weight_file and os.path.exists(load_weight_file):
        #     self.load_state_dict(torch.load(load_weight_file))
        #     self.eval()

    def forward(self, x, init=None):
        r"""
        Forward.

        :param x: A list in length [batch_size] which contains tensors in shape [num_frames, input_size].
        :param init: Initial hidden states.
        :return: A list in length [batch_size] which contains tensors in shape [num_frames, output_size].
        """
        length = [_.shape[0] for _ in x]
        x = self.dropout(relu(self.linear1(pad_sequence(x))))
        x = self.rnn(pack_padded_sequence(x, length, enforce_sorted=False), init)[0]
        x = self.linear2(pad_packed_sequence(x)[0])
        tmp = torch.stack([x[:l, i].clone() for i, l in enumerate(length)])
        return tmp


class RNNWithInit(RNN):
    r"""
    RNN with the initial hidden states regressed from the first output.
    """
    def __init__(self, input_size: int, output_size: int, hidden_size: int, num_rnn_layer: int,
                 rnn_type='lstm', bidirectional=False, dropout=0., load_weight_file: str = None):
        r"""
        Init an RNNWithInit net.

        :param input_size: Input size.
        :param output_size: Output size.
        :param hidden_size: Hidden size for RNN.
        :param num_rnn_layer: Number of RNN layers.
        :param rnn_type: Select from 'rnn', 'lstm', 'gru'.
        :param bidirectional: Whether if the RNN is bidirectional.
        :param dropout: Dropout after the input linear layer and in the rnn.
        :param load_weight_file: If not None and exists, weights will be loaded.
        """
        assert rnn_type == 'lstm' and bidirectional is False
        super().__init__(input_size, output_size, hidden_size, num_rnn_layer, rnn_type, bidirectional, dropout)

        self.init_net = torch.nn.Sequential(
            torch.nn.Linear(output_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, hidden_size * num_rnn_layer),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size * num_rnn_layer, 2 * (2 if bidirectional else 1) * num_rnn_layer * hidden_size)
        )

        # if load_weight_file and os.path.exists(load_weight_file):
        #     self.load_state_dict(torch.load(load_weight_file))
        #     self.eval()

    def forward(self, x, _=None):
        r"""
        Forward.

        :param x: A list in length [batch_size] which contains 2-tuple
                  (Tensor[num_frames, input_size], Tensor[output_size]).
        :param _: Not used.
        :return: A list in length [batch_size] which contains tensors in shape [num_frames, output_size].
        """
        # x, x_init = list(zip(*x))
        x_init = x[..., :15]
        nd, nh = self.rnn.num_layers * (2 if self.rnn.bidirectional else 1), self.rnn.hidden_size
        # h, c = self.init_net(torch.stack(x_init)).view(-1, 2, nd, nh).permute(1, 2, 0, 3)
        h, c = self.init_net(x_init).view(-1, 2, nd, nh).permute(1, 2, 0, 3)
        return super(RNNWithInit, self).forward(x, (h, c))


class RNN_dyP(nn.Module):
    def __init__(self, n_input, n_output, n_hidden, n_rnn_layer=2, bidirectional=False, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(n_hidden, n_hidden, n_rnn_layer, bidirectional=bidirectional, batch_first=False)
        self.linear1 = nn.Linear(n_input, n_hidden)
        self.linear2 = nn.Linear(n_hidden * (2 if bidirectional else 1), n_output)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, h=None):
        length = [_.shape[0] for _ in x]
        x = self.dropout(F.relu(self.linear1(pad_sequence(x))))
        x = self.rnn(pack_padded_sequence(x, length, enforce_sorted=False), h)[0]
        x = self.linear2(pad_packed_sequence(x)[0])
        return [x[:l, i].clone() for i, l in enumerate(length)]


class RNNWithInit_dyP(RNN_dyP):
    def __init__(self, n_input: int, n_output: int, n_hidden: int, n_init: int, n_rnn_layer: int
                 , bidirectional=False, dropout=0.2):
        super().__init__(n_input, n_output, n_hidden, n_rnn_layer, bidirectional, dropout)
        self.n_rnn_layer = n_rnn_layer
        self.n_hidden = n_hidden
        self.init_net = torch.nn.Sequential(
            torch.nn.Linear(n_init, n_hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(n_hidden, n_hidden * n_rnn_layer),
            torch.nn.ReLU(),
            torch.nn.Linear(n_hidden * n_rnn_layer, 2 * (2 if bidirectional else 1) * n_rnn_layer * n_hidden)
        )

    def forward(self, x, _=None):
        x, x_init = x
        nd, nh = self.rnn.num_layers * (2 if self.rnn.bidirectional else 1), self.rnn.hidden_size
        h, c = self.init_net(x_init).view(-1, 2, nd, nh).permute(1, 2, 0, 3)
        return super(RNNWithInit_dyP, self).forward(x, (h, c))



class SubPoser(nn.Module):
    def __init__(self, n_input, v_output, p_output, n_hidden, num_layer, dropout, extra_dim=0):
        super(SubPoser, self).__init__()

        self.extra_dim = extra_dim
        self.rnn1 = RNNWithInit_dyP(n_init=v_output, n_input=n_input - extra_dim,
                                n_hidden=n_hidden, n_output=v_output,
                                n_rnn_layer=num_layer, dropout=dropout)
        self.rnn2 = RNNWithInit_dyP(n_init=p_output, n_input=n_input + v_output,
                                n_hidden=n_hidden, n_output=p_output,
                                n_rnn_layer=num_layer, dropout=dropout)

    def forward(self, x, v_init, p_init):
        if self.extra_dim != 0:
            x_v = [_[:, :-self.extra_dim] for _ in x]  # remove glb information when predict local part velocity
            v = self.rnn1((x_v, v_init))
        else:
            v = self.rnn1((x, v_init))
        p = self.rnn2(([torch.cat(_, dim=-1) for _ in zip(x, v)], p_init))
        return v, p


import math
import numpy as np
class SkeletonConv(nn.Module):
    def __init__(
        self,
        param,
        neighbor_list,
        kernel_size,
        in_channels_per_joint,
        out_channels_per_joint,
        joint_num,
        in_offset_channel,
        padding,
        stride,
        device,
        add_offset=True,
    ):
        super().__init__()

        self.param = param
        self.add_offset = add_offset
        self.device = device
        self.padding = padding
        self.stride = stride
        self._padding_repeated_twice = (padding, padding)
        self.padding_mode = "reflect"

        in_channels = in_channels_per_joint * joint_num
        out_channels = out_channels_per_joint * joint_num
        self.in_channels_per_joint = in_channels_per_joint
        self.out_channels_per_joint = out_channels_per_joint
        if in_channels % joint_num != 0 or out_channels % joint_num != 0:
            raise Exception(
                "in_channels and out_channels must be divisible by joint_num"
            )

        # expanded points use channels instead of joints
        self.expanded_neighbor_list = create_expanded_neighbor_list(
            neighbor_list, self.in_channels_per_joint
        )

        # use a separated matrix multiplication for the offsets
        # (less computation needed than doing convolution with rotations + offsets)
        self.offset_enc = SkeletonLinear(
            param,
            neighbor_list,
            in_offset_channel * joint_num,
            out_channels,
            device,
        )

        # weight is a matrix of size (out_channels, in_channels, kernel_size) containing the
        # convolution parameters learned from the data in a temporal window of kernel_size
        self.weight = torch.zeros(out_channels, in_channels, kernel_size).to(
            self.device
        )
        self.bias = torch.zeros(out_channels).to(self.device)
        # mask is a matrix of size (out_channels, in_channels, kernel_size) containing
        # which channels of the input affect the output (repeated in the dim=2)
        self.mask = torch.zeros_like(self.weight).to(self.device)

        self.description = (
            "SkeletonConv(in_channels_per_joint={}, out_channels_per_joint={}, kernel_size={}, "
            "joint_num={}, stride={}, padding={})".format(
                in_channels_per_joint,
                out_channels_per_joint,
                kernel_size,
                joint_num,
                stride,
                padding,
            )
        )

        self.reset_parameters()

    def reset_parameters(self):
        for i, neighbor in enumerate(self.expanded_neighbor_list):
            """Use temporary variable to avoid assign to copy of slice, which might lead to un expected result"""
            tmp = torch.zeros_like(
                self.weight[
                    self.out_channels_per_joint
                    * i : self.out_channels_per_joint
                    * (i + 1),
                    neighbor,
                    ...,
                ]
            )
            self.mask[
                self.out_channels_per_joint * i : self.out_channels_per_joint * (i + 1),
                neighbor,
                ...,
            ] = 1
            nn.init.kaiming_uniform_(tmp, a=math.sqrt(5))
            self.weight[
                self.out_channels_per_joint * i : self.out_channels_per_joint * (i + 1),
                neighbor,
                ...,
            ] = tmp
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(
                self.weight[
                    self.out_channels_per_joint
                    * i : self.out_channels_per_joint
                    * (i + 1),
                    neighbor,
                    ...,
                ]
            )
            bound = 1 / math.sqrt(fan_in)
            tmp = torch.zeros_like(
                self.bias[
                    self.out_channels_per_joint
                    * i : self.out_channels_per_joint
                    * (i + 1)
                ]
            )
            nn.init.uniform_(tmp, -bound, bound)
            self.bias[
                self.out_channels_per_joint * i : self.out_channels_per_joint * (i + 1)
            ] = tmp

        self.weight = nn.Parameter(self.weight)
        self.mask = nn.Parameter(self.mask, requires_grad=False)
        self.bias = nn.Parameter(self.bias)

    def set_offset(self, offset):
        self.offset = offset.reshape(offset.shape[0], -1)

    def forward(self, input):
        # pytorch is channel first:
        # weights = (out_channels, in_channels, kernel1D_size)
        weight_masked = self.weight * self.mask
        res = F.conv1d(
            F.pad(input, self._padding_repeated_twice, mode=self.padding_mode),
            weight_masked,
            self.bias,
            self.stride,
            padding=0,
            dilation=1,
            groups=1,
        )

        if self.add_offset:
            # https://github.com/DeepMotionEditing/deep-motion-editing/issues/89
            offset_res = self.offset_enc(self.offset)
            bz = res.shape[0]
            res += offset_res[:bz]
        return res


class SkeletonLinear(nn.Module):
    def __init__(
        self,
        param,
        neighbor_list,
        in_channels,
        out_channels,
        device,
    ):
        super().__init__()

        self.param = param
        self.device = device

        joint_num = len(neighbor_list)
        # out_channels is alaways twice in_channels because every time we pool
        # each new joint represents two old joints
        self.in_channels_per_joint = in_channels // joint_num
        self.out_channels_per_joint = out_channels // joint_num
        # if (
        #     in_channels % joint_num != 0
        #     or out_channels % joint_num != 0
        # ):
        #     raise Exception(
        #         "in_channels and out_channels must be divisible by joint_num"
        #     )

        # expanded points use channels instead of joints
        self.expanded_neighbor_list = create_expanded_neighbor_list(
            neighbor_list, self.in_channels_per_joint
        )

        # weight is a matrix of size (out_channels, in_channels) containing the
        # convolution parameters learned from the data
        self.weight = torch.zeros(out_channels, in_channels).to(self.device)
        # mask is a matrix of size (out_channels, in_channels) containing
        # which channels of the input affect the output
        self.mask = torch.zeros_like(self.weight).to(self.device)
        self.bias = nn.Parameter(torch.Tensor(out_channels).to(self.device))

        self.reset_parameters()

    def reset_parameters(self):
        for i, neighbor in enumerate(self.expanded_neighbor_list):
            tmp = torch.zeros_like(
                self.weight[
                    i
                    * self.out_channels_per_joint : (i + 1)
                    * self.out_channels_per_joint,
                    neighbor,
                ]
            )
            self.mask[
                i * self.out_channels_per_joint : (i + 1) * self.out_channels_per_joint,
                neighbor,
            ] = 1
            nn.init.kaiming_uniform_(tmp, a=math.sqrt(5))
            self.weight[
                i * self.out_channels_per_joint : (i + 1) * self.out_channels_per_joint,
                neighbor,
            ] = tmp

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

        self.weight = nn.Parameter(self.weight)
        self.mask = nn.Parameter(self.mask, requires_grad=False)

    def forward(self, input):
        weight_masked = self.weight * self.mask
        output = F.linear(input, weight_masked, self.bias)
        output = output.reshape(output.shape + (1,))
        return output


def create_pooling_list(parents, add_displacement=False):
    # vertices degree
    degrees, direct_neighbors = create_degree_list(parents)

    # collapse_joints contains the indices of joints that will be collapsed
    collapse_joints = find_collapse_joints(degrees, direct_neighbors)
    # self.pooling_list contains merged joints, the i-th element is the
    # i-th new joint after pooling, and the indices in the list are the collapsed joints
    pooling_list = []
    old_to_new = {}  # old_to_new[old_joint] = new_joint
    new_to_old = {}  # new_to_old[new_joint] = old_joint
    for old_j in range(len(parents)):
        if old_j not in collapse_joints:
            # new joint
            new_j = len(pooling_list)
            pooling_list.append([old_j])
            old_to_new[old_j] = new_j
            new_to_old[new_j] = old_j
    # add collapsed joints to new joints lists
    for old_j in range(len(parents)):
        if old_j in collapse_joints:
            for neighbor in direct_neighbors[old_j]:
                if neighbor != old_j and neighbor != len(
                    parents
                ):  # not itself or displacement
                    pooling_list[old_to_new[neighbor]].append(old_j)

    # construct new parents
    new_parents = []
    for i in range(len(pooling_list)):
        old_index = new_to_old[i]
        old_parent = parents[old_index]
        while not old_parent in old_to_new:
            old_parent = parents[old_parent]
        new_parents.append(old_to_new[old_parent])

    # add displacement
    if add_displacement:
        pooling_list.append([])
        for i in range(len(parents)):  # all joints use displacement in the unpooling
            pooling_list[-1].append(i)

    return pooling_list, new_parents


class SkeletonPool(nn.Module):
    def __init__(self, parents, channels_per_edge, device):
        super().__init__()

        self.device = device
        self.channels_per_edge = channels_per_edge

        self.pooling_list, self.new_parents = create_pooling_list(parents)

        self.description = "SkeletonPool(in_joints_num={}, out_joints_num={})".format(
            len(parents), len(self.pooling_list)
        )

        # rows: new joints, columns: old joints
        self.weight = torch.zeros(
            len(self.pooling_list) * channels_per_edge,
            len(parents) * channels_per_edge,
        ).to(self.device)



        # fill self.weights by recording the connections between old
        # and new joints. i are the indices of the new joint, j are
        # the indices of the old joints
        for i, merged in enumerate(self.pooling_list):
            for j in merged:
                for c in range(channels_per_edge):
                    self.weight[
                        i * channels_per_edge + c, j * channels_per_edge + c
                    ] = 1.0 / len(merged)


        # self.weight = torch.zeros(
        #     132,
        #     21,
        # ).to(self.device)
        self.weight = nn.Parameter(self.weight, requires_grad=False)

    def forward(self, input):
        return torch.matmul(self.weight, input)


class SkeletonUnpool(nn.Module):
    def __init__(self, pooling_list, channels_per_edge, device):
        super().__init__()

        self.device = device

        input_joints_num = len(pooling_list)
        out_joints = set()
        for merged in pooling_list:
            for j in merged:
                out_joints.add(j)
        output_joints_num = len(out_joints)

        self.description = "SkeletonUnpool(in_joints_num={}, out_joints_num={})".format(
            input_joints_num,
            output_joints_num,
        )

        self.weight = torch.zeros(
            output_joints_num * channels_per_edge, input_joints_num * channels_per_edge
        ).to(self.device)

        for i, merged in enumerate(pooling_list):
            for j in merged:
                for c in range(channels_per_edge):
                    self.weight[
                        j * channels_per_edge + c, i * channels_per_edge + c
                    ] = 1.0

        self.weight = nn.Parameter(self.weight, requires_grad=False)

    def forward(self, input):
        return torch.matmul(self.weight, input)


def find_collapse_joints(degrees, direct_neighbors):
    collapse_joints = []
    stack = [(0, -1)]  # start root
    visited = set()
    while len(stack) > 0:
        (curr, parent) = stack.pop()
        if curr == len(degrees):
            continue  # displacement is not a joint
        visited.add(curr)
        # if not root, parent has not been collapsed, and not a leaf node (end effector)
        if parent != -1 and parent not in collapse_joints and degrees[curr] > 1:
            # collapse
            collapse_joints.append(curr)
        # append children
        stack.extend(
            [
                (child, curr)
                for child in direct_neighbors[curr]
                if child != curr and child not in visited
            ]
        )
    return collapse_joints


def create_degree_list(parents):
    direct_neighbors, distance_mat = find_neighbor(parents, 1)
    degrees = np.zeros(len(parents))
    for i in range(len(parents)):
        for j in range(len(parents)):
            if distance_mat[i, j] == 1:
                degrees[i] += 1
    return degrees, direct_neighbors


def create_expanded_neighbor_list(neighbor_list, in_channels_per_joint):
    expanded_neighbor_list = []
    # create expanded_neighbor_list by appending channels of each neighbor joint
    for neighbor in neighbor_list:
        expanded = []
        for k in neighbor:
            for i in range(in_channels_per_joint):
                expanded.append(k * in_channels_per_joint + i)
        expanded_neighbor_list.append(expanded)
    return expanded_neighbor_list


def distance_joints(parents, i, j, init_dist=0):
    """
    Finds the distance between two joints if j is ancestor of i.
    Otherwise return 0.
    """
    if parents[i] == j:
        return init_dist + 1
    elif parents[i] == 0:
        return 0
    else:
        return distance_joints(parents, parents[i], j, init_dist + 1)


def calc_distance_mat(parents):
    """
    Parameters
    ----------
    parents : numpy.ndarray
        Parent indices of each joint.
    Returns
    -------
    distance_mat : numpy.ndarray
        Distance matrix len(parents) x len(parents) between any two joints
    """
    num_joints = len(parents)
    # distance_mat[i, j] = distance between joint i and joint j
    distance_mat = np.ones((num_joints, num_joints)) * np.inf
    for i in range(num_joints):
        distance_mat[i, i] = 0
    # calculate direct distances
    for i in range(num_joints):
        for j in range(num_joints):
            if i != j:
                d = distance_joints(parents, i, j)
                if d != 0:
                    distance_mat[i, j] = d
                    distance_mat[j, i] = d
    # calculate all other distances
    for k in range(num_joints):
        for i in range(num_joints):
            for j in range(num_joints):
                distance_mat[i][j] = min(
                    distance_mat[i][j], distance_mat[i][k] + distance_mat[k][j]
                )
    return distance_mat


def find_neighbor(parents, max_dist, add_displacement=False):
    distance_mat = calc_distance_mat(parents)
    neighbor_list = []  # for each joints contains all joints at max distance max_dist
    joint_num = len(parents)
    for i in range(joint_num):
        neighbor = []
        for j in range(joint_num):
            if distance_mat[i, j] <= max_dist:
                neighbor.append(j)
        neighbor_list.append(neighbor)

    # displacement is treated as another joint (appended)
    if add_displacement:
        displacement = joint_num
        displacement_neighbor = neighbor_list[0].copy()
        for i in displacement_neighbor:
            neighbor_list[i].append(displacement)
        displacement_neighbor.append(displacement)  # append itself
        neighbor_list.append(displacement_neighbor)

    return neighbor_list, distance_mat

class Autoencoder(nn.Module):
    def __init__(self, param, parents, device):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(param, parents, device)
        self.decoder = Decoder(param, self.encoder, device)
        self.parents = parents

    def forward(self, input, offset, mean_dqs, std_dqs, denorm_offsets):
        latent = self.encoder(input)
        output = self.decoder(
            latent, offset, mean_dqs, std_dqs, denorm_offsets, self.parents
        )
        return latent, output


class Encoder(nn.Module):
    def __init__(self, param, parents, device):
        super(Encoder, self).__init__()

        self.layers = nn.ModuleList()
        self.convs = []
        self.parents = [parents]
        self.pooling_lists = []
        self.channel_list = []

        kernel_size = param["kernel_size_temporal_dim"]
        padding = (kernel_size - 1) // 2
        stride = param["stride_encoder_conv"]

        # Compute pooled skeletons
        number_layers = 3
        layer_parents = parents
        for l in range(number_layers):
            pooling_list, layer_parents = create_pooling_list(
                layer_parents, l == number_layers - 1
            )
            self.pooling_lists.append(pooling_list)
            self.parents.append(layer_parents)

        default_channels_per_joints = 8
        self.channel_size = [default_channels_per_joints] + [
            (default_channels_per_joints) * (2**i)
            for i in range(1, number_layers + 1)
        ]  # first each joint has 8 (dual quaternion) channels, then we multiply by 2 every layer to increase the number of conv. filters
        low_res_parents = self.parents[-1]
        neighbor_list, _ = find_neighbor(
            low_res_parents, param["neighbor_distance"], add_displacement=True
        )
        self.num_joints = len(neighbor_list)  # it includes the displacement fake joint
        for l in range(number_layers):
            seq = []
            in_channels = self.channel_size[l] * self.num_joints
            out_channels = self.channel_size[l + 1] * self.num_joints
            if l == 0:
                self.channel_list.append(in_channels)
            self.channel_list.append(out_channels)
            seq.append(
                SkeletonConv(
                    param=param,
                    neighbor_list=neighbor_list,
                    kernel_size=kernel_size,
                    in_channels_per_joint=self.channel_size[l],
                    out_channels_per_joint=self.channel_size[l + 1],
                    joint_num=self.num_joints,
                    in_offset_channel=3 * self.channel_size[-1] // self.channel_size[0],
                    padding=padding,
                    stride=stride,
                    device=device,
                    add_offset=False,
                )
            )
            self.convs.append(seq[-1])
            seq.append(nn.LeakyReLU(negative_slope=0.2))
            # Append to the list of layers
            self.layers.append(nn.Sequential(*seq))

    def forward(self, input):
        # if using dual quaternions, all channels have 8 components but the last one (displacement)
        # has 3 channels. Pad the last one with zeros so that all have 8 components
        input = torch.cat(
            (input, torch.zeros_like(input[:, [0, 1, 2, 3, 4], :])), dim=1
        )
        input = input
        # forward
        for layer in self.layers:
            input = layer(input)
        return input


class Decoder(nn.Module):
    def __init__(self, param, enc: Encoder, device):
        super(Decoder, self).__init__()

        self.param = param
        self.device = device
        self.layers = nn.ModuleList()
        self.convs = []

        kernel_size = param["kernel_size_temporal_dim"]
        padding = (kernel_size - 1) // 2

        number_layers = 3
        default_channels_per_joints = 8
        self.channel_size = [default_channels_per_joints] + [
            default_channels_per_joints * (2**i) for i in range(1, number_layers + 1)
        ]  # first each joint has 8 channels, after collapse 16, then 32...
        for i in range(number_layers):
            seq = []

            neighbor_list, _ = find_neighbor(
                enc.parents[number_layers - i - 1], param["neighbor_distance"]
            )
            num_joints = len(neighbor_list)

            unpool = SkeletonUnpool(
                pooling_list=enc.pooling_lists[number_layers - i - 1],
                channels_per_edge=self.channel_size[number_layers - i],
                device=device,
            )
            seq.append(nn.Upsample(scale_factor=2, mode="linear", align_corners=False))
            seq.append(unpool)

            seq.append(
                SkeletonConv(
                    param=param,
                    neighbor_list=neighbor_list,
                    kernel_size=kernel_size,
                    in_channels_per_joint=self.channel_size[number_layers - i],
                    out_channels_per_joint=self.channel_size[number_layers - i] // 2,
                    joint_num=num_joints,
                    in_offset_channel=3
                    * enc.channel_size[number_layers - i - 1]
                    // enc.channel_size[0],
                    padding=padding,
                    stride=1,
                    device=device,
                    add_offset=True,
                )
            )
            self.convs.append(seq[-1])
            if i != number_layers - 1:
                seq.append(nn.LeakyReLU(negative_slope=0.2))
            # Append to the list of layers
            self.layers.append(nn.Sequential(*seq))

    def forward(self, input, offset, mean_dqs, std_dqs, denorm_offsets, parents):
        for i, layer in enumerate(self.layers):
            self.convs[i].set_offset(offset[len(self.layers) - i - 1])
            input = layer(input)
        # input has shape (batch_size, num_joints * 8, frames)
        # denormalize rotations
        # input = input * std_dqs.unsqueeze(-1) + mean_dqs.unsqueeze(-1)
        # change input to shape (batch_size, frames, num_joints, 8)
        input = input.reshape(input.shape[0], -1, 8, input.shape[-1]).permute(
            0, 3, 1, 2
        )
        # convert to unit dual quaternions
        # input = dquat.normalize(input)
        # normalize rotations
        input = input.permute(0, 2, 3, 1).flatten(start_dim=1, end_dim=2)
        # input = (input - mean_dqs.unsqueeze(-1)) / std_dqs.unsqueeze(-1)
        return input


# encoder for static part, i.e. offset part
class StaticEncoder(nn.Module):
    def __init__(self, param, parents, device):
        super(StaticEncoder, self).__init__()
        self.layers = nn.ModuleList()
        channels = 3  # position

        number_layers = 3
        layer_parents = parents
        for i in range(number_layers):
            neighbor_list, _ = find_neighbor(layer_parents, param["neighbor_distance"])
            seq = []
            seq.append(
                SkeletonLinear(
                    param=param,
                    neighbor_list=neighbor_list,
                    in_channels=channels * len(neighbor_list),
                    out_channels=channels * 2 * len(neighbor_list),
                    device=device,
                )
            )
            if i < number_layers - 1:
                pool = SkeletonPool(
                    parents=layer_parents, channels_per_edge=channels * 2, device=device
                )
                layer_parents = pool.new_parents
                seq.append(pool)
            seq.append(nn.LeakyReLU(negative_slope=0.2))
            channels *= 2
            self.layers.append(nn.Sequential(*seq))

    def forward(self, input):
        input = input.reshape(input.shape[0], -1)
        output = [input]
        for layer in self.layers:
            input = layer(input)
            input = input.squeeze(-1)
            output.append(input)
        return output

class IK_NET(nn.Module):
    def __init__(self, param, parents, device) -> None:
        super().__init__()

        self.param = param
        self.parents = parents
        self.device = device

        channels_per_joint = 8
        channels_per_offset = 3

        # offsets leg: LowerLeg, Foot, Toe
        # offsets arm: UpperArm, LowerArm, Hand
        # dq leg: UpperLeg, LowerLeg, Foot
        # dq arm: Shoulder, UpperArm, LowerArm
        # Left Leg ----------------------------------------
        self.l_leg_offsets = [2, 3, 4]
        l_leg_dq_in = [3]
        while l_leg_dq_in[-1] != 0:
            l_leg_dq_in.append(self.parents[l_leg_dq_in[-1]])
        self.l_leg_dq_in_extended = [
            i
            for j in l_leg_dq_in
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        l_leg_dq_out = [1, 2, 3]
        self.l_leg_dq_out_extended = [
            i
            for j in l_leg_dq_out
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        # Right Leg ----------------------------------------
        self.r_leg_offsets = [6, 7, 8]
        r_leg_dq_in = [7]
        while r_leg_dq_in[-1] != 0:
            r_leg_dq_in.append(self.parents[r_leg_dq_in[-1]])
        self.r_leg_dq_in_extended = [
            i
            for j in r_leg_dq_in
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        r_leg_dq_out = [5, 6, 7]
        self.r_leg_dq_out_extended = [
            i
            for j in r_leg_dq_out
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        # Left Arm ----------------------------------------
        self.l_arm_offsets = [15, 16, 17]
        l_arm_dq_in = [16]
        while l_arm_dq_in[-1] != 0:
            l_arm_dq_in.append(self.parents[l_arm_dq_in[-1]])
        self.l_arm_dq_in_extended = [
            i
            for j in l_arm_dq_in
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        l_arm_dq_out = [14, 15, 16]
        self.l_arm_dq_out_extended = [
            i
            for j in l_arm_dq_out
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        # Right Arm ----------------------------------------
        self.r_arm_offsets = [19, 20, 21]
        r_arm_dq_in = [20]
        while r_arm_dq_in[-1] != 0:
            r_arm_dq_in.append(self.parents[r_arm_dq_in[-1]])
        self.r_arm_dq_in_extended = [
            i
            for j in r_arm_dq_in
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]
        r_arm_dq_out = [18, 19, 20]
        self.r_arm_dq_out_extended = [
            i
            for j in r_arm_dq_out
            for i in range(
                j * channels_per_joint, j * channels_per_joint + channels_per_joint
            )
        ]

        # Network ----------------------------------------
        hidden_size = 128
        self.sequential_l_leg = nn.Sequential(
            nn.Linear(
                len(self.l_leg_offsets) * channels_per_offset  # offsets
                + len(self.l_leg_dq_in_extended)  # input pose
                + channels_per_joint,  # sparse input (end effector)
                hidden_size,
            ),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(
                hidden_size, len(self.l_leg_dq_out_extended)
            ),  # output modified joints
        ).to(device)
        self.sequential_r_leg = nn.Sequential(
            nn.Linear(
                len(self.r_leg_offsets) * channels_per_offset  # offsets
                + len(self.r_leg_dq_in_extended)  # input pose
                + channels_per_joint,  # sparse input (end effector)
                hidden_size,
            ),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(
                hidden_size, len(self.r_leg_dq_out_extended)
            ),  # output modified joints
        ).to(device)
        self.sequential_l_arm = nn.Sequential(
            nn.Linear(
                len(self.l_arm_offsets) * channels_per_offset  # offsets
                + len(self.l_arm_dq_in_extended)  # input pose
                + channels_per_joint,  # sparse input (end effector)
                hidden_size,
            ),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(
                hidden_size, len(self.l_arm_dq_out_extended)
            ),  # output modified joints
        ).to(device)
        self.sequential_r_arm = nn.Sequential(
            nn.Linear(
                len(self.r_arm_offsets) * channels_per_offset  # offsets
                + len(self.r_arm_dq_in_extended)  # input pose
                + channels_per_joint,  # sparse input (end effector)
                hidden_size,
            ),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(
                hidden_size, len(self.r_arm_dq_out_extended)
            ),  # output modified joints
        ).to(device)

    def forward(
        self,
        decoder_output,
        sparse_input,
        mean_dqs,
        std_dqs,
        offsets,
        frame,
    ):
        # decoder_output shape: (batch_size, n_joints*8, frames)
        # sparse_input shape: (batch_size, n_sparse_joints*8, frames)
        sparse_input = sparse_input[:, 8:, :]  # exclude root
        sparse_input = sparse_input[:, :-3, :]  # exclude displacement
        n_frames = decoder_output.shape[-1]
        res_l_leg = self.forward_limb(
            self.sequential_l_leg,
            n_frames,
            sparse_input[:, [0, 1, 2, 3, 4, 5, 6, 7], :],
            offsets,
            decoder_output,
            self.l_leg_offsets,
            self.l_leg_dq_in_extended,
            self.l_leg_dq_out_extended,
            std_dqs,
            mean_dqs,
            frame,
        )
        res_r_leg = self.forward_limb(
            self.sequential_r_leg,
            n_frames,
            sparse_input[:, [8, 9, 10, 11, 12, 13, 14, 15], :],
            offsets,
            decoder_output,
            self.r_leg_offsets,
            self.r_leg_dq_in_extended,
            self.r_leg_dq_out_extended,
            std_dqs,
            mean_dqs,
            frame,
        )
        res_l_arm = self.forward_limb(
            self.sequential_l_arm,
            n_frames,
            sparse_input[:, [24, 25, 26, 27, 28, 29, 30, 31], :],
            offsets,
            decoder_output,
            self.l_arm_offsets,
            self.l_arm_dq_in_extended,
            self.l_arm_dq_out_extended,
            std_dqs,
            mean_dqs,
            frame,
        )
        res_r_arm = self.forward_limb(
            self.sequential_r_arm,
            n_frames,
            sparse_input[:, [32, 33, 34, 35, 36, 37, 38, 39], :],
            offsets,
            decoder_output,
            self.r_arm_offsets,
            self.r_arm_dq_in_extended,
            self.r_arm_dq_out_extended,
            std_dqs,
            mean_dqs,
            frame,
        )
        # combine with decoder_output
        if frame is None:
            decoder_output[:, self.l_leg_dq_out_extended, :] = res_l_leg
            decoder_output[:, self.r_leg_dq_out_extended, :] = res_r_leg
            decoder_output[:, self.l_arm_dq_out_extended, :] = res_l_arm
            decoder_output[:, self.r_arm_dq_out_extended, :] = res_r_arm
        else:
            decoder_output[:, self.l_leg_dq_out_extended, frame] = res_l_leg.squeeze(-1)
            decoder_output[:, self.r_leg_dq_out_extended, frame] = res_r_leg.squeeze(-1)
            decoder_output[:, self.l_arm_dq_out_extended, frame] = res_l_arm.squeeze(-1)
            decoder_output[:, self.r_arm_dq_out_extended, frame] = res_r_arm.squeeze(-1)
        return decoder_output[:, 8:, :]

    def forward_limb(
        self,
        sequential,
        n_frames,
        sparse_input,
        offsets,
        decoder_output,
        offsets_i,
        dq_in_extended,
        dq_out_extended,
        std_dqs,
        mean_dqs,
        frame_i,
    ):
        if frame_i is None:
            res = sequential(
                torch.cat(
                    (
                        torch.tile(
                            offsets[:, offsets_i, :]
                            .flatten(start_dim=1, end_dim=2)
                            .unsqueeze(-1),
                            (1, 1, n_frames),
                        ),
                        decoder_output[:, dq_in_extended, :],
                        sparse_input,  # end effectors
                    ),
                    dim=-2,
                ).permute(0, 2, 1)
            ).permute(0, 2, 1)
        else:
            res = sequential(
                torch.cat(
                    (
                        offsets[:, offsets_i, :].flatten(start_dim=1, end_dim=2),
                        decoder_output[:, dq_in_extended, frame_i],
                        sparse_input[:, :, frame_i],  # end effector
                    ),
                    dim=-1,
                )
            ).unsqueeze(-1)
        # denormalize rotations
        # res = res * std_dqs[dq_out_extended].unsqueeze(-1) + mean_dqs[
        #     dq_out_extended
        # ].unsqueeze(-1)
        # change res to shape (batch_size, frames, num_joints, 8)
        res = res.reshape(res.shape[0], -1, 8, res.shape[-1]).permute(0, 3, 1, 2)
        # convert to unit dual quaternions
        # res = dquat.normalize(res)
        # normalize rotations
        res = res.permute(0, 2, 3, 1).flatten(start_dim=1, end_dim=2)
        # res = (res - mean_dqs[dq_out_extended].unsqueeze(-1)) / std_dqs[
        #     dq_out_extended
        # ].unsqueeze(-1)
        return res