import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rlkit.torch.pytorch_util as ptu
from rlkit.torch.networks import CNN, Mlp
from rlkit.torch.sac.policies.base import TorchStochasticPolicy
from rlkit.torch.sac.policies.gaussian_policy import LOG_SIG_MAX, LOG_SIG_MIN
from rlkit.torch.distributions import MultivariateDiagonalNormal


class PointNetEncoder(nn.Module):
    """Small PointNet encoder for fixed-size XYZ or XYZRGB point clouds."""

    def __init__(
            self,
            input_channels=3,
            hidden_channels=(64, 128, 256),
            output_size=256,
            projection_head=True,
            layer_norm=False,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.output_size = output_size
        self.projection_head = projection_head
        self.layer_norm = layer_norm

        layers = []
        norms = []
        in_channels = input_channels
        for out_channels in hidden_channels:
            layers.append(nn.Linear(in_channels, out_channels))
            norms.append(nn.LayerNorm(out_channels) if layer_norm else nn.Identity())
            in_channels = out_channels
        self.point_layers = nn.ModuleList(layers)
        self.point_norms = nn.ModuleList(norms)
        self.output_layer = nn.Linear(in_channels, output_size)
        self.output_norm = nn.LayerNorm(output_size) if layer_norm else nn.Identity()
        self.projection_layer = nn.Linear(output_size, output_size) if projection_head else nn.Identity()
        self.projection_norm = nn.LayerNorm(output_size) if projection_head else nn.Identity()

    def forward(self, points):
        if points.dim() == 2:
            points = points.unsqueeze(0)
        if points.dim() != 3:
            raise ValueError(f"Expected point cloud shape (B, N, C), got {tuple(points.shape)}")
        x = points[..., :self.input_channels].float()
        for layer, norm in zip(self.point_layers, self.point_norms):
            x = F.relu(norm(layer(x)))
        x = torch.max(x, dim=1)[0]
        x = F.relu(self.output_norm(self.output_layer(x)))
        return self.projection_norm(self.projection_layer(x))


def split_pointcloud_obs_goal(obs, num_points, point_dim):
    """Split policy/Q input into state and goal point clouds.

    Rollouts concatenate as (2N, C). Some batched paths may concatenate as
    (N, 2C), so we support both to keep the rest of RLKit flexible.
    """
    if obs.dim() == 2:
        if obs.shape[-1] == 2 * num_points * point_dim:
            obs = obs.view(obs.shape[0], 2 * num_points, point_dim)
        else:
            obs = obs.unsqueeze(0)
    if obs.dim() != 3:
        raise ValueError(f"Expected point cloud input rank 3, got {tuple(obs.shape)}")

    if obs.shape[1] >= 2 * num_points:
        state = obs[:, :num_points, :point_dim]
        goal = obs[:, num_points:2 * num_points, :point_dim]
    elif obs.shape[2] >= 2 * point_dim:
        state = obs[:, :num_points, :point_dim]
        goal = obs[:, :num_points, point_dim:2 * point_dim]
    else:
        raise ValueError(
            "Could not split pointcloud obs/goal with shape "
            f"{tuple(obs.shape)}, num_points={num_points}, point_dim={point_dim}"
        )
    return state, goal


class GaussianPointNetPolicy(TorchStochasticPolicy):
    def __init__(
            self,
            hidden_sizes,
            obs_dim,
            action_dim,
            num_points=2048,
            point_dim=3,
            pointnet_hidden_channels=(64, 128, 256),
            pointnet_output_size=256,
            pointnet_projection_head=True,
            std=None,
            init_w=1e-3,
            min_log_std=None,
            max_log_std=None,
            std_architecture="shared",
            output_activation=None,
            layer_norm=False,
            hidden_init=ptu.fanin_init,
            **kwargs,
    ):
        del obs_dim, kwargs
        super().__init__()
        self.num_points = num_points
        self.point_dim = point_dim
        self.std = std
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.std_architecture = std_architecture
        self.output_activation = output_activation

        self.encoder = PointNetEncoder(
            input_channels=point_dim,
            hidden_channels=pointnet_hidden_channels,
            output_size=pointnet_output_size,
            projection_head=pointnet_projection_head,
            layer_norm=layer_norm,
        )
        self.net = Mlp(
            hidden_sizes=hidden_sizes,
            input_size=2 * pointnet_output_size,
            output_size=action_dim,
            init_w=init_w,
            hidden_init=hidden_init,
            layer_norm=layer_norm,
            output_activation=output_activation,
        )
        if std is None:
            if std_architecture == "shared":
                last_hidden_size = hidden_sizes[-1] if hidden_sizes else 2 * pointnet_output_size
                self.last_fc_log_std = nn.Linear(last_hidden_size, action_dim)
                self.last_fc_log_std.weight.data.uniform_(-init_w, init_w)
                self.last_fc_log_std.bias.data.uniform_(-init_w, init_w)
            elif std_architecture == "values":
                self.log_std_logits = nn.Parameter(ptu.zeros(action_dim, requires_grad=True))
            else:
                raise ValueError(std_architecture)
        else:
            self.log_std = np.log(std)
            assert LOG_SIG_MIN <= self.log_std <= LOG_SIG_MAX

    def _features(self, obs):
        state, goal = split_pointcloud_obs_goal(obs, self.num_points, self.point_dim)
        return torch.cat([self.encoder(state), self.encoder(goal)], dim=-1)

    def forward(self, obs):
        h = self._features(obs)
        for i, fc in enumerate(self.net.fcs):
            h = fc(h)
            if self.net.layer_norm and i < len(self.net.fcs) - 1:
                h = self.net.layer_norms[i](h)
            h = self.net.hidden_activation(h)
        mean = self.net.last_fc(h)
        if self.output_activation is not None:
            mean = self.output_activation(mean)

        if self.std is None:
            if self.std_architecture == "shared":
                log_std = torch.sigmoid(self.last_fc_log_std(h))
            elif self.std_architecture == "values":
                log_std = torch.sigmoid(self.log_std_logits)
            else:
                raise ValueError(self.std_architecture)
            log_std = self.min_log_std + log_std * (self.max_log_std - self.min_log_std)
            std = torch.exp(log_std)
        else:
            std = torch.from_numpy(np.array([self.std])).float().to(ptu.device)

        return MultivariateDiagonalNormal(mean, std)


class ContrastivePointCloudQf(nn.Module):
    def __init__(
            self,
            hidden_sizes,
            representation_dim,
            action_dim,
            num_points=2048,
            point_dim=3,
            pointnet_hidden_channels=(64, 128, 256),
            pointnet_output_size=256,
            pointnet_projection_head=True,
            repr_norm=False,
            repr_norm_temp=True,
            repr_log_scale=None,
            twin_q=False,
            layer_norm=False,
            **kwargs,
    ):
        super().__init__()
        kwargs.pop('img_encoder_arch', None)
        kwargs.pop('use_image_obs', None)
        kwargs.pop('imsize', None)
        kwargs.pop('obs_dim', None)
        self.num_points = num_points
        self.point_dim = point_dim
        self._action_dim = action_dim
        self._representation_dim = representation_dim
        self._repr_norm = repr_norm
        self._repr_norm_temp = repr_norm_temp
        self._twin_q = twin_q

        self._point_encoder = PointNetEncoder(
            input_channels=point_dim,
            hidden_channels=pointnet_hidden_channels,
            output_size=pointnet_output_size,
            projection_head=pointnet_projection_head,
            layer_norm=layer_norm,
        )
        mlp_kwargs = dict(kwargs)
        mlp_kwargs['layer_norm'] = layer_norm
        self._sa_encoder = Mlp(hidden_sizes, representation_dim, pointnet_output_size + action_dim, **mlp_kwargs)
        self._g_encoder = Mlp(hidden_sizes, representation_dim, pointnet_output_size, **mlp_kwargs)
        self._sa_encoder2 = Mlp(hidden_sizes, representation_dim, pointnet_output_size + action_dim, **mlp_kwargs)
        self._g_encoder2 = Mlp(hidden_sizes, representation_dim, pointnet_output_size, **mlp_kwargs)

        if self._repr_norm_temp:
            if repr_log_scale is None:
                self._repr_log_scale = nn.Parameter(ptu.zeros(1, requires_grad=True))
            else:
                assert isinstance(repr_log_scale, float)
                self._repr_log_scale = repr_log_scale

    @property
    def repr_norm(self):
        return self._repr_norm

    @property
    def repr_log_scale(self):
        return self._repr_log_scale

    def _compute_representation(self, obs, action, hidden=None):
        if hidden is None:
            state_pc, goal_pc = split_pointcloud_obs_goal(obs, self.num_points, self.point_dim)
            state = self._point_encoder(state_pc)
            goal = self._point_encoder(goal_pc)
        else:
            state, goal = hidden

        if hidden is None:
            sa_repr = self._sa_encoder(torch.cat([state, action], dim=-1))
            g_repr = self._g_encoder(goal)
        else:
            sa_repr = self._sa_encoder2(torch.cat([state, action], dim=-1))
            g_repr = self._g_encoder2(goal)

        if self._repr_norm:
            sa_repr = sa_repr / torch.norm(sa_repr, dim=1, keepdim=True).clamp(min=1e-6)
            g_repr = g_repr / torch.norm(g_repr, dim=1, keepdim=True).clamp(min=1e-6)
            if self._repr_norm_temp:
                sa_repr = sa_repr / torch.exp(self._repr_log_scale)

        return sa_repr, g_repr, (state, goal)

    def forward(self, obs, action, repr=False):
        sa_repr, g_repr, hidden = self._compute_representation(obs, action)
        outer = torch.bmm(sa_repr.unsqueeze(0), g_repr.permute(1, 0).unsqueeze(0))[0]

        if self._twin_q:
            sa_repr2, g_repr2, _ = self._compute_representation(obs, action, hidden)
            outer2 = torch.bmm(sa_repr2.unsqueeze(0), g_repr2.permute(1, 0).unsqueeze(0))[0]
            outer = torch.stack([outer, outer2], dim=-1)

        if repr:
            sa_repr_norm = torch.norm(sa_repr, dim=-1)
            g_repr_norm = torch.norm(g_repr, dim=-1)
            if self._twin_q:
                sa_repr_norm2 = torch.norm(sa_repr2, dim=-1)
                g_repr_norm2 = torch.norm(g_repr2, dim=-1)
                sa_repr = torch.stack([sa_repr, sa_repr2], dim=-1)
                g_repr = torch.stack([g_repr, g_repr2], dim=-1)
                sa_repr_norm = torch.stack([sa_repr_norm, sa_repr_norm2], dim=-1)
                g_repr_norm = torch.stack([g_repr_norm, g_repr_norm2], dim=-1)
            return outer, sa_repr, g_repr, sa_repr_norm, g_repr_norm
        return outer


class ObjectSelfAttentionBlock(nn.Module):
    """Pre-normalized self-attention over object tokens."""

    def __init__(self, token_size, num_heads=4, feedforward_size=512, dropout=0.0):
        super().__init__()
        if token_size % num_heads != 0:
            raise ValueError(
                f"token_size={token_size} must be divisible by num_heads={num_heads}"
            )
        self.attention_norm = nn.LayerNorm(token_size)
        self.attention = nn.MultiheadAttention(
            embed_dim=token_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(token_size)
        self.feedforward = nn.Sequential(
            nn.Linear(token_size, feedforward_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_size, token_size),
            nn.Dropout(dropout),
        )

    def forward(self, tokens, key_padding_mask=None):
        normalized = self.attention_norm(tokens)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        tokens = tokens + attended
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class ObjectCrossAttentionBlock(nn.Module):
    """Let current-state object tokens attend to goal object tokens."""

    def __init__(self, token_size, num_heads=4, feedforward_size=512, dropout=0.0):
        super().__init__()
        if token_size % num_heads != 0:
            raise ValueError(
                f"token_size={token_size} must be divisible by num_heads={num_heads}"
            )
        self.query_norm = nn.LayerNorm(token_size)
        self.context_norm = nn.LayerNorm(token_size)
        self.attention = nn.MultiheadAttention(
            embed_dim=token_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(token_size)
        self.feedforward = nn.Sequential(
            nn.Linear(token_size, feedforward_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_size, token_size),
            nn.Dropout(dropout),
        )

    def forward(self, state_tokens, goal_tokens, goal_padding_mask=None):
        attended, _ = self.attention(
            self.query_norm(state_tokens),
            self.context_norm(goal_tokens),
            self.context_norm(goal_tokens),
            key_padding_mask=goal_padding_mask,
            need_weights=False,
        )
        tokens = state_tokens + attended
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class ObjectPointNetEncoder(nn.Module):
    """Encode object slots with shared PointNet and self-attention aggregation."""

    def __init__(
            self,
            input_channels=3,
            num_slots=4,
            hidden_channels=(64, 128, 256),
            token_size=256,
            projection_head=True,
            use_slot_embeddings=True,
            use_centroids=True,
            use_attention=True,
            attention_num_layers=2,
            attention_num_heads=4,
            attention_feedforward_size=512,
            attention_dropout=0.0,
            layer_norm=False,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_slots = int(num_slots)
        self.token_size = int(token_size)
        self.use_slot_embeddings = use_slot_embeddings
        self.use_centroids = use_centroids
        self.use_attention = bool(use_attention)

        if attention_num_layers < 0:
            raise ValueError("attention_num_layers must be non-negative")
        if attention_feedforward_size <= 0:
            raise ValueError("attention_feedforward_size must be positive")

        self.shared_pointnet = PointNetEncoder(
            input_channels=input_channels,
            hidden_channels=hidden_channels,
            output_size=token_size,
            projection_head=projection_head,
            layer_norm=layer_norm,
        )
        self.slot_embedding = (
            nn.Embedding(self.num_slots, token_size)
            if use_slot_embeddings else None
        )
        self.centroid_mlp = (
            nn.Sequential(
                nn.Linear(3, token_size),
                nn.LayerNorm(token_size) if layer_norm else nn.Identity(),
                nn.ReLU(),
                nn.Linear(token_size, token_size),
            )
            if use_centroids else None
        )
        self.attention_layers = nn.ModuleList([
            ObjectSelfAttentionBlock(
                token_size=token_size,
                num_heads=attention_num_heads,
                feedforward_size=attention_feedforward_size,
                dropout=attention_dropout,
            )
            for _ in range(attention_num_layers)
        ]) if self.use_attention else nn.ModuleList()
        self.output_norm = (
            nn.LayerNorm(token_size)
            if layer_norm or self.use_attention else nn.Identity()
        )

    def encode_tokens(self, object_points):
        if object_points.dim() == 3:
            object_points = object_points.unsqueeze(0)
        if object_points.dim() != 4:
            raise ValueError(
                "Expected object point cloud shape (B, S, N, C), got "
                f"{tuple(object_points.shape)}"
            )
        batch_size, num_slots, points_per_slot, channels = object_points.shape
        if num_slots != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} slots, got {num_slots}")
        if channels < self.input_channels:
            raise ValueError(f"Expected at least {self.input_channels} channels, got {channels}")

        points = object_points[..., :self.input_channels].float()
        valid_slots = points[..., :3].abs().sum(dim=(2, 3)) > 0
        # MultiheadAttention cannot handle a sample with every key masked.
        empty_samples = ~valid_slots.any(dim=1)
        if empty_samples.any():
            valid_slots = valid_slots.clone()
            valid_slots[empty_samples, 0] = True
        flat_points = points.reshape(batch_size * num_slots, points_per_slot, self.input_channels)
        tokens = self.shared_pointnet(flat_points).reshape(batch_size, num_slots, self.token_size)

        if self.slot_embedding is not None:
            slot_ids = torch.arange(num_slots, device=object_points.device)
            tokens = tokens + self.slot_embedding(slot_ids)[None, :, :]

        if self.centroid_mlp is not None:
            centroids = points[..., :3].mean(dim=2)
            tokens = tokens + self.centroid_mlp(centroids)

        for attention_layer in self.attention_layers:
            tokens = attention_layer(tokens, key_padding_mask=~valid_slots)

        return self.output_norm(tokens), valid_slots

    @staticmethod
    def pool_tokens(tokens, valid_slots):
        """Masked mean pooling that preserves the object-token interface."""
        valid_weights = valid_slots.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * valid_weights).sum(dim=1)
        return pooled / valid_weights.sum(dim=1).clamp(min=1.0)

    def forward(self, object_points):
        tokens, valid_slots = self.encode_tokens(object_points)

        # Pool only after attention has exchanged information between objects.
        return self.pool_tokens(tokens, valid_slots)


def split_object_pointcloud_obs_goal(obs, num_slots, points_per_slot, point_dim):
    """Split concatenated current/goal object clouds."""
    if obs.dim() == 2:
        obs = obs.view(obs.shape[0], 2 * num_slots, points_per_slot, point_dim)
    elif obs.dim() == 3:
        obs = obs.unsqueeze(0)
    if obs.dim() != 4:
        raise ValueError(f"Expected object point cloud rank 4, got {tuple(obs.shape)}")
    if obs.shape[1] < 2 * num_slots:
        raise ValueError(
            f"Expected at least {2 * num_slots} concatenated slots, got {obs.shape[1]}"
        )
    state = obs[:, :num_slots, :points_per_slot, :point_dim]
    goal = obs[:, num_slots:2 * num_slots, :points_per_slot, :point_dim]
    return state, goal


def split_fused_object_obs_goal(obs, imsize, num_slots, points_per_slot, point_dim):
    """Split flattened [RGB, object cloud] state and goal observations."""
    if obs.dim() == 1:
        obs = obs.unsqueeze(0)
    if obs.dim() != 2:
        raise ValueError(f"Expected flattened fused input rank 2, got {tuple(obs.shape)}")
    image_size = 3 * imsize * imsize
    cloud_size = num_slots * points_per_slot * point_dim
    state_size = image_size + cloud_size
    if obs.shape[1] != 2 * state_size:
        raise ValueError(
            f"Expected fused input width {2 * state_size}, got {obs.shape[1]}"
        )
    state, goal = obs[:, :state_size], obs[:, state_size:]
    state_image = state[:, :image_size]
    goal_image = goal[:, :image_size]
    state_cloud = state[:, image_size:].reshape(
        -1, num_slots, points_per_slot, point_dim)
    goal_cloud = goal[:, image_size:].reshape(
        -1, num_slots, points_per_slot, point_dim)
    return state_image, state_cloud, goal_image, goal_cloud


def make_fusion_image_encoder(
        imsize, layer_norm=False, hidden_init=nn.init.xavier_uniform_):
    """Build the same shallow three-layer CNN used by the RGB baseline."""
    normalization = 'layer' if layer_norm else 'none'
    return CNN(
        input_width=imsize,
        input_height=imsize,
        input_channels=3,
        output_size=None,
        kernel_sizes=[8, 4, 3],
        n_channels=[32, 64, 64],
        strides=[4, 2, 1],
        paddings=[2, 1, 1],
        conv_normalization_type=normalization,
        fc_normalization_type=normalization,
        output_conv_channels=True,
        hidden_init=hidden_init,
    )


def modality_keep_masks(
        batch_size,
        device,
        dtype,
        training,
        dropout_probability,
        fusion_mode='both'):
    """Return per-sample RGB/point keep masks, never dropping both branches."""
    valid_modes = {'both', 'image_only', 'pointcloud_only'}
    if fusion_mode not in valid_modes:
        raise ValueError(
            f"Unsupported fusion_mode={fusion_mode!r}; expected one of {valid_modes}"
        )
    if not 0.0 <= dropout_probability <= 1.0:
        raise ValueError("modality_dropout_probability must be in [0, 1]")

    image_keep = torch.ones(batch_size, 1, device=device, dtype=dtype)
    point_keep = torch.ones(batch_size, 1, device=device, dtype=dtype)
    if fusion_mode == 'image_only':
        point_keep.zero_()
    elif fusion_mode == 'pointcloud_only':
        image_keep.zero_()
    elif training and dropout_probability > 0:
        choices = torch.rand(batch_size, 1, device=device)
        image_keep[choices < dropout_probability / 2] = 0
        point_keep[
            (choices >= dropout_probability / 2)
            & (choices < dropout_probability)
        ] = 0
    return image_keep, point_keep


class GaussianObjectPointNetPolicy(GaussianPointNetPolicy):
    def __init__(
            self,
            hidden_sizes,
            obs_dim,
            action_dim,
            num_slots=4,
            points_per_slot=256,
            point_dim=3,
            pointnet_hidden_channels=(64, 128, 256),
            pointnet_output_size=256,
            pointnet_projection_head=True,
            use_slot_embeddings=True,
            use_centroids=True,
            use_attention=True,
            attention_num_layers=2,
            attention_num_heads=4,
            attention_feedforward_size=512,
            attention_dropout=0.0,
            use_goal_cross_attention=True,
            goal_attention_num_layers=1,
            pointnet_layer_norm=None,
            std=None,
            init_w=1e-3,
            min_log_std=None,
            max_log_std=None,
            std_architecture="shared",
            output_activation=None,
            layer_norm=False,
            hidden_init=ptu.fanin_init,
            **kwargs,
    ):
        nn.Module.__init__(self)
        del obs_dim, kwargs
        self.num_slots = int(num_slots)
        self.points_per_slot = int(points_per_slot)
        self.point_dim = int(point_dim)
        self.std = std
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.std_architecture = std_architecture
        self.output_activation = output_activation

        if goal_attention_num_layers < 0:
            raise ValueError("goal_attention_num_layers must be non-negative")

        encoder_layer_norm = (
            layer_norm if pointnet_layer_norm is None
            else bool(pointnet_layer_norm)
        )
        self.encoder = ObjectPointNetEncoder(
            input_channels=point_dim,
            num_slots=num_slots,
            hidden_channels=pointnet_hidden_channels,
            token_size=pointnet_output_size,
            projection_head=pointnet_projection_head,
            use_slot_embeddings=use_slot_embeddings,
            use_centroids=use_centroids,
            use_attention=use_attention,
            attention_num_layers=attention_num_layers,
            attention_num_heads=attention_num_heads,
            attention_feedforward_size=attention_feedforward_size,
            attention_dropout=attention_dropout,
            layer_norm=encoder_layer_norm,
        )
        self.goal_attention_layers = nn.ModuleList([
            ObjectCrossAttentionBlock(
                token_size=pointnet_output_size,
                num_heads=attention_num_heads,
                feedforward_size=attention_feedforward_size,
                dropout=attention_dropout,
            )
            for _ in range(goal_attention_num_layers)
        ]) if use_goal_cross_attention else nn.ModuleList()
        self.net = Mlp(
            hidden_sizes=hidden_sizes,
            input_size=2 * pointnet_output_size,
            output_size=action_dim,
            init_w=init_w,
            hidden_init=hidden_init,
            layer_norm=layer_norm,
            output_activation=output_activation,
        )
        if std is None:
            if std_architecture == "shared":
                last_hidden_size = hidden_sizes[-1] if hidden_sizes else 2 * pointnet_output_size
                self.last_fc_log_std = nn.Linear(last_hidden_size, action_dim)
                self.last_fc_log_std.weight.data.uniform_(-init_w, init_w)
                self.last_fc_log_std.bias.data.uniform_(-init_w, init_w)
            elif std_architecture == "values":
                self.log_std_logits = nn.Parameter(ptu.zeros(action_dim, requires_grad=True))
            else:
                raise ValueError(std_architecture)
        else:
            self.log_std = np.log(std)
            assert LOG_SIG_MIN <= self.log_std <= LOG_SIG_MAX

    def _features(self, obs):
        state, goal = split_object_pointcloud_obs_goal(
            obs, self.num_slots, self.points_per_slot, self.point_dim)
        state_tokens, state_valid = self.encoder.encode_tokens(state)
        goal_tokens, goal_valid = self.encoder.encode_tokens(goal)
        for attention_layer in self.goal_attention_layers:
            state_tokens = attention_layer(
                state_tokens,
                goal_tokens,
                goal_padding_mask=~goal_valid,
            )
        state_goal = self.encoder.pool_tokens(state_tokens, state_valid)
        goal_scene = self.encoder.pool_tokens(goal_tokens, goal_valid)
        return torch.cat([state_goal, goal_scene], dim=-1)


class ContrastiveObjectPointCloudQf(ContrastivePointCloudQf):
    def __init__(
            self,
            hidden_sizes,
            representation_dim,
            action_dim,
            num_slots=4,
            points_per_slot=256,
            point_dim=3,
            pointnet_hidden_channels=(64, 128, 256),
            pointnet_output_size=256,
            pointnet_projection_head=True,
            use_slot_embeddings=True,
            use_centroids=True,
            use_attention=True,
            attention_num_layers=2,
            attention_num_heads=4,
            attention_feedforward_size=512,
            attention_dropout=0.0,
            pointnet_layer_norm=None,
            repr_norm=False,
            repr_norm_temp=True,
            repr_log_scale=None,
            twin_q=False,
            layer_norm=False,
            **kwargs,
    ):
        nn.Module.__init__(self)
        kwargs.pop('img_encoder_arch', None)
        kwargs.pop('use_image_obs', None)
        kwargs.pop('imsize', None)
        kwargs.pop('obs_dim', None)
        kwargs.pop('num_points', None)
        self.num_slots = int(num_slots)
        self.points_per_slot = int(points_per_slot)
        self.point_dim = int(point_dim)
        self._action_dim = action_dim
        self._representation_dim = representation_dim
        self._repr_norm = repr_norm
        self._repr_norm_temp = repr_norm_temp
        self._twin_q = twin_q

        encoder_layer_norm = (
            layer_norm if pointnet_layer_norm is None
            else bool(pointnet_layer_norm)
        )
        self._point_encoder = ObjectPointNetEncoder(
            input_channels=point_dim,
            num_slots=num_slots,
            hidden_channels=pointnet_hidden_channels,
            token_size=pointnet_output_size,
            projection_head=pointnet_projection_head,
            use_slot_embeddings=use_slot_embeddings,
            use_centroids=use_centroids,
            use_attention=use_attention,
            attention_num_layers=attention_num_layers,
            attention_num_heads=attention_num_heads,
            attention_feedforward_size=attention_feedforward_size,
            attention_dropout=attention_dropout,
            layer_norm=encoder_layer_norm,
        )
        mlp_kwargs = dict(kwargs)
        mlp_kwargs['layer_norm'] = layer_norm
        self._sa_encoder = Mlp(hidden_sizes, representation_dim, pointnet_output_size + action_dim, **mlp_kwargs)
        self._g_encoder = Mlp(hidden_sizes, representation_dim, pointnet_output_size, **mlp_kwargs)
        self._sa_encoder2 = Mlp(hidden_sizes, representation_dim, pointnet_output_size + action_dim, **mlp_kwargs)
        self._g_encoder2 = Mlp(hidden_sizes, representation_dim, pointnet_output_size, **mlp_kwargs)

        if self._repr_norm_temp:
            if repr_log_scale is None:
                self._repr_log_scale = nn.Parameter(ptu.zeros(1, requires_grad=True))
            else:
                assert isinstance(repr_log_scale, float)
                self._repr_log_scale = repr_log_scale

    def _compute_representation(self, obs, action, hidden=None):
        if hidden is None:
            state_pc, goal_pc = split_object_pointcloud_obs_goal(
                obs, self.num_slots, self.points_per_slot, self.point_dim)
            state, state_valid = self._point_encoder.encode_tokens(state_pc)
            goal, goal_valid = self._point_encoder.encode_tokens(goal_pc)
        else:
            state, goal, state_valid, goal_valid = hidden

        expanded_action = action.unsqueeze(1).expand(-1, self.num_slots, -1)
        state_action = torch.cat([state, expanded_action], dim=-1)
        batch_size = state.shape[0]

        if hidden is None:
            sa_repr = self._sa_encoder(
                state_action.reshape(batch_size * self.num_slots, -1)
            ).reshape(batch_size, self.num_slots, self._representation_dim)
            g_repr = self._g_encoder(
                goal.reshape(batch_size * self.num_slots, -1)
            ).reshape(batch_size, self.num_slots, self._representation_dim)
        else:
            sa_repr = self._sa_encoder2(
                state_action.reshape(batch_size * self.num_slots, -1)
            ).reshape(batch_size, self.num_slots, self._representation_dim)
            g_repr = self._g_encoder2(
                goal.reshape(batch_size * self.num_slots, -1)
            ).reshape(batch_size, self.num_slots, self._representation_dim)

        if self._repr_norm:
            sa_repr = sa_repr / torch.norm(sa_repr, dim=-1, keepdim=True).clamp(min=1e-6)
            g_repr = g_repr / torch.norm(g_repr, dim=-1, keepdim=True).clamp(min=1e-6)
            if self._repr_norm_temp:
                sa_repr = sa_repr / torch.exp(self._repr_log_scale)

        return sa_repr, g_repr, (state, goal, state_valid, goal_valid)

    @staticmethod
    def _slotwise_logits(sa_repr, g_repr, state_valid, goal_valid):
        # Slot IDs correspond to the same symbolic object in state and goal.
        slot_logits = torch.einsum('bsd,tsd->bts', sa_repr, g_repr)
        pair_valid = state_valid[:, None, :] & goal_valid[None, :, :]
        weights = pair_valid.to(slot_logits.dtype)
        return (slot_logits * weights).sum(dim=-1) / weights.sum(dim=-1).clamp(min=1.0)

    def forward(self, obs, action, repr=False):
        sa_repr, g_repr, hidden = self._compute_representation(obs, action)
        state_valid, goal_valid = hidden[2], hidden[3]
        outer = self._slotwise_logits(
            sa_repr, g_repr, state_valid, goal_valid)

        if self._twin_q:
            sa_repr2, g_repr2, _ = self._compute_representation(obs, action, hidden)
            outer2 = self._slotwise_logits(
                sa_repr2, g_repr2, state_valid, goal_valid)
            outer = torch.stack([outer, outer2], dim=-1)

        if repr:
            sa_repr_norm = torch.norm(sa_repr, dim=-1)
            g_repr_norm = torch.norm(g_repr, dim=-1)
            if self._twin_q:
                sa_repr_norm2 = torch.norm(sa_repr2, dim=-1)
                g_repr_norm2 = torch.norm(g_repr2, dim=-1)
                sa_repr = torch.stack([sa_repr, sa_repr2], dim=-1)
                g_repr = torch.stack([g_repr, g_repr2], dim=-1)
                sa_repr_norm = torch.stack([sa_repr_norm, sa_repr_norm2], dim=-1)
                g_repr_norm = torch.stack([g_repr_norm, g_repr_norm2], dim=-1)
            return outer, sa_repr, g_repr, sa_repr_norm, g_repr_norm
        return outer


class GaussianFusedObjectPointNetPolicy(GaussianObjectPointNetPolicy):
    """Policy that fuses shallow-CNN RGB and object-centric PointNet features."""

    def __init__(self, hidden_sizes, obs_dim, action_dim, imsize=48, **kwargs):
        self.modality_dropout_probability = float(
            kwargs.pop('modality_dropout_probability', 0.2))
        self.fusion_mode = kwargs.pop('fusion_mode', 'both')
        # Validate configuration immediately rather than at the first rollout.
        modality_keep_masks(
            1, torch.device('cpu'), torch.float32, False,
            self.modality_dropout_probability, self.fusion_mode)
        layer_norm = bool(kwargs.get('layer_norm', False))
        super().__init__(
            hidden_sizes=hidden_sizes,
            obs_dim=obs_dim,
            action_dim=action_dim,
            **kwargs,
        )
        self.imsize = int(imsize)
        hidden_init = kwargs.get('hidden_init', ptu.fanin_init)
        self.image_encoder = make_fusion_image_encoder(
            self.imsize, layer_norm, hidden_init=hidden_init)
        image_size = self.image_encoder.conv_output_flat_size
        point_size = self.encoder.token_size
        init_w = kwargs.get('init_w', 1e-3)
        self.net = Mlp(
            hidden_sizes=hidden_sizes,
            input_size=2 * (image_size + point_size),
            output_size=action_dim,
            init_w=init_w,
            hidden_init=hidden_init,
            layer_norm=layer_norm,
            output_activation=self.output_activation,
        )
        if self.std is None and self.std_architecture == 'shared' and not hidden_sizes:
            self.last_fc_log_std = nn.Linear(2 * (image_size + point_size), action_dim)
            self.last_fc_log_std.weight.data.uniform_(-init_w, init_w)
            self.last_fc_log_std.bias.data.uniform_(-init_w, init_w)

    def set_fusion_mode(self, mode):
        modality_keep_masks(
            1, torch.device('cpu'), torch.float32, False,
            self.modality_dropout_probability, mode)
        self.fusion_mode = mode

    def _features(self, obs):
        state_image, state_cloud, goal_image, goal_cloud = split_fused_object_obs_goal(
            obs,
            self.imsize,
            self.num_slots,
            self.points_per_slot,
            self.point_dim,
        )
        state_image = self.image_encoder(state_image).flatten(1)
        goal_image = self.image_encoder(goal_image).flatten(1)
        state_tokens, state_valid = self.encoder.encode_tokens(state_cloud)
        goal_tokens, goal_valid = self.encoder.encode_tokens(goal_cloud)
        for attention_layer in self.goal_attention_layers:
            state_tokens = attention_layer(
                state_tokens,
                goal_tokens,
                goal_padding_mask=~goal_valid,
            )
        state_points = self.encoder.pool_tokens(state_tokens, state_valid)
        goal_points = self.encoder.pool_tokens(goal_tokens, goal_valid)
        image_keep, point_keep = modality_keep_masks(
            state_image.shape[0],
            state_image.device,
            state_image.dtype,
            self.training,
            self.modality_dropout_probability,
            self.fusion_mode,
        )
        self._last_modality_keep = (image_keep.detach(), point_keep.detach())
        state_image = state_image * image_keep
        goal_image = goal_image * image_keep
        state_points = state_points * point_keep
        goal_points = goal_points * point_keep
        state = torch.cat([state_image, state_points], dim=-1)
        goal = torch.cat([goal_image, goal_points], dim=-1)
        return torch.cat([state, goal], dim=-1)


class ContrastiveFusedObjectPointCloudQf(ContrastiveObjectPointCloudQf):
    """Slot-wise contrastive critic using both RGB and object tokens."""

    def __init__(
            self,
            hidden_sizes,
            representation_dim,
            action_dim,
            imsize=48,
            **kwargs,
    ):
        self.modality_dropout_probability = float(
            kwargs.pop('modality_dropout_probability', 0.2))
        self.fusion_mode = kwargs.pop('fusion_mode', 'both')
        modality_keep_masks(
            1, torch.device('cpu'), torch.float32, False,
            self.modality_dropout_probability, self.fusion_mode)
        layer_norm = bool(kwargs.get('layer_norm', False))
        super().__init__(
            hidden_sizes=hidden_sizes,
            representation_dim=representation_dim,
            action_dim=action_dim,
            **kwargs,
        )
        self.imsize = int(imsize)
        self._img_encoder = make_fusion_image_encoder(
            self.imsize,
            layer_norm,
            hidden_init=kwargs.get('hidden_init', nn.init.xavier_uniform_),
        )
        fused_token_size = (
            self._point_encoder.token_size + self._img_encoder.conv_output_flat_size
        )
        mlp_kwargs = dict(kwargs)
        for key in (
                'num_slots', 'points_per_slot', 'point_dim',
                'pointnet_hidden_channels', 'pointnet_output_size',
                'pointnet_projection_head', 'pointnet_layer_norm',
                'use_slot_embeddings',
                'use_centroids', 'use_attention', 'attention_num_layers',
                'attention_num_heads', 'attention_feedforward_size',
                'attention_dropout', 'repr_norm', 'repr_norm_temp',
                'repr_log_scale', 'twin_q', 'num_points', 'img_encoder_arch',
                'use_image_obs', 'obs_dim'):
            mlp_kwargs.pop(key, None)
        mlp_kwargs['layer_norm'] = layer_norm
        self._sa_encoder = Mlp(
            hidden_sizes, representation_dim, fused_token_size + action_dim,
            **mlp_kwargs)
        self._g_encoder = Mlp(
            hidden_sizes, representation_dim, fused_token_size,
            **mlp_kwargs)
        self._sa_encoder2 = Mlp(
            hidden_sizes, representation_dim, fused_token_size + action_dim,
            **mlp_kwargs)
        self._g_encoder2 = Mlp(
            hidden_sizes, representation_dim, fused_token_size,
            **mlp_kwargs)

    def set_fusion_mode(self, mode):
        modality_keep_masks(
            1, torch.device('cpu'), torch.float32, False,
            self.modality_dropout_probability, mode)
        self.fusion_mode = mode

    def _compute_representation(self, obs, action, hidden=None):
        if hidden is None:
            state_image, state_pc, goal_image, goal_pc = split_fused_object_obs_goal(
                obs,
                self.imsize,
                self.num_slots,
                self.points_per_slot,
                self.point_dim,
            )
            state_tokens, state_valid = self._point_encoder.encode_tokens(state_pc)
            goal_tokens, goal_valid = self._point_encoder.encode_tokens(goal_pc)
            state_image = self._img_encoder(state_image).flatten(1)
            goal_image = self._img_encoder(goal_image).flatten(1)
            image_keep, point_keep = modality_keep_masks(
                state_image.shape[0],
                state_image.device,
                state_image.dtype,
                self.training,
                self.modality_dropout_probability,
                self.fusion_mode,
            )
            self._last_modality_keep = (
                image_keep.detach(), point_keep.detach())
            state_image = state_image * image_keep
            goal_image = goal_image * image_keep
            state_tokens = state_tokens * point_keep.unsqueeze(-1)
            goal_tokens = goal_tokens * point_keep.unsqueeze(-1)
            state = torch.cat([
                state_tokens,
                state_image.unsqueeze(1).expand(-1, self.num_slots, -1),
            ], dim=-1)
            goal = torch.cat([
                goal_tokens,
                goal_image.unsqueeze(1).expand(-1, self.num_slots, -1),
            ], dim=-1)
        else:
            state, goal, state_valid, goal_valid = hidden

        expanded_action = action.unsqueeze(1).expand(-1, self.num_slots, -1)
        state_action = torch.cat([state, expanded_action], dim=-1)
        batch_size = state.shape[0]
        if hidden is None:
            sa_encoder, g_encoder = self._sa_encoder, self._g_encoder
        else:
            sa_encoder, g_encoder = self._sa_encoder2, self._g_encoder2
        sa_repr = sa_encoder(
            state_action.reshape(batch_size * self.num_slots, -1)
        ).reshape(batch_size, self.num_slots, self._representation_dim)
        g_repr = g_encoder(
            goal.reshape(batch_size * self.num_slots, -1)
        ).reshape(batch_size, self.num_slots, self._representation_dim)

        if self._repr_norm:
            sa_repr = sa_repr / torch.norm(
                sa_repr, dim=-1, keepdim=True).clamp(min=1e-6)
            g_repr = g_repr / torch.norm(
                g_repr, dim=-1, keepdim=True).clamp(min=1e-6)
            if self._repr_norm_temp:
                sa_repr = sa_repr / torch.exp(self._repr_log_scale)
        return sa_repr, g_repr, (state, goal, state_valid, goal_valid)
