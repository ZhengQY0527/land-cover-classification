import torch
from torch import nn
from local_features import LocalFeatures, DepthwiseSeparableConv, SEBlock


class Encoder(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x, explain):
        norm = self.norm1(x)
        delta, weights = self.attention(norm, norm, norm, need_weights=explain)
        x = x + delta
        return x + self.mlp(self.norm2(x)), weights



class DistanceEncoder(Encoder):
    """Head-specific bias for the eight Chebyshev distances on the patch grid."""
    def __init__(self, dim):
        super().__init__(dim)
        axis = torch.arange(8)
        coords = torch.cartesian_prod(axis, axis)
        distance = (coords[:, None] - coords[None, :]).abs().amax(-1)
        self.register_buffer("distance", distance, persistent=False)
        self.distance_bias = nn.Parameter(torch.zeros(4, 8))

    def forward(self, x, explain):
        norm = self.norm1(x)
        att = self.attention
        qkv = nn.functional.linear(norm, att.in_proj_weight, att.in_proj_bias)
        q, k, v = qkv.reshape(len(x), x.size(1), 3, 4, -1).permute(2, 0, 3, 1, 4)
        bias = nn.functional.pad(self.distance_bias[:, self.distance], (1, 0, 1, 0))
        if explain:
            weights = ((q @ k.transpose(-1, -2)) * q.size(-1)**-.5 + bias).softmax(-1)
            output = weights @ v
            weights = weights.mean(1)
        else:
            output = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
            weights = None
        x = x + att.out_proj(output.transpose(1, 2).reshape_as(x))
        return x + self.mlp(self.norm2(x)), weights


class ClassQueryEncoder(Encoder):
    """Only the CLS residual is consumed by the final classification head."""
    def forward(self, x, explain):
        norm = self.norm1(x)
        delta, weights = self.attention(norm[:, :1], norm, norm, need_weights=explain)
        cls = x[:, :1] + delta
        return cls + self.mlp(self.norm2(cls)), weights


class ConsensusEncoder(Encoder):
    """Interpolate two CLS attention distributions using one bounded weight per head."""
    def __init__(self, dim):
        super().__init__(dim)
        self.consensus_mix = nn.Parameter(torch.zeros(self.attention.num_heads))

    def readouts(self, tokens, support_order=None):
        n, length, dim = tokens.shape
        heads = self.attention.num_heads
        qkv = nn.functional.linear(self.norm1(tokens), self.attention.in_proj_weight, self.attention.in_proj_bias)
        q, k, v = qkv.reshape(n, length, 3, heads, dim//heads).permute(2, 0, 3, 1, 4)
        scores = (q[:, :, :1] @ k.transpose(-1, -2)) * k.size(-1)**-.5
        unit = nn.functional.normalize(k[:, :, 1:], dim=-1)
        # Mean similarity to the patch population. Keep the CLS key neutral.
        support = (unit * unit.mean(2, keepdim=True)).sum(-1)
        if support_order is not None:
            # Evaluation control: keep all support values, permute their patch assignment.
            support = support.gather(2, support_order[:, None, :].expand_as(support))
        support = nn.functional.pad(support - support.mean(-1, keepdim=True), (1, 0))
        ordinary = scores.softmax(-1)
        supported = (scores + 4 * support.unsqueeze(2)).softmax(-1)
        base = (ordinary @ v).reshape(n,dim)
        difference = ((supported-ordinary) @ v).reshape(n,dim)
        features = torch.cat([tokens[:,0], base, difference], dim=1)
        return features, ordinary, supported

    def decode(self, features):
        cls, base, difference = features.chunk(3, dim=1)
        mix = self.consensus_mix.clamp(0,1)
        adjustment = difference.reshape(len(cls),len(mix),-1) * mix[:,None]
        cls = cls + self.attention.out_proj(base + adjustment.flatten(1))
        return cls + self.mlp(self.norm2(cls))

    def forward(self, x, explain):
        features, ordinary, supported = self.readouts(x)
        weights = None
        if explain:
            mix = self.consensus_mix.clamp(0,1).view(1,-1,1,1)
            weights = (ordinary + mix*(supported-ordinary)).mean(1)
        return self.decode(features).unsqueeze(1), weights


class SpatialEncoder(Encoder):
    """Mix adjacent patch features in the expanded feed-forward representation."""
    def __init__(self, dim):
        super().__init__(dim)
        hidden = dim * 2
        self.neighborhood = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        nn.init.zeros_(self.neighborhood.weight)
        nn.init.zeros_(self.neighborhood.bias)

    def forward(self, x, explain):
        norm = self.norm1(x)
        delta, weights = self.attention(norm, norm, norm, need_weights=explain)
        x = x + delta
        hidden = self.mlp[1](self.mlp[0](self.norm2(x)))
        patches = hidden[:, 1:].transpose(1, 2).reshape(len(x), -1, 8, 8)
        patches = patches + self.neighborhood(patches)
        mixed = torch.cat((hidden[:, :1], patches.flatten(2).transpose(1, 2)), dim=1)
        return x + self.mlp[2](mixed), weights


class RegionalMemoryEncoder(Encoder):
    """Keep fine queries and residuals while attending to pooled regional keys/values."""
    def forward(self, x, explain):
        fine = self.norm1(x)
        grid = fine[:, 1:].transpose(1, 2).reshape(len(x), -1, 8, 8)
        regions = nn.functional.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
        memory = torch.cat([fine[:, :1], regions], dim=1)
        delta, weights = self.attention(fine, memory, memory, need_weights=explain)
        if explain:
            regional = weights[:, :, 1:].reshape(len(x), x.size(1), 4, 4)
            spread = regional.repeat_interleave(2,2).repeat_interleave(2,3).flatten(2) / 4
            weights = torch.cat([weights[:, :, :1], spread], dim=2)
        x = x + delta
        return x + self.mlp(self.norm2(x)), weights


class ConvTokenizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU(),
                                  DepthwiseSeparableConv(32, 64, stride=2))
        self.texture = nn.Sequential(DepthwiseSeparableConv(64, 64), SEBlock(64))
        self.tokens = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(64, dim, 1))

    def forward(self, x):
        x = self.stem(x)
        return self.tokens(x + self.texture(x))


class PatchReadout(nn.Module):
    def __init__(self, dim, attention, num_classes=10):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False) if attention else None
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, 1)
        self.predict = nn.Linear(dim, num_classes)
        nn.init.zeros_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)
        if attention:
            nn.init.zeros_(self.score.weight)
        self.register_buffer("scale", torch.tensor(1.))

    def forward(self, patches):
        patches = self.norm(patches)
        if self.score is None:
            pooled = patches.mean(1)
        else:
            pooled = (self.score(patches).softmax(1) * patches).sum(1)
        return self.scale * self.gate(pooled).sigmoid() * self.predict(pooled)


class Classifier(nn.Module):
    def __init__(self, group, num_classes=10):
        super().__init__()
        if group not in ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'pyramid','regional','distance','cls_only','consensus'):
            raise ValueError(group)
        self.group = group
        dim = 96 if group in ("H", "I") else 128
        if group not in ('A', 'I'):
            width = 192 if group in ('G', 'H') else 256
            self.local = LocalFeatures(width)
            self.project = nn.Conv2d(width, dim, 1)
        if group not in ('B', 'G'):
            self.patch = ConvTokenizer(dim) if group == "I" else nn.Conv2d(3, dim, 8, stride=8)
            self.cls = nn.Parameter(torch.zeros(1, 1, dim))
            if group != 'D':
                self.position = nn.Parameter(torch.empty(1, dim, 8, 8))
                nn.init.trunc_normal_(self.position, std=.02)
            depth = 2 if group in ('F', 'H') else 4
            if group == "I":
                depth = 3
            encoder = {'J': SpatialEncoder, 'distance': DistanceEncoder}.get(group, Encoder)
            self.layers = nn.ModuleList(RegionalMemoryEncoder(dim) if group=='regional' and i>=2
                                        else encoder(dim) for i in range(depth))
            if group in ('distance','cls_only'):
                self.layers[-1] = ClassQueryEncoder(dim)
            if group=='consensus':
                self.layers[-1] = ConsensusEncoder(dim)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))
        if group in ('M','N'):
            self.patch_readout = PatchReadout(dim, attention=group=='N',num_classes=num_classes)
        if group == 'L':
            self.register_buffer('readout_threshold', torch.tensor(1.))
            self.register_buffer('readout_scale', torch.tensor(1.))
        if group in ('K','L'):
            self.local_readout = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))
            nn.init.zeros_(self.local_readout[1].weight)
            nn.init.zeros_(self.local_readout[1].bias)

    def forward(self, x, explain=False, return_readout_inputs=False, return_attention_cache=False):
        if return_attention_cache and self.group!='consensus':
            raise ValueError('Cached last-layer readouts require the consensus encoder')
        if self.group not in ('A', 'I'):
            local = self.project(self.local(x))
            if self.group in ('B', 'G'):
                return self.head(local.mean((2, 3)))
        grid = self.patch(x)
        if self.group not in ('A', 'I'):
            grid = grid + (local.mean((2, 3), keepdim=True) if self.group == 'E' else local)
        if self.group != 'D':
            grid = grid + self.position
        tokens = torch.cat((self.cls.expand(len(x), -1, -1), grid.flatten(2).transpose(1, 2)), 1)
        rollout = None
        for idx, layer in enumerate(self.layers):
            if return_attention_cache and idx==len(self.layers)-1:
                return layer.readouts(tokens)[0]
            if self.group == 'pyramid' and idx == 2:
                fine = tokens[:, 1:].transpose(1, 2).reshape(len(x), -1, 8, 8)
                coarse = nn.functional.avg_pool2d(fine, 2).flatten(2).transpose(1, 2)
                tokens = torch.cat([tokens[:, :1], coarse], dim=1)
                if explain:
                    # Apply the same spatial averaging to attribution paths.
                    fine_paths = rollout[:, 1:].transpose(1, 2).reshape(len(x), -1, 8, 8)
                    coarse_paths = nn.functional.avg_pool2d(fine_paths, 2).flatten(2).transpose(1, 2)
                    rollout = torch.cat([rollout[:, :1], coarse_paths], dim=1)
            tokens, weights = layer(tokens, explain)
            if explain:
                residual = torch.eye(weights.size(-1), device=x.device)[:weights.size(1)]
                weights = weights + residual
                weights = weights / weights.sum(-1, keepdim=True)
                rollout = weights if rollout is None else weights @ rollout
        logits = self.head(tokens[:, 0])
        if self.group in ('M','N'):
            if return_readout_inputs:
                return logits, tokens[:, 1:]
            logits = logits + self.patch_readout(tokens[:, 1:])
        if self.group in ('K','L'):
            pooled = local.mean((2, 3))
            if return_readout_inputs:
                return logits, pooled
            correction = self.local_readout(pooled)
            if self.group == 'L':
                confidence = logits.softmax(1).amax(1, keepdim=True)
                correction = correction * (confidence <= self.readout_threshold) * self.readout_scale
            logits = logits + correction
        return (logits, rollout[:, 0, 1:]) if explain else logits
