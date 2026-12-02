"""Optional evaluation-time transforms for a trained fixed-grid classifier."""
from copy import deepcopy

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from local_features import DepthwiseSeparableConv
from models import ClassQueryEncoder


def inference_copy(trained, *, cls_only=True, fold_bn=True):
    """Copy a trained C in eval mode. Load the original checkpoint before calling."""
    if trained.group != 'C' or trained.training:
        raise ValueError('Expected a fixed-grid C classifier in evaluation mode')
    model = deepcopy(trained)
    if cls_only:
        # Same parameter names and computation for CLS, with all 65 keys/values.
        last = model.layers[-1]
        with torch.random.fork_rng(devices=[]):
            replacement = ClassQueryEncoder(last.attention.embed_dim)
        replacement.load_state_dict(last.state_dict(), assign=True)
        model.layers[-1] = replacement.eval()
        model.group = 'cls_only'
    if fold_bn:
        stem = model.local.block1
        stem[0] = fuse_conv_bn_eval(stem[0], stem[1])
        stem[1] = nn.Identity()
        for module in model.local.modules():
            if isinstance(module, DepthwiseSeparableConv):
                module.depthwise = fuse_conv_bn_eval(module.depthwise, module.bn_depth)
                module.bn_depth = nn.Identity()
                module.pointwise = fuse_conv_bn_eval(module.pointwise, module.bn_point)
                module.bn_point = nn.Identity()
        # The other six normalizations follow ReLU and cannot be folded this way.
    return model.eval()
