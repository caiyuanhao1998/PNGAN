import torch
import os
from collections import OrderedDict

def freeze(model):
    for p in model.parameters():
        p.requires_grad=False

def unfreeze(model):
    for p in model.parameters():
        p.requires_grad=True

def is_frozen(model):
    x = [p.requires_grad for p in model.parameters()]
    return not all(x)

def save_checkpoint(model_dir, state, session):
    epoch = state['epoch']
    model_out_path = os.path.join(model_dir,"model_epoch_{}_{}.pth".format(epoch,session))
    torch.save(state, model_out_path)

def checkpoint_state(weights, state_key='state_dict'):
    checkpoint = torch.load(weights, map_location='cpu')
    return state_from_checkpoint(checkpoint, state_key, weights)

def state_from_checkpoint(checkpoint, state_key='state_dict', source='checkpoint'):
    state = checkpoint
    if isinstance(checkpoint, dict):
        state = checkpoint.get(state_key, checkpoint.get('state_dict', checkpoint))
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(value) for value in state.values()):
        raise ValueError("Expected '{}' or a model state dict in {}".format(state_key, source))
    if all(key.startswith('module.') for key in state):
        state = OrderedDict((key[7:], value) for key, value in state.items())
    return state


def load_checkpoint(model, weights, state_key='state_dict'):
    model.load_state_dict(checkpoint_state(weights, state_key), strict=True)


def load_checkpoint_multigpu(model, weights):
    checkpoint = torch.load(weights)
    state_dict = checkpoint["state_dict"]
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] # remove `module.`
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)

def load_start_epoch(weights):
    checkpoint = torch.load(weights)
    epoch = checkpoint["epoch"]
    return epoch

def load_optim(optimizer, weights):
    checkpoint = torch.load(weights)
    optimizer.load_state_dict(checkpoint['optimizer'])
    for p in optimizer.param_groups: lr = p['lr']
    return lr
