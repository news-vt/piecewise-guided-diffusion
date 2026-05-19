import torch


from Functions_inv import deg_utils


def add_noise(input, scale):
    return input + scale * torch.randn_like(input)


def sr4_deg(input_img_vec, device):
    C = deg_utils.build_flat_avg_pool_matrix(256, 256, 4, 4, device)
    C = torch.block_diag(C,C,C)
    return  C @ input_img_vec

def sr8_deg(input_img_vec, device):
    C = deg_utils.build_flat_avg_pool_matrix(256, 256, 8, 8, device)
    C = torch.block_diag(C,C,C)
    return  C @ input_img_vec

def inp1_deg(input_img, scale,device):
    mask = deg_utils.center_mask(256,256,128,device)
    return add_noise(input_img, scale) * mask

def inp2_deg(input_img, mask, scale,device):
    return add_noise(input_img, scale) * mask