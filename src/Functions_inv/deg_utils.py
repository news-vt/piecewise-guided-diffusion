import torch

def build_flat_avg_pool_matrix(input_h, input_w, pool_h, pool_w, device):
    out_h = input_h // pool_h
    out_w = input_w // pool_w
    A = torch.zeros(out_h * out_w, input_h * input_w, device=device)

    for i in range(out_h):
        for j in range(out_w):
            for m in range(pool_h):
                for n in range(pool_w):
                    in_row = i * pool_h + m
                    in_col = j * pool_w + n
                    in_index = in_row * input_w + in_col
                    out_index = i * out_w + j
                    A[out_index, in_index] = 1.0 / (pool_h * pool_w)
    return A


def center_mask(H, W, mask_size, device):
    mask = torch.ones((H, W), dtype=torch.bool, device=device)
    start = (H - mask_size) // 2
    end = start + mask_size
    mask[start:end, start:end] = False  # center mask out
    mask_full = mask.repeat(3, 1, 1)  # (3, H, W)
    return mask_full # mask_full can be used for visualization