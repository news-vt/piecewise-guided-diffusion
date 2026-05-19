import torchvision.transforms as transforms
from PIL import Image
import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch
import lpips


def image_load(img_path, device):
    transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),  # converts to [0,1]
    transforms.Lambda(lambda x: x * 2 - 1)  # scale to [-1, 1]
    ])
    x = Image.open(img_path).convert('RGB')
    x = transform(x).to(device)
    return x





def compute_average_psnr(gt_dir, restored_dir, image_format='jpg', num_images=50):
    psnr_values = []

    for i in range(1, num_images + 1):
        gt_path = os.path.join(gt_dir, f"{i}.{image_format}")
        restored_path = os.path.join(restored_dir, f"{i}.{image_format}")

        gt_img = cv2.imread(gt_path)
        restored_img = cv2.imread(restored_path)

        if gt_img is None or restored_img is None:
            raise FileNotFoundError(f"Missing image at index {i}: {gt_path} or {restored_path}")

        gt_img_resized = cv2.resize(gt_img, (256, 256), interpolation=cv2.INTER_CUBIC)
        gt_img_resized = cv2.cvtColor(gt_img_resized, cv2.COLOR_BGR2RGB)
        restored_img = cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB)

        psnr_value = psnr(gt_img_resized, restored_img, data_range=255)
        psnr_values.append(psnr_value)

    return np.mean(psnr_values)


def evaluate_psnrs_all_Ts_and_problems(root_dir, gt_dir, problems, T_start=1000, T_end=800, T_step=-20, image_format='jpg', num_images=50):
    results = {}
    T_values = list(range(T_start, T_end - 1, T_step))  # e.g., [1000, 980, ..., 800]

    for T in T_values:
        T_folder = f"T{T}"
        T_path = os.path.join(root_dir, T_folder)
        if not os.path.isdir(T_path):
            print(f"Skipping missing T folder: {T_path}")
            continue

        results[T] = {}
        for problem in problems:
            restored_dir = os.path.join(T_path, problem)

            if not os.path.isdir(restored_dir):
                print(f"Warning: missing restored folder for {problem} at T={T}")
                continue

            try:
                avg_psnr = compute_average_psnr(gt_dir, restored_dir, image_format, num_images)
                results[T][problem] = avg_psnr
                print(f"T={T}, Problem={problem} => PSNR: {avg_psnr:.2f} dB")
            except FileNotFoundError as e:
                print(f"Error processing T={T}, Problem={problem}: {e}")
                continue

    # Reorganize results into per-problem arrays
    problem_psnrs = {p: [] for p in problems}
    for p in problems:
        for T in T_values:
            psnr_val = results.get(T, {}).get(p, None)
            problem_psnrs[p].append(psnr_val if psnr_val is not None else float("nan"))

    return results, problem_psnrs, T_values



def compute_average_ssim(gt_dir, restored_dir, image_format='jpg', num_images=50):
    ssim_values = []

    for i in range(1, num_images + 1):
        gt_path = os.path.join(gt_dir, f"{i}.{image_format}")
        restored_path = os.path.join(restored_dir, f"{i}.{image_format}")

        gt_img = cv2.imread(gt_path)
        restored_img = cv2.imread(restored_path)

        if gt_img is None or restored_img is None:
            raise FileNotFoundError(f"Missing image at index {i}: {gt_path} or {restored_path}")

        gt_img_resized = cv2.resize(gt_img, (256, 256), interpolation=cv2.INTER_CUBIC)
        gt_img_resized = cv2.cvtColor(gt_img_resized, cv2.COLOR_BGR2RGB)
        restored_img = cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB)

        ssim_value = ssim(gt_img_resized, restored_img, channel_axis=2, data_range=255)
        ssim_values.append(ssim_value)

    return np.mean(ssim_values)


def evaluate_ssims_all_Ts_and_problems(root_dir, gt_dir, problems, T_start=1000, T_end=800, T_step=-20, image_format='jpg', num_images=50):
    results = {}
    T_values = list(range(T_start, T_end - 1, T_step))  # [1000, 980, ..., 800]

    for T in T_values:
        T_folder = f"T{T}"
        T_path = os.path.join(root_dir, T_folder)
        if not os.path.isdir(T_path):
            print(f"Skipping missing T folder: {T_path}")
            continue

        results[T] = {}
        for problem in problems:
            restored_dir = os.path.join(T_path, problem)

            if not os.path.isdir(restored_dir):
                print(f"Warning: missing restored folder for {problem} at T={T}")
                continue

            try:
                avg_ssim = compute_average_ssim(gt_dir, restored_dir, image_format, num_images)
                results[T][problem] = avg_ssim
                print(f"T={T}, Problem={problem} => SSIM: {avg_ssim:.4f}")
            except FileNotFoundError as e:
                print(f"Error processing T={T}, Problem={problem}: {e}")
                continue

    # Reorganize results into per-problem arrays
    problem_ssims = {p: [] for p in problems}
    for p in problems:
        for T in T_values:
            ssim_val = results.get(T, {}).get(p, None)
            problem_ssims[p].append(ssim_val if ssim_val is not None else float("nan"))

    return results, problem_ssims, T_values




def compute_average_lpips(gt_dir, restored_dir, image_format='jpg', num_images=50, net='alex'):
    loss_fn = lpips.LPIPS(net=net)  # 'alex' | 'vgg' | 'squeeze'
    lpips_values = []

    for i in range(1, num_images + 1):
        gt_path = os.path.join(gt_dir, f"{i}.{image_format}")
        restored_path = os.path.join(restored_dir, f"{i}.{image_format}")

        gt_img = cv2.imread(gt_path)
        restored_img = cv2.imread(restored_path)

        if gt_img is None or restored_img is None:
            raise FileNotFoundError(f"Missing image at index {i}: {gt_path} or {restored_path}")

        gt_img_resized = cv2.resize(gt_img, (256, 256), interpolation=cv2.INTER_CUBIC)
        gt_img_resized = cv2.cvtColor(gt_img_resized, cv2.COLOR_BGR2RGB)
        restored_img = cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB)

        # Convert to tensor and normalize to [-1, 1]
        gt_tensor = torch.tensor(gt_img_resized).permute(2, 0, 1).float() / 127.5 - 1.0
        restored_tensor = torch.tensor(restored_img).permute(2, 0, 1).float() / 127.5 - 1.0

        # Add batch dimension
        gt_tensor = gt_tensor.unsqueeze(0)
        restored_tensor = restored_tensor.unsqueeze(0)

        with torch.no_grad():
            dist = loss_fn(gt_tensor, restored_tensor)
        lpips_values.append(dist.item())

    return np.mean(lpips_values)


def evaluate_lpips_all_Ts_and_problems(root_dir, gt_dir, problems, T_start=1000, T_end=800, T_step=-20, image_format='jpg', num_images=50, net='alex'):
    results = {}
    T_values = list(range(T_start, T_end - 1, T_step))  # [1000, 980, ..., 800]

    for T in T_values:
        T_folder = f"T{T}"
        T_path = os.path.join(root_dir, T_folder)
        if not os.path.isdir(T_path):
            print(f"Skipping missing T folder: {T_path}")
            continue

        results[T] = {}
        for problem in problems:
            restored_dir = os.path.join(T_path, problem)

            if not os.path.isdir(restored_dir):
                print(f"Warning: missing restored folder for {problem} at T={T}")
                continue

            try:
                avg_lpips = compute_average_lpips(gt_dir, restored_dir, image_format, num_images, net)
                results[T][problem] = avg_lpips
                print(f"T={T}, Problem={problem} => LPIPS: {avg_lpips:.4f}")
            except FileNotFoundError as e:
                print(f"Error processing T={T}, Problem={problem}: {e}")
                continue

    # Reorganize results into per-problem arrays
    problem_lpips = {p: [] for p in problems}
    for p in problems:
        for T in T_values:
            val = results.get(T, {}).get(p, None)
            problem_lpips[p].append(val if val is not None else float("nan"))

    return results, problem_lpips, T_values