import torch
import numpy as np

from Functions_inv import deg_utils


def our_method_sr(model,diffusion,H_out,scale,y,etta,T_start,d_rate,device,k1=.00005):
    Cm = deg_utils.build_flat_avg_pool_matrix(256, 256, d_rate, d_rate, device)
    Cm = torch.block_diag(Cm,Cm,Cm)

    B, C, m = y.shape[0], 3, y.shape[1]
    n = C * H_out**2
    ratio = H_out**2*C/m

    # Noise schedule
    betas = torch.tensor(diffusion.betas, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alpha_bar = torch.sqrt(alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    etta = torch.tensor([etta], dtype=torch.float32, device=device)
    rt = torch.linspace(1, 8, 1000)

    # Generate noise
    x = torch.randn(B,n,device=device, requires_grad=True)
    for t in reversed(range(1, diffusion.num_timesteps)):
        t_tensor = torch.tensor([t], device='cuda')
        # Predict noise ε_θ(x_t, t)
        eps_theta = model(x.view(B,C,H_out,H_out), t_tensor)[:,:3,:,:]
        eps_theta = eps_theta.view(B, n)

        # Get coefficients
        beta_t = betas[t]
        alpha_t = alphas[t]
        sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)
        sqrt_alpha_bar_t = sqrt_alpha_bar[t]
        sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alphas_cumprod[t]
        rt_t = rt[t]
        c1 = etta * torch.sqrt((1 - (alphas_cumprod[t])/(alphas_cumprod[t-1])) * (1-alphas_cumprod[t-1]) /(1-alphas_cumprod[t]))
        c2 = torch.sqrt(1 - alphas_cumprod[t-1] - c1**2)
        
        
        hatx_t = (x - sqrt_one_minus_alpha_bar_t * eps_theta)/torch.sqrt(alphas_cumprod[t])
        epsilon = torch.randn(B,n,device=device)
        if(t_tensor>T_start):
            mat =  ((y - hatx_t @ Cm.T) @ Cm)/(scale**2 + rt_t**2/ratio)
            mat_x = (mat.detach() * hatx_t).sum()
            guidance = torch.autograd.grad(mat_x, x, retain_graph=True)[0]
            guidance = guidance.detach()
          
        else:
            guidance = k1 * (1/scale**2) * (y - x @ Cm.T / sqrt_alpha_bar_t) @ Cm                                                                                                           
        x = torch.sqrt(alphas_cumprod[t-1]) * hatx_t + c1 * epsilon + c2 * eps_theta + torch.sqrt(alphas_cumprod[t]) * guidance
        x  = x.detach()
        x.requires_grad = True
    return (x.view(B,C,H_out,H_out))




def our_method_inp(model,diffusion,H_out,scale,y,etta,T_end,mask,device):
    
    B, C, m = y.shape[0], 3, y.shape[1]
    n = C * H_out**2

    # Noise schedule
    betas = torch.tensor(diffusion.betas, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alpha_bar = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    etta = torch.tensor([etta], dtype=torch.float32, device=device)
    rt = torch.linspace(1, 8, 1000)    
    s = mask.view(-1)
  
    # Generate noise
    x = torch.randn(B,n,device=device, requires_grad=True)
     
    # Denoising Loop:
    for t in reversed(range(1, diffusion.num_timesteps)):
        t_tensor = torch.tensor([t], device='cuda')
        # Predict noise epsilon_theta(x_t, t)
        eps_theta = model(x.view(B,C,H_out,H_out), t_tensor)[:,:3,:,:]
        eps_theta = eps_theta.view(B, n)

        # Get coefficients
        beta_t = betas[t]
        alpha_t = alphas[t]
        sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)
        sqrt_alpha_bar_t = sqrt_alpha_bar[t]
        sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alphas_cumprod[t]
        rt_t = rt[t]
        c1 = etta * torch.sqrt((1 - (alphas_cumprod[t])/(alphas_cumprod[t-1])) * (1-alphas_cumprod[t-1]) /(1-alphas_cumprod[t]))
        c2 = torch.sqrt(1 - alphas_cumprod[t-1] - c1**2)
        
        
        hatx_t = (x - sqrt_one_minus_alpha_bar_t * eps_theta)/torch.sqrt(alphas_cumprod[t])  
        epsilon = torch.randn(B,n,device=device)

        if(t_tensor>T_end):
                        
            mat = (y - s.unsqueeze(0) * hatx_t) * ((1 / (rt_t**2 * s + scale**2)) * s).unsqueeze(0)
            mat_x = (mat.detach() * hatx_t).sum()
            guidance = torch.autograd.grad(mat_x, x, retain_graph=True)[0]
            guidance = guidance.detach()
        else:
            # Estimate the mean of x_{t-1}
            #mean = sqrt_recip_alpha_t * x - beta_t / sqrt_one_minus_alpha_bar_t * eps_theta + (beta_t/scale**2) * (y - s.unsqueeze(0) * x) * s.unsqueeze(0) /100
            #guidance = (1/scale**2) * (y - s.unsqueeze(0) * x) * s.unsqueeze(0) * .00002
            guidance = (1/scale**2) * (y - s.unsqueeze(0) * x /sqrt_alpha_bar_t) * s.unsqueeze(0) * .000005
            sqrt_alpha_bar_t
        x = torch.sqrt(alphas_cumprod[t-1]) * hatx_t + c1 * epsilon + c2 * eps_theta + torch.sqrt(alphas_cumprod[t]) * guidance

        x  = x.detach()
        x.requires_grad = True
    return (x.view(B,C,H_out,H_out))








def our_method_sr_cc(model,diffusion,H_out,scale,y,etta,T_start,d_rate,label_tensor,device,k1=.00005):
    Cm = deg_utils.build_flat_avg_pool_matrix(256, 256, d_rate, d_rate, device)
    Cm = torch.block_diag(Cm,Cm,Cm)

    B, C, m = y.shape[0], 3, y.shape[1]
    n = C * H_out**2
    ratio = H_out**2*C/m

    # Noise schedule
    betas = torch.tensor(diffusion.betas, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alpha_bar = torch.sqrt(alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    etta = torch.tensor([etta], dtype=torch.float32, device=device)
    rt = torch.linspace(1, 8, 1000)

    # Generate noise
    x = torch.randn(B,n,device=device, requires_grad=True)
    for t in reversed(range(1, diffusion.num_timesteps)):
        t_tensor = torch.tensor([t], device='cuda')
        # Predict noise ε_θ(x_t, t)
        eps_theta = model(x.view(B,C,H_out,H_out), t_tensor,y=label_tensor)[:,:3,:,:]
        eps_theta = eps_theta.view(B, n)

        # Get coefficients
        beta_t = betas[t]
        alpha_t = alphas[t]
        sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)
        sqrt_alpha_bar_t = sqrt_alpha_bar[t]
        sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alphas_cumprod[t]
        rt_t = rt[t]
        c1 = etta * torch.sqrt((1 - (alphas_cumprod[t])/(alphas_cumprod[t-1])) * (1-alphas_cumprod[t-1]) /(1-alphas_cumprod[t]))
        c2 = torch.sqrt(1 - alphas_cumprod[t-1] - c1**2)
        
        
        hatx_t = (x - sqrt_one_minus_alpha_bar_t * eps_theta)/torch.sqrt(alphas_cumprod[t])
        epsilon = torch.randn(B,n,device=device)
        if(t_tensor>T_start):
            mat =  ((y - hatx_t @ Cm.T) @ Cm)/(scale**2 + rt_t**2/ratio)
            mat_x = (mat.detach() * hatx_t).sum()
            guidance = torch.autograd.grad(mat_x, x, retain_graph=True)[0]
            guidance = guidance.detach()
          
        else:
            guidance = k1 * (1/scale**2) * (y - x @ Cm.T / sqrt_alpha_bar_t) @ Cm
                                                                                                                   
        x = torch.sqrt(alphas_cumprod[t-1]) * hatx_t + c1 * epsilon + c2 * eps_theta + torch.sqrt(alphas_cumprod[t]) * guidance
        x  = x.detach()
        x.requires_grad = True
    return (x.view(B,C,H_out,H_out))



def our_method_inp_cc(model,diffusion,H_out,scale,y,etta,T_end,mask,label_tensor,device):
    
    B, C, m = y.shape[0], 3, y.shape[1]
    n = C * H_out**2

    # Noise schedule
    betas = torch.tensor(diffusion.betas, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alpha_bar = torch.sqrt(alphas_cumprod)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    etta = torch.tensor([etta], dtype=torch.float32, device=device)
    rt = torch.linspace(1, 8, 1000)    
    s = mask.view(-1)
  
    # Generate noise
    x = torch.randn(B,n,device=device, requires_grad=True)
     
    # Denoising Loop:
    for t in reversed(range(1, diffusion.num_timesteps)):
        t_tensor = torch.tensor([t], device='cuda')
        # Predict noise epsilon_theta(x_t, t)
        eps_theta = model(x.view(B,C,H_out,H_out), t_tensor, y = label_tensor)[:,:3,:,:]
        eps_theta = eps_theta.view(B, n)

        # Get coefficients
        beta_t = betas[t]
        alpha_t = alphas[t]
        sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)
        sqrt_alpha_bar_t = sqrt_alpha_bar[t]
        sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alphas_cumprod[t]
        rt_t = rt[t]
        c1 = etta * torch.sqrt((1 - (alphas_cumprod[t])/(alphas_cumprod[t-1])) * (1-alphas_cumprod[t-1]) /(1-alphas_cumprod[t]))
        c2 = torch.sqrt(1 - alphas_cumprod[t-1] - c1**2)
        
        
        hatx_t = (x - sqrt_one_minus_alpha_bar_t * eps_theta)/torch.sqrt(alphas_cumprod[t])  
        epsilon = torch.randn(B,n,device=device)

        if(t_tensor>T_end):
                        
            mat = (y - s.unsqueeze(0) * hatx_t) * ((1 / (rt_t**2 * s + scale**2)) * s).unsqueeze(0)
            mat_x = (mat.detach() * hatx_t).sum()
            guidance = torch.autograd.grad(mat_x, x, retain_graph=True)[0]
            guidance = guidance.detach()
        else:
            # Estimate the mean of x_{t-1}
            #mean = sqrt_recip_alpha_t * x - beta_t / sqrt_one_minus_alpha_bar_t * eps_theta + (beta_t/scale**2) * (y - s.unsqueeze(0) * x) * s.unsqueeze(0) /100
            #guidance = (1/scale**2) * (y - s.unsqueeze(0) * x / sqrt_alpha_bar_t) * s.unsqueeze(0) * .00002
            guidance = (1/scale**2) * (y - s.unsqueeze(0) * x / sqrt_alpha_bar_t) * s.unsqueeze(0) * .000005
        x = torch.sqrt(alphas_cumprod[t-1]) * hatx_t + c1 * epsilon + c2 * eps_theta + torch.sqrt(alphas_cumprod[t]) * guidance
        

        x  = x.detach()
        x.requires_grad = True
    return (x.view(B,C,H_out,H_out))