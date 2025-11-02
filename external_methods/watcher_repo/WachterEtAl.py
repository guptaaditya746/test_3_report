import datetime
from typing import List, Optional
import numpy as np
import torch
import torch.optim as optim
from torch.autograd import Variable

DECISION_THRESHOLD = 0.5

def compute_loss_numerical(x_np, x_original_np, torch_model, lambda_param, norm):
    """Compute loss using RAW DECISION FUNCTION, not probabilities."""
    
    # Get raw scores (no sigmoid!)
    x_scaled = torch_model.scaler.transform(x_np.reshape(1, -1))
    score = torch_model.model.decision_function(x_scaled)[0]
    threshold = torch_model.threshold
    
    # Prediction loss: want score < threshold
    margin = score - threshold
    pred_loss = max(0, margin) ** 2
    
    # Proximity loss
    if norm == 1:
        cost = np.sum(np.abs(x_np - x_original_np))
    else:
        cost = np.sum((x_np - x_original_np) ** 2)
    
    loss = pred_loss + lambda_param * cost
    return loss


def compute_gradient_numerical(x_np, x_original_np, torch_model, lambda_param, norm, epsilon=None):
    """
    Compute numerical gradient using finite differences with adaptive epsilon.
    """
    if epsilon is None:
        # Adaptive: scale epsilon by the magnitude of features
        feature_magnitude = np.max(np.abs(x_np))
        epsilon = max(1e-4, feature_magnitude * 1e-5)  # Scale-aware
    
    gradient = np.zeros_like(x_np)
    
    for i in range(len(x_np)):
        # Use scaled epsilon for each feature
        eps_i = epsilon * (1 + np.abs(x_np[i]))
        
        # Perturb positively
        x_plus = x_np.copy()
        x_plus[i] += eps_i
        loss_plus = compute_loss_numerical(x_plus, x_original_np, torch_model, lambda_param, norm)
        
        # Perturb negatively
        x_minus = x_np.copy()
        x_minus[i] -= eps_i
        loss_minus = compute_loss_numerical(x_minus, x_original_np, torch_model, lambda_param, norm)
        
        # Central difference
        grad_i = (loss_plus - loss_minus) / (2 * eps_i)
        gradient[i] = grad_i
    
    return gradient


def wachter_recourse(
    torch_model,
    x: np.ndarray,
    lr: float = 0.1,
    lambda_param: float = 0.001,
    n_iter: int = 5000,
    t_max_min: float = 1.0,
    norm: int = 1,
) -> tuple:
    """Fixed Wachter with adaptive epsilon."""
    
    if x.ndim == 1:
        x = x.reshape(1, -1)
    
    x_np = x.copy().astype(np.float64)
    x_new = x_np.copy()
    loss_trace = []
    
    t0 = datetime.datetime.now()
    t_max = datetime.timedelta(minutes=t_max_min)
    
    for it in range(n_iter):
        # Compute loss
        x_scaled = torch_model.scaler.transform(x_new.reshape(1, -1))
        score = torch_model.model.decision_function(x_scaled)[0]
        threshold = torch_model.threshold
        
        margin = score - threshold
        pred_loss = max(0, margin) ** 2
        cost = np.sum(np.abs(x_new - x_np)) if norm == 1 else np.sum((x_new - x_np) ** 2)
        loss = pred_loss + lambda_param * cost
        
        # Adaptive epsilon based on feature scale
        feature_magnitude = np.max(np.abs(x_new))
        epsilon = max(1e-4, feature_magnitude * 1e-4)  # Larger epsilon!
        
        # Compute numerical gradient
        gradient = np.zeros_like(x_new)
        for i in range(len(x_new)):
            eps_i = epsilon * (1 + np.abs(x_new[i]))
            
            x_plus = x_new.copy()
            x_plus[i] += eps_i
            x_plus_scaled = torch_model.scaler.transform(x_plus.reshape(1, -1))
            score_plus = torch_model.model.decision_function(x_plus_scaled)[0]
            margin_plus = score_plus - threshold
            pred_loss_plus = max(0, margin_plus) ** 2
            cost_plus = np.sum(np.abs(x_plus - x_np)) if norm == 1 else np.sum((x_plus - x_np) ** 2)
            loss_plus = pred_loss_plus + lambda_param * cost_plus
            
            x_minus = x_new.copy()
            x_minus[i] -= eps_i
            x_minus_scaled = torch_model.scaler.transform(x_minus.reshape(1, -1))
            score_minus = torch_model.model.decision_function(x_minus_scaled)[0]
            margin_minus = score_minus - threshold
            pred_loss_minus = max(0, margin_minus) ** 2
            cost_minus = np.sum(np.abs(x_minus - x_np)) if norm == 1 else np.sum((x_minus - x_np) ** 2)
            loss_minus = pred_loss_minus + lambda_param * cost_minus
            
            gradient[i] = (loss_plus - loss_minus) / (2 * eps_i)
        
        grad_norm = np.linalg.norm(gradient)
        loss_trace.append({"iter": it, "loss": loss, "margin": margin, "grad_norm": grad_norm})
        
        if it % 100 == 0 or it < 10:
            print(f"[DEBUG] Iter {it}: loss={loss:.6f}, margin={margin:.4f}, "
                  f"grad_norm={grad_norm:.6f}, epsilon={epsilon:.6f}")
        
        if datetime.datetime.now() - t0 > t_max:
            return None, loss_trace
        
        if margin < 0:
            print(f"✓ CF found after {it} iterations (margin={margin:.4f})")
            return x_new.squeeze(), loss_trace
        
        # Update
        x_new = x_new - lr * gradient
    
    print("✗ No CF found within n_iter")
    return x_new.squeeze(), loss_trace


from scipy.optimize import minimize

def objective(x_flat, x_original, torch_model, lambda_param):
    """Loss function for scipy.optimize"""
    x_new = x_flat.reshape(1, -1)
    x_scaled = torch_model.scaler.transform(x_new)
    score = torch_model.model.decision_function(x_scaled)[0]
    threshold = torch_model.threshold
    
    margin = score - threshold
    pred_loss = max(0, margin) ** 2
    cost = np.sum(np.abs(x_new - x_original))
    
    return pred_loss + lambda_param * cost

def wachter_recourse_gradient_free(
    torch_model,
    x: np.ndarray,
    lambda_param: float = 0.001,
    max_iter: int = 1000,
) -> tuple:
    """Wachter using gradient-free optimization."""
    
    if x.ndim == 1:
        x = x.reshape(1, -1)
    
    x_np = x.copy().flatten()
    
    # Use Nelder-Mead (simplex method) - no gradients needed!
    result = minimize(
        objective,
        x_np,
        args=(x.reshape(1, -1), torch_model, lambda_param),
        method='Nelder-Mead',
        options={'maxiter': max_iter, 'disp': True}
    )
    
    x_final = result.x.reshape(1, -1)
    
    # Check if valid
    x_scaled = torch_model.scaler.transform(x_final)
    score = torch_model.model.decision_function(x_scaled)[0]
    margin = score - torch_model.threshold
    
    print(f"Final margin: {margin:.4f}, iterations: {result.nit}")
    
    if margin < 0:
        print("✓ Valid CF found")
        return x_final.squeeze(), []
    else:
        print("✗ No valid CF found")
        return x_final.squeeze(), []

from scipy.optimize import differential_evolution

def wachter_recourse_genetic(
    torch_model,
    x: np.ndarray,
    lambda_param: float = 0.001,
    max_iter: int = 1000,
) -> tuple:
    """Wachter using genetic algorithm."""
    
    if x.ndim == 1:
        x = x.reshape(1, -1)
    
    # Define bounds (allow 20% deviation from original)
    bounds = [(x[0, i] * 0.8, x[0, i] * 1.2) for i in range(x.shape[1])]
    
    result = differential_evolution(
        objective,
        bounds,
        args=(x, torch_model, lambda_param),
        maxiter=max_iter,
        disp=True,
        seed=42
    )
    
    x_final = result.x.reshape(1, -1)
    
    # Check validity
    x_scaled = torch_model.scaler.transform(x_final)
    score = torch_model.model.decision_function(x_scaled)[0]
    margin = score - torch_model.threshold
    
    print(f"Final margin: {margin:.4f}")
    
    return x_final.squeeze(), []
