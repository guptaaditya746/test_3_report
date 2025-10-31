import datetime
from typing import List, Optional

# TODO https://github.com/e-delaney/Instance-Based_CFE_TSC/blob/main/W-CF/Wachter_Counterfactuals_Multiclass_CBF.ipynb
# TODO is this working correctly
import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.autograd import Variable

DECISION_THRESHOLD = 0.5


def wachter_recourse(
    torch_model,
    x: np.ndarray,
    lr: float = 0.01,
    lambda_param: float = 0.01,
    n_iter: int = 1000,
    t_max_min: float = 1.0,
    norm: int = 1,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Generates counterfactual example according to Wachter et.al for input instance x
    Parameters
    ----------
    torch_model: black-box-model to discover
    x: factual to explain

    lr: learning rate for gradient descent.
    lambda_param: weight factor for feature_cost.
    n_iter: maximum number of iteration
    t_max_min: maximum time of search in minutes.
    norm: L-norm to calculate cost.
    device: The torch device to use ('cpu' or 'cuda'). Autodetects if None.
    Returns
    -------
    Counterfactual example as np.ndarray
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # returns counterfactual instance
    torch.manual_seed(0)

    x = torch.from_numpy(x).float().to(device)
    lamb = torch.tensor(lambda_param).float().to(device)
    x_new = Variable(x.clone(), requires_grad=True)

    optimizer = optim.Adam([x_new], lr, amsgrad=True)
    softmax = nn.Softmax(dim=1)

    # For anomaly detection, the target is always the "normal" class (class 0)
    # We want P(anom) to be < 0.5, which is equivalent to P(normal) > 0.5
    target_class = 0  # The "normal" class
    loss_trace = []

    t0 = datetime.datetime.now()
    t_max = datetime.timedelta(minutes=t_max_min)

    for it in range(n_iter):
        optimizer.zero_grad()

        # Prediction loss (hinge loss)
        # We want to push the probability of the target class (normal) *above* the threshold
        # Note: torch_model is ProbaModelAdapter. It expects a numpy array and returns a numpy array.
        # We must convert types back and forth.
        x_new_np = x_new.cpu().detach().numpy()
        proba_np = torch_model.predict_proba(x_new_np)
        f_x_new_proba = torch.from_numpy(proba_np).float().to(device)
        p_normal = f_x_new_proba[:, target_class]
        pred_loss = torch.square(
            torch.maximum(
                torch.tensor(0.0, device=device), DECISION_THRESHOLD - p_normal
            )
        )

        # Proximity loss (L-norm distance from original)
        cost = torch.dist(x_new, x, norm)

        loss = pred_loss + lamb * cost
        loss.backward()
        optimizer.step()

        loss_trace.append(
            {"iter": it, "loss": loss.item(), "p_anom": 1 - p_normal.item()}
        )

        if datetime.datetime.now() - t0 > t_max:
            print("Timeout - No Counterfactual Explanation Found")
            return None, None

        if p_normal >= DECISION_THRESHOLD:
            print(
                f"Counterfactual Explanation Found after {it+1} iterations (P(normal)={p_normal.item():.4f})"
            )
            return x_new.cpu().detach().numpy().squeeze(axis=0), loss_trace

    print("No counterfactual found within n_iter")
    return x_new.cpu().detach().numpy().squeeze(axis=0), loss_trace
