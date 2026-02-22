from abc import abstractmethod
from typing import Literal, Optional, Tuple

import torch
from torch import Tensor
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict
from typing_extensions import Annotated


class OptimConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lr: Annotated[float, Parameter(help="Learning rate for optimization")] = 1e-5
    max_grad_norm: Annotated[float, Parameter(help="Maximum gradient norm for gradient clipping")] = 1.0
    skip_grad_norm_threshold: Annotated[
        float | None, Parameter(help="Gradient norm threshold for skipping optimizer step.")
    ] = None

    @abstractmethod
    def build(self, params):
        pass


class AdamWConfig(OptimConfig):
    weight_decay: Annotated[float, Parameter(help="Weight decay coefficient for L2 regularization")] = 0.01
    betas: Annotated[Tuple[float, float], Parameter(help="Beta coefficients for Adam optimizer")] = (0.9, 0.95)
    eps: Annotated[float, Parameter(help="Epsilon value for numerical stability in Adam optimizer")] = 1e-8
    foreach: Annotated[Optional[bool], Parameter(help="Use foreach implementation for AdamW")] = None

    def build(self, params):
        return torch.optim.AdamW(
            params, lr=self.lr, betas=self.betas, eps=self.eps, weight_decay=self.weight_decay, foreach=self.foreach
        )
        
def zeropower_via_newtonschulz5(G: Tensor, 
                                use_bf16=True, 
                                abcvalue=(
                                    (4.01, -9.22, 5.80),
                                    (3.49, -6.38, 3.23),
                                    (3.64, -7.48, 4.43),
                                    (3.46, -5.35, 2.85),
                                    (3.34, -6.21, 3.20),
                                )) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16() if use_bf16 else G
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in abcvalue:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def muon_update(
    p: Tensor,
    grad: Tensor,
    momentum: Tensor,
    beta1: float, 
    beta2: float,
    lr: float,
    wd: float,
    nesterov: bool=True,
    update_rms_compensate: bool=True, 
    update_spectral_compensate: bool=False,
    use_bf16: bool=True,
    decay_after_update: bool=False,
    abcvalue: Tuple[Tuple[float, float, float]]=(
        (4.01, -9.22, 5.80),
        (3.49, -6.38, 3.23),
        (3.34, -6.21, 3.20),
        (3.64, -7.48, 4.43),
        (3.46, -5.35, 2.85),
    )
) -> Tensor:
    
    # compensation
    compensation_coeff = (
        (grad.size(-2) / grad.size(-1))**0.5 if update_spectral_compensate else
        max(1, grad.size(-2) / grad.size(-1))**0.5 if update_rms_compensate else
        1
    )
    if wd != 0 and not decay_after_update:
        p.mul_(1-lr*wd)

    momentum.lerp_(grad, 1-beta2)
    if nesterov:
        grad.lerp_(momentum, 1-beta1)
    else:
        grad.copy_(momentum)
    grad = zeropower_via_newtonschulz5(grad, use_bf16, abcvalue)
    grad.mul_(compensation_coeff)
    p.add_(grad.reshape(p.shape), alpha=-lr)

    if wd != 0 and decay_after_update:
        p.mul_(1-lr*wd)

class MuonEnhanced(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz
    https://kellerjordan.github.io/posts/muon/
    """
    def __init__(
            self, 
            params, 
            lr=0.01, 
            weight_decay=0.01,
            beta1=0.95, 
            beta2=0.95, 
            nesterov=True,
            update_rms_compensate=True,
            update_spectral_compensate=False, 
            use_bf16=True,
            decay_after_update=False,
            abcvalue=(
                (4.01, -9.22, 5.80),
                (3.49, -6.38, 3.23),
                (3.34, -6.21, 3.20),
                (3.64, -7.48, 4.43),
                (3.46, -5.35, 2.85),
            )
        ):
        defaults = dict(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, nesterov=nesterov,
                        update_rms_compensate=update_rms_compensate,
                        update_spectral_compensate=update_spectral_compensate,
                        use_bf16=use_bf16, decay_after_update=decay_after_update, abcvalue=abcvalue)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                muon_update(
                    p=p, 
                    p_orthonorm=state["p_orthonorm"],
                    grad=p.grad,
                    momentum=state["momentum_buffer"], 
                    beta1=group["beta1"],
                    beta2=group["beta2"],
                    lr=group["lr"],
                    wd=group["weight_decay"],
                    nesterov=group["nesterov"],
                    update_rms_compensate=group["update_rms_compensate"],
                    update_spectral_compensate=group["update_spectral_compensate"],
                    use_bf16=group["use_bf16"],
                    decay_after_update=group["decay_after_update"],
                    abcvalue=group["abcvalue"]
                )
        return loss
    

class MuonConfig(OptimConfig):
    weight_decay: Annotated[float, Parameter(help="Weight decay coefficient for L2 regularization")] = 0.01
    beta1: Annotated[float, Parameter(help="Beta coefficient for first moment")] = 0.95
    beta2: Annotated[float, Parameter(help="Beta coefficient for second moment")] = 0.95
    nesterov: Annotated[bool, Parameter(help="Whether to use Nesterov momentum")] = True
    update_rms_compensate: Annotated[bool, Parameter(help="Whether to use RMS compensation")] = True
    update_spectral_compensate: Annotated[bool, Parameter(help="Whether to use spectral compensation")] = False
    use_bf16: Annotated[bool, Parameter(help="Whether to use bfloat16")] = True
    decay_after_update: Annotated[bool, Parameter(help="Whether to decay after update")] = False
    abcvalue: Annotated[Tuple[Tuple[float, float, float]], Parameter(help="ABC values for zeropower")] = (
        (4.01, -9.22, 5.80),
        (3.49, -6.38, 3.23),
        (3.34, -6.21, 3.20),
        (3.64, -7.48, 4.43),
        (3.46, -5.35, 2.85),
    )
    def build(self, params):
        return MuonEnhanced(
            params, 
            lr=self.lr, 
            weight_decay=self.weight_decay, 
            beta1=self.beta1, 
            beta2=self.beta2, 
            nesterov=self.nesterov, 
            update_rms_compensate=self.update_rms_compensate, 
            update_spectral_compensate=self.update_spectral_compensate, 
            use_bf16=self.use_bf16, decay_after_update=self.decay_after_update, abcvalue=self.abcvalue)

class LRConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lr_type: Annotated[Literal["cosine", "linear", "constant"], Parameter(help="Type of learning rate schedule")] = (
        "constant"
    )
    warmup_ratio: Annotated[float, Parameter(help="Ratio of warmup steps to total training steps")] = 0.03
    lr_min: Annotated[float, Parameter(help="Minimum learning rate for optimization")] = 1e-6
