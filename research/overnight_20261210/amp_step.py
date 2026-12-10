"""Verified optimizer update with bounded, same-minibatch retry for FP16 backward overflow."""
import torch

MAX_BACKOFFS = 8


def checked_step(loss, model, optimizer, scaler, attempt):
    """Return the unclipped norm on a real optimizer step, or None to recompute this minibatch."""
    if not torch.isfinite(loss.detach()).all().item():
        raise FloatingPointError("Nonfinite minibatch loss before backward")
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    try:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
    except RuntimeError as error:
        if "non-finite" not in str(error) or not scaler.is_enabled() or attempt >= MAX_BACKOFFS:
            raise
        if all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
            # A finite-component norm overflow is not covered by GradScaler's found-inf check.
            raise
        previous = scaler.get_scale()
        scaler.step(optimizer)  # unscale_ found a nonfinite component, so this skips the parameter update.
        scaler.update()
        if not 0 < scaler.get_scale() < previous:
            raise RuntimeError("FP16 scaler failed to back off after nonfinite gradients") from error
        optimizer.zero_grad(set_to_none=True)
        return None
    scaler.step(optimizer)
    scaler.update()
    return norm
