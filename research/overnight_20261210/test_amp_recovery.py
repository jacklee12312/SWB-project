"""Exercise actual half precision backward overflow, scaler, clipping and Adam state."""
import unittest

import torch

from amp_step import MAX_BACKOFFS, checked_step


def run_case(device, initial_scale, objective, *, enabled=True):
    model = torch.nn.Linear(1, 1, bias=False, device=device)
    model.weight.data.fill_(1.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.05, weight_decay=0.)
    scaler = torch.amp.GradScaler(device, init_scale=initial_scale, enabled=enabled)
    attempts = []
    for attempt in range(MAX_BACKOFFS + 1):
        loss = objective(model.weight)
        try:
            norm = checked_step(loss, model, optimizer, scaler, attempt)
        except (FloatingPointError, RuntimeError) as error:
            return model.weight.detach().cpu(), optimizer.state, attempts, error
        if norm is not None:
            state = {k: v.detach().cpu() for k,v in optimizer.state[model.weight].items()}
            return model.weight.detach().cpu(), state, attempts, None
        assert model.weight.item() == 1. and not optimizer.state
        attempts.append(scaler.get_scale())
    raise AssertionError("Unbounded recovery")


class TestAmpRecovery(unittest.TestCase):
    def devices(self):
        return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]

    def test_recovers_without_skipping_or_duplicating_adam_update(self):
        for device in self.devices():
            with self.subTest(device=device):
                loss = lambda w: w.half().float().sum()
                actual, state, scales, error = run_case(device, 262144., loss)
                expected, reference, retries, ref_error = run_case(device, 1024., loss)
                self.assertIsNone(error); self.assertIsNone(ref_error)
                self.assertEqual(scales, [131072., 65536., 32768.]); self.assertEqual(retries, [])
                self.assertTrue(torch.equal(actual, expected)); self.assertLess(actual.item(), 1.)
                self.assertEqual(state["step"].item(), 1.)
                for key in state: self.assertTrue(torch.equal(state[key], reference[key]), key)

    def test_invalid_loss_with_finite_derivative_is_fatal(self):
        for device in self.devices():
            value, state, scales, error = run_case(device, 262144., lambda w: w.sum() + float("inf"))
            self.assertIsInstance(error, FloatingPointError)
            self.assertEqual((value.item(), len(state), scales), (1., 0, []))

    def test_intrinsically_invalid_gradient_is_bounded(self):
        for device in self.devices():
            loss = lambda w: (w - 1.).sqrt().sum()
            for enabled, limit in ((True, MAX_BACKOFFS), (False, 0)):
                value, state, scales, error = run_case(device, 256., loss, enabled=enabled)
                self.assertIsInstance(error, RuntimeError); self.assertIn("non-finite", str(error))
                self.assertEqual((value.item(), len(state), len(scales)), (1., 0, limit))


if __name__ == "__main__":
    print("FP16 recovery devices:", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"], flush=True)
    unittest.main(verbosity=2)
