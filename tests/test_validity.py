import torch

from nanollm.posttrain.validity import invalid_nll


def test_format_objective_agrees_with_direct_vocabulary_gradients():
    torch.manual_seed(9013)
    logits = torch.randn(4, 100, requires_grad=True)
    legal = torch.rand(4, 19) < 0.4
    legal[:, 0] = True
    legal[:, -1] = False
    total = logits.softmax(-1)
    expected = -torch.where(legal, total[:, :19], 0).sum(1).log()
    result = invalid_nll(logits[:, :19], logits[:, 19:].logsumexp(1), legal)
    torch.testing.assert_close(result, expected)
    (first,) = torch.autograd.grad(result.sum(), logits, retain_graph=True)
    (second,) = torch.autograd.grad(expected.sum(), logits)
    torch.testing.assert_close(first, second)
    assert (first[:, :19][legal] < 0).all()
    assert (first[:, :19][~legal] > 0).all()
    assert (first[:, 19:] > 0).all()


def test_small_or_large_legal_mass_is_finite():
    logits = torch.tensor([[-1200, 1], [1200, 1]], dtype=torch.float32, requires_grad=True)
    z = torch.zeros(2)
    mask = torch.tensor([[True, False], [True, False]])
    nll = invalid_nll(logits, z, mask)
    assert nll[0] > 1200 and nll[1] == 0
    nll.mean().backward()
    assert torch.isfinite(logits.grad).all()
