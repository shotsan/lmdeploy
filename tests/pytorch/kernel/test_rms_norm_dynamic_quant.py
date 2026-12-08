import pytest
import torch

from lmdeploy.pytorch.kernels.cuda.w8a8_triton_kernels import rms_norm_dynamic_quant


@pytest.mark.parametrize('quant_dtype', [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize('feat_size', [16, 24])
def test_rms_norm_dynamic_quant_strided_2d_and_residual(quant_dtype, feat_size):
    """2D row-strided and transposed views must match contiguous inputs without OOB writes."""
    torch.manual_seed(0)
    rows = 4
    w = torch.randn(feat_size, device='cuda', dtype=torch.float16)

    buf_x = torch.randn(rows, 2 * feat_size, device='cuda', dtype=torch.float16)
    x_slice = buf_x[:, :feat_size]
    y_ref, s_ref = rms_norm_dynamic_quant(x_slice.contiguous(), w, eps=1e-5, quant_dtype=quant_dtype)
    y_got, s_got = rms_norm_dynamic_quant(x_slice, w, eps=1e-5, quant_dtype=quant_dtype)
    assert y_got.is_contiguous()
    assert torch.equal(y_got, y_ref)
    torch.testing.assert_close(s_got, s_ref)

    # Transposed 2D view (stride(-1) != 1)
    x_t = torch.randn(feat_size, rows, device='cuda', dtype=torch.float16).t()
    yt_ref, st_ref = rms_norm_dynamic_quant(x_t.contiguous(), w, eps=1e-5, quant_dtype=quant_dtype)
    yt_got, st_got = rms_norm_dynamic_quant(x_t, w, eps=1e-5, quant_dtype=quant_dtype)
    assert torch.equal(yt_got, yt_ref)
    torch.testing.assert_close(st_got, st_ref)

    # Fused add + rms_norm_dynamic_quant with strided residual (both with strided and contiguous x)
    buf_r = torch.randn(rows, 2 * feat_size, device='cuda', dtype=torch.float16)
    r_slice = buf_r[:, :feat_size]
    for x_in in (x_slice, x_slice.contiguous()):
        yr_ref, sr_ref, out_res_ref = rms_norm_dynamic_quant(
            x_in.contiguous(), w, eps=1e-5, residual=r_slice.contiguous(), quant_dtype=quant_dtype)
        yr_got, sr_got, out_res_got = rms_norm_dynamic_quant(
            x_in, w, eps=1e-5, residual=r_slice, quant_dtype=quant_dtype)
        assert yr_got.is_contiguous() and out_res_got.is_contiguous()
        assert torch.equal(yr_got, yr_ref)
        assert torch.equal(out_res_got, out_res_ref)
        torch.testing.assert_close(sr_got, sr_ref)


@pytest.mark.parametrize('quant_dtype', [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize('with_residual', [False, True])
def test_rms_norm_dynamic_quant_strided_3d_sequence_slice(quant_dtype, with_residual):
    """3D sliced views (B > 1, stride(0) != S * D) must not cross batch boundaries."""
    torch.manual_seed(1)
    B, S, D = 3, 5, 24
    buf_x = torch.randn(B, S, D, device='cuda', dtype=torch.float16)
    x = buf_x[:, :-1, :]
    w = torch.randn(D, device='cuda', dtype=torch.float16)

    if with_residual:
        buf_r = torch.randn(B, S, D, device='cuda', dtype=torch.float16)
        r = buf_r[:, :-1, :]
        y_ref, s_ref, res_ref = rms_norm_dynamic_quant(
            x.contiguous(), w, eps=1e-5, residual=r.contiguous(), quant_dtype=quant_dtype)
        y_got, s_got, res_got = rms_norm_dynamic_quant(
            x, w, eps=1e-5, residual=r, quant_dtype=quant_dtype)
        assert torch.equal(res_got, res_ref)
    else:
        y_ref, s_ref = rms_norm_dynamic_quant(x.contiguous(), w, eps=1e-5, quant_dtype=quant_dtype)
        y_got, s_got = rms_norm_dynamic_quant(x, w, eps=1e-5, quant_dtype=quant_dtype)

    assert y_got.shape == x.shape
    assert torch.equal(y_got, y_ref)
    torch.testing.assert_close(s_got, s_ref)


@pytest.mark.parametrize('quant_dtype', [torch.int8, torch.float8_e4m3fn])
def test_rms_norm_dynamic_quant_zero_rows(quant_dtype):
    """All-zero rows (or x + residual == 0) must quantize to 0 instead of NaN-clamped endpoints."""
    D = 24
    w = torch.ones(D, device='cuda', dtype=torch.float16)

    x = torch.zeros((3, D), device='cuda', dtype=torch.float16)
    x[1] = 2.0
    y, s = rms_norm_dynamic_quant(x, w, eps=1e-5, quant_dtype=quant_dtype)
    assert s[0].item() == 0.0 and s[2].item() == 0.0
    assert (y[0].float() == 0.0).all()
    assert (y[2].float() == 0.0).all()
    assert s[1].item() > 0.0 and torch.isfinite(y[1].float()).all()

    # Cancelling x + residual == 0 on row 0
    x_add = torch.ones((2, D), device='cuda', dtype=torch.float16)
    res_add = torch.ones((2, D), device='cuda', dtype=torch.float16)
    res_add[0] = -1.0
    ya, sa, out_res = rms_norm_dynamic_quant(x_add, w, eps=1e-5, residual=res_add, quant_dtype=quant_dtype)
    assert sa[0].item() == 0.0
    assert (ya[0].float() == 0.0).all()
    assert (out_res[0] == 0.0).all()
    assert sa[1].item() > 0.0 and torch.isfinite(ya[1].float()).all()
