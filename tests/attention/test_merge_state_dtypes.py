"""
Copyright (c) 2023 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch

import flashinfer


def test_merge_state_rejects_invalid_dtypes():
    v = torch.zeros(4, 2, 128, dtype=torch.float16, device="cuda")
    s = torch.zeros(4, 2, device="cuda", dtype=torch.float32)
    other = v.bfloat16()
    with pytest.raises(ValueError, match="v_a and v_b"):
        flashinfer.merge_state(v, s, other, s)
    with pytest.raises(ValueError, match="v and v_other"):
        flashinfer.merge_state_in_place(v, s, other, s)
    with pytest.raises(ValueError, match="s must be float32"):
        flashinfer.merge_state_in_place(v, s.half(), v, s)
    with pytest.raises(ValueError, match="mask must have bool or uint8"):
        flashinfer.merge_state_in_place(v, s, v, s, torch.ones_like(s[:, 0]).int())


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8])
def test_merge_state_byte_masks_and_read_only_lse(mask_dtype):
    v = torch.zeros(4, 2, 128, dtype=torch.float16, device="cuda")
    s = torch.zeros(4, 2, dtype=torch.float32, device="cuda")
    v_other = torch.ones_like(v)
    s_other = s.half()
    expected_v, expected_s = flashinfer.merge_state(v, s.half(), v_other, s_other)
    mask = torch.tensor([1, 1, 0, 1], dtype=mask_dtype, device="cuda")
    selected = mask.bool()
    flashinfer.merge_state_in_place(v, s, v_other, s_other, mask)
    torch.testing.assert_close(v[selected], expected_v[selected])
    torch.testing.assert_close(s[selected], expected_s[selected])
    assert torch.count_nonzero(v[~selected]) == 0
    assert torch.count_nonzero(s[~selected]) == 0
