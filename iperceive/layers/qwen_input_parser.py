# from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast
from typing import List, Union

import torch
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer


class QwenInputParser:
    def __init__(
        self,
        tokenizer: Qwen2Tokenizer,
        # tokenizer
    ):
        self.tokenizer = tokenizer
        self.name_to_id = {}
        self.id_to_name = {}
        for token_name, token_value in zip(
            self.tokenizer.all_special_tokens, self.tokenizer.all_special_ids
        ):
            self.name_to_id[token_name] = token_value
            self.id_to_name[token_value] = token_name

    def vision_masks(
        self,
        input_ids: Union[List[int], "torch.Tensor"],
        include_boundary_tokens: bool = False,
        return_tensor: bool = False,
    ):
        """
        Compute vision token ranges and masks.
        - Scans for "<|vision_start|>" ... "<|vision_end|>" pairs
        - Returns (ranges, masks)
            - ranges: list of (start_idx, end_idx_exclusive)
            - masks: list of boolean masks for each range
        Batch behavior:
        - If input_ids is (batch, seq), returns two nested lists:
            (ranges_per_batch, masks_per_batch)
        Boundary control:
        - include_boundary_tokens=False excludes boundary tokens from the range
            (end-exclusive so slice input_ids[s:e] matches the region)
        Mask type:
        - return_tensor=True -> torch.BoolTensor; else -> List[bool]
        """
        # Handle single sequence or batched input_ids, returning ranges and masks.
        if isinstance(input_ids, torch.Tensor):
            if input_ids.dim() == 2:
                ranges_batch = []
                masks_batch = []
                for i in range(input_ids.size(0)):
                    seq_ids = input_ids[i].tolist()
                    ranges, masks = self._vision_masks_single(
                        seq_ids, include_boundary_tokens, return_tensor
                    )
                    ranges_batch.append(ranges)
                    masks_batch.append(masks)
                return ranges_batch, masks_batch
            elif input_ids.dim() == 1:
                seq_ids = input_ids.tolist()
                return self._vision_masks_single(
                    seq_ids, include_boundary_tokens, return_tensor
                )
            else:
                raise ValueError("input_ids tensor must be 1D or 2D (batch, seq)")
        elif isinstance(input_ids, list):
            return self._vision_masks_single(
                input_ids, include_boundary_tokens, return_tensor
            )
        else:
            raise TypeError("input_ids must be a List[int] or a torch.Tensor")

    def text_masks(
        self,
        input_ids: Union[List[int], "torch.Tensor"],
        include_last_partial: bool = True,
        return_tensor: bool = False,
        separate_by_vision: bool = True,
    ):
        """
        Compute text ranges and masks segmented by "<|im_start|>" and "<|im_end|>".
        - Boundary tokens are excluded (end-exclusive ranges)
        - If include_last_partial=True, include the trailing segment that starts
          with "<|im_start|>" but has no matching "<|im_end|>" (common for chat prompts)
        - If separate_by_vision=True, further split text ranges by any vision
          segments (from "<|vision_start|>" to "<|vision_end|>") and exclude
          those vision spans entirely from the resulting text ranges.


        Return:
        - ranges: [[(start_idx, end_idx_exclusive), ...], ...]
        - masks: [[mask1, mask2, ...], ...]
        Dimensions:
        - Batch, Number of Ranges, range or mask.
        """
        if isinstance(input_ids, torch.Tensor):
            if input_ids.dim() == 2:
                ranges_batch = []
                masks_batch = []
                for i in range(input_ids.size(0)):
                    seq_ids = input_ids[i].tolist()
                    ranges, masks = self._text_masks_single(
                        seq_ids,
                        include_last_partial,
                        return_tensor,
                        separate_by_vision,
                    )
                    ranges_batch.append(ranges)
                    masks_batch.append(masks)
                return ranges_batch, masks_batch
            elif input_ids.dim() == 1:
                seq_ids = input_ids.tolist()
                return self._text_masks_single(
                    seq_ids, include_last_partial, return_tensor, separate_by_vision
                )
            else:
                raise ValueError("input_ids tensor must be 1D or 2D (batch, seq)")
        elif isinstance(input_ids, list):
            return self._text_masks_single(
                input_ids, include_last_partial, return_tensor, separate_by_vision
            )
        else:
            raise TypeError("input_ids must be a List[int] or a torch.Tensor")

    def _vision_masks_single(
        self,
        input_ids: List[int],
        include_boundary_tokens: bool = False,
        return_tensor: bool = False,
    ):
        # Single-sequence implementation of `vision_masks`.
        # - Produces end-exclusive ranges: input_ids[s:e] extracts the region
        # - Skips empty segments where s == e
        start_id = self.name_to_id["<|vision_start|>"]
        end_id = self.name_to_id["<|vision_end|>"]
        ranges = self._find_segments_single(
            input_ids,
            start_id,
            end_id,
            include_boundary_tokens=include_boundary_tokens,
            include_last_partial=False,
        )
        masks = self._build_masks(len(input_ids), ranges, return_tensor)
        return ranges, masks

    def _text_masks_single(
        self,
        input_ids: List[int],
        include_last_partial: bool,
        return_tensor: bool,
        separate_by_vision: bool,
    ):
        # Always exclude boundaries for text segments
        start_id = self.name_to_id["<|im_start|>"]
        end_id = self.name_to_id["<|im_end|>"]
        text_ranges = self._find_segments_single(
            input_ids,
            start_id,
            end_id,
            include_boundary_tokens=False,
            include_last_partial=include_last_partial,
        )
        if separate_by_vision and text_ranges:
            v_start = self.name_to_id["<|vision_start|>"]
            v_end = self.name_to_id["<|vision_end|>"]
            vision_ranges = self._find_segments_single(
                input_ids,
                v_start,
                v_end,
                include_boundary_tokens=True,  # exclude boundaries and payload from text
                include_last_partial=False,
            )
            # subtract vision ranges from each text range
            split_ranges: List[tuple] = []
            # Sort for predictable behavior
            vision_ranges_sorted = sorted(vision_ranges)
            for s, e in text_ranges:
                split_ranges.extend(
                    self._subtract_exclusions((s, e), vision_ranges_sorted)
                )
            text_ranges = split_ranges
        masks = self._build_masks(len(input_ids), text_ranges, return_tensor)
        return text_ranges, masks

    def _subtract_exclusions(
        self, base_range: tuple, exclusions: List[tuple]
    ) -> List[tuple]:
        # Given base_range (s,e) and a list of exclusion ranges, return
        # the list of end-exclusive subranges within base that do not
        # overlap any exclusions.
        s, e = base_range
        if s >= e:
            return []
        out: List[tuple] = []
        cur = s
        for xs, xe in exclusions:
            if xe <= cur:
                continue  # exclusion ends before current
            if xs >= e:
                break  # exclusion starts after base end
            # overlap exists in [max(cur, xs), min(e, xe))
            if xs > cur:
                out.append((cur, min(xs, e)))
            cur = max(cur, xe)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
        # filter zero-length segments
        return [(a, b) for (a, b) in out if a < b]

    def _find_segments_single(
        self,
        input_ids: List[int],
        start_token_id: int,
        end_token_id: int,
        include_boundary_tokens: bool,
        include_last_partial: bool,
    ) -> List[tuple]:
        # Returns end-exclusive ranges for segments between start_token_id and end_token_id
        ranges: List[tuple] = []
        n = len(input_ids)
        i = 0
        while i < n:
            if input_ids[i] == start_token_id:
                s = i
                j = i + 1
                while j < n and input_ids[j] != end_token_id:
                    j += 1
                if j < n and input_ids[j] == end_token_id:
                    seg_start = s if include_boundary_tokens else s + 1
                    seg_end_excl = (j + 1) if include_boundary_tokens else j
                    if seg_start < seg_end_excl:
                        ranges.append((seg_start, seg_end_excl))
                    i = j + 1
                else:
                    if include_last_partial:
                        seg_start = s if include_boundary_tokens else s + 1
                        seg_end_excl = n
                        if seg_start < seg_end_excl:
                            ranges.append((seg_start, seg_end_excl))
                    i = n  # done
            else:
                i += 1
        return ranges

    def _build_masks(
        self,
        seq_len: int,
        ranges: List[tuple],
        return_tensor: bool,
    ) -> List[Union[List[bool], torch.Tensor]]:
        masks: List[Union[List[bool], torch.Tensor]] = []
        for s, e in ranges:
            if return_tensor:
                mask = torch.zeros(seq_len, dtype=torch.bool)
                mask[s:e] = True
            else:
                mask = [False] * seq_len
                for k in range(s, e):
                    mask[k] = True
            masks.append(mask)
        return masks


def subtract_range(hidden_states, ranges, repeat_mask=False, padding_feat=True):
    """
    Subtract the hidden states corresponding to the given ranges.
    hidden states: (batch, ..., seq_len, dim)
    ranges: batch of list of (start, end)
    repeat_mask: If True, repeat the mask to match the dimensions of the hidden states (excluding the last dim).
                 This allows selecting features directly using feat[mask].
    padding_feat: If True, pad the features to the same length and stack them.
                  If False, return a list of tensors and a list of masks.

    return:
        if padding_feat is True:
            - output: (batch, ..., max_new_seq_len, dim)
            - mask: (batch, max_new_seq_len) or (batch, ..., max_new_seq_len) if repeat_mask is True
        if padding_feat is False:
            - output: list of (..., seq_len_i, dim)
            - mask: list of (seq_len_i,) or (..., seq_len_i) if repeat_mask is True
    """
    batch_size = hidden_states.size(0)
    dim = hidden_states.size(-1)
    device = hidden_states.device
    dtype = hidden_states.dtype

    # Get the shape of hidden_states excluding batch, seq_len, and dim
    # hidden_states: (batch, ..., seq_len, dim)
    middle_shape = hidden_states.shape[1:-2]  # (...) part

    states = []
    lengths = []

    for i in range(batch_size):
        hs = hidden_states[i]  # (..., seq_len, dim)
        range_list = ranges[i]
        selected_hs = []

        for start, end in range_list:
            selected_hs.append(hs[..., start:end, :])

        if selected_hs:
            concatenated = torch.cat(selected_hs, dim=-2)  # (..., new_seq_len, dim)
            states.append(concatenated)
            lengths.append(concatenated.size(-2))
        else:
            # Empty selection: create a tensor with 0 length in seq dimension
            empty_shape = list(middle_shape) + [0, dim]
            states.append(torch.empty(empty_shape, device=device, dtype=dtype))
            lengths.append(0)

    if not padding_feat:
        masks = []
        for length in lengths:
            if repeat_mask:
                mask_shape = list(middle_shape) + [length]
            else:
                mask_shape = [length]
            masks.append(torch.ones(mask_shape, device=device, dtype=torch.bool))
        return states, masks

    # Determine max length
    max_len = max(lengths) if lengths else 0

    # Handle edge case where all batches are empty
    if max_len == 0:
        output_shape = [batch_size] + list(middle_shape) + [0, dim]
        output = torch.empty(output_shape, device=device, dtype=dtype)

        if repeat_mask:
            mask_shape = [batch_size] + list(middle_shape) + [0]
        else:
            mask_shape = [batch_size, 0]

        mask = torch.zeros(mask_shape, dtype=torch.bool, device=device)
        return output, mask

    # Pad each state to max_len and build mask
    padded_states = []
    # Base mask (batch, max_len)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)

    for i, (state, length) in enumerate(zip(states, lengths)):
        if length < max_len:
            # Compute padding size: pad on the last dimension of seq (dim=-2)
            pad_size = max_len - length
            pad_shape = list(state.shape[:-2]) + [pad_size, dim]
            padding = torch.zeros(pad_shape, device=device, dtype=dtype)
            padded_state = torch.cat([state, padding], dim=-2)
        else:
            padded_state = state

        padded_states.append(padded_state)
        if length > 0:
            mask[i, :length] = True

    output = torch.stack(padded_states, dim=0)  # (batch, ..., max_new_seq_len, dim)

    if repeat_mask:
        # Expand mask to (batch, ..., max_len)
        # mask is currently (batch, max_len)
        # We want to insert dims for middle_shape
        view_shape = [batch_size] + [1] * len(middle_shape) + [max_len]
        expand_shape = [batch_size] + list(middle_shape) + [max_len]
        mask = mask.view(*view_shape).expand(*expand_shape)

    return output, mask
