"""Scalar exercises for grouped policy objectives."""

from __future__ import annotations

import math
import statistics


def _reject_bool(value) -> None:
    if isinstance(value, bool):
        raise ValueError("bool không hợp lệ")


def _finite_number(value) -> float:
    _reject_bool(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("giá trị không hữu hạn")
    return float(value)


def _sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def group_advantages(
    rewards: list[float],
    G: int,
    scale: str = "group",
    eps: float = 1e-4,
) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    _reject_bool(G)
    _reject_bool(eps)
    if not isinstance(G, int) or G <= 0:
        raise ValueError("G ngoài miền")
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError("eps ngoài miền")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale ngoài miền")
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list")
    if not rewards:
        return [], 0.0
    if len(rewards) % G != 0:
        raise ValueError("độ dài rewards phải chia hết cho G")
    values = [_finite_number(reward) for reward in rewards]

    batch_std = _sample_std(values) if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_std_groups = 0
    group_count = len(values) // G

    for start in range(0, len(values), G):
        group = values[start : start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        count_std = batch_std if scale == "batch" else std_g
        if count_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + float(eps)
        elif scale == "batch":
            denom = batch_std + float(eps)
        else:
            denom = 1.0

        for reward in group:
            if denom == 0.0:
                advantages.append(0.0)
            else:
                advantages.append((reward - mean_g) / denom)

    return advantages, zero_std_groups / group_count


def clipped_token_loss(
    ratio: float,
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    ratio_f = _finite_number(ratio)
    adv_f = _finite_number(adv)
    if ratio_f < 0:
        raise ValueError("ratio ngoài miền")
    _reject_bool(eps_low)
    if not isinstance(eps_low, (int, float)) or not math.isfinite(eps_low) or eps_low < 0:
        raise ValueError("eps_low ngoài miền")
    if eps_high is None:
        high = float(eps_low)
    else:
        _reject_bool(eps_high)
        if not isinstance(eps_high, (int, float)) or not math.isfinite(eps_high) or eps_high < 0:
            raise ValueError("eps_high ngoài miền")
        high = float(eps_high)

    low = 1.0 - float(eps_low)
    upper = 1.0 + high
    clipped = min(max(ratio_f, low), upper)
    return -min(ratio_f * adv_f, clipped * adv_f)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type ngoài miền")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token/mask phải là list")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask khác độ dài")
    if not per_token:
        return 0.0

    completion_means: list[float] = []
    total = 0.0
    count = 0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list):
            raise ValueError("hàng phải là list")
        if len(row_loss) != len(row_mask):
            raise ValueError("hàng loss/mask lệch kích thước")
        kept: list[float] = []
        for loss, flag in zip(row_loss, row_mask):
            value = _finite_number(loss)
            _reject_bool(flag)
            if not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("mask chỉ 0 hoặc 1")
            if flag == 1:
                kept.append(value)
                total += value
                count += 1
        completion_means.append(sum(kept) / len(kept) if kept else 0.0)

    if loss_type == "grpo":
        return sum(completion_means) / len(completion_means)
    if count == 0:
        return 0.0
    return total / count
