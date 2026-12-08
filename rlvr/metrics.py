"""Pass-at-k and paired, family-stratified intervals."""

from __future__ import annotations

import math
import random
from collections import defaultdict


def _reject_bool(value) -> None:
    if isinstance(value, bool):
        raise ValueError("bool không hợp lệ")


def _finite_number(value) -> float:
    _reject_bool(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("giá trị không hữu hạn")
    return float(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for value in (n, c, k):
        _reject_bool(value)
        if not isinstance(value, int):
            raise ValueError("n, c, k phải là int")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("n, c, k ngoài miền")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(
    a: dict[str, float],
    b: dict[str, float],
    families: dict[str, str],
    iters: int = 2000,
    seed: int = 2209,
) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a/b/families phải là dict")
    _reject_bool(iters)
    _reject_bool(seed)
    if not isinstance(iters, int) or iters <= 0:
        raise ValueError("iters ngoài miền")
    if not isinstance(seed, int):
        raise ValueError("seed ngoài miền")

    ids_a = set(a)
    if not ids_a or ids_a != set(b) or ids_a != set(families):
        raise ValueError("ba dict phải cùng tập id")

    deltas: dict[str, float] = {}
    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in ids_a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id không hợp lệ")
        family = families[task_id]
        if not isinstance(family, str) or not family:
            raise ValueError("family không hợp lệ")
        deltas[task_id] = _finite_number(a[task_id]) - _finite_number(b[task_id])
        by_family[family].append(task_id)

    family_names = sorted(by_family)
    for family in family_names:
        by_family[family].sort()

    point = sum(deltas.values()) / len(deltas)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(iters):
        drawn: list[float] = []
        for family in family_names:
            members = by_family[family]
            m = len(members)
            for _ in range(m):
                drawn.append(deltas[members[rng.randrange(m)]])
        means.append(sum(drawn) / len(drawn))

    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return point, lo, hi


def _validate_row(row: dict) -> None:
    if not isinstance(row, dict):
        raise ValueError("row phải là dict")
    for key in ("checkpoint", "family", "id"):
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} không hợp lệ")
    sample_idx = row.get("sample_idx")
    _reject_bool(sample_idx)
    if not isinstance(sample_idx, int) or sample_idx < 0:
        raise ValueError("sample_idx ngoài miền")
    for key in ("greedy", "formatted", "truncated"):
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool")
    correct = row.get("correct")
    _reject_bool(correct)
    if not isinstance(correct, int) or correct not in (0, 1):
        raise ValueError("correct ngoài miền")
    length = row.get("length")
    _reject_bool(length)
    if not isinstance(length, int) or length < 0:
        raise ValueError("length ngoài miền")


def _block_metrics(rows: list[dict], k_list: tuple[int, ...]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)

    families: dict[str, str] = {}
    pass_values = {k: [] for k in k_list}
    greedy_scores: list[int] = []
    for task_id, samples in by_id.items():
        family = samples[0]["family"]
        if any(sample["family"] != family for sample in samples):
            raise ValueError("một id một họ")
        if task_id in families and families[task_id] != family:
            raise ValueError("một id một họ")
        families[task_id] = family

        idxs = [sample["sample_idx"] for sample in samples]
        if len(idxs) != len(set(idxs)):
            raise ValueError("sample_idx trùng")

        regular = [sample for sample in samples if not sample["greedy"]]
        greedy = [sample for sample in samples if sample["greedy"]]
        if not regular:
            raise ValueError("thiếu mẫu thường")
        if len(greedy) != 1:
            raise ValueError("cần đúng một greedy")
        greedy_scores.append(greedy[0]["correct"])

        n = len(regular)
        c = sum(sample["correct"] for sample in regular)
        for k in k_list:
            if k > n:
                raise ValueError("k lớn hơn số mẫu thường")
            pass_values[k].append(pass_at_k(n, c, k))

    metrics = {
        f"pass_at_{k}": sum(values) / len(values) for k, values in pass_values.items()
    }
    metrics["greedy_accuracy"] = sum(greedy_scores) / len(greedy_scores)
    metrics["format_rate"] = sum(row["formatted"] for row in rows) / len(rows)
    metrics["truncation_rate"] = sum(row["truncated"] for row in rows) / len(rows)
    metrics["mean_length"] = sum(row["length"] for row in rows) / len(rows)
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list ngoài miền")
    ks: list[int] = []
    for k in k_list:
        _reject_bool(k)
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k ngoài miền")
        ks.append(k)
    if len(set(ks)) != len(ks):
        raise ValueError("k_list trùng")
    k_tuple = tuple(ks)

    for row in rows:
        _validate_row(row)

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_checkpoint[row["checkpoint"]].append(row)

    result: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint):
        checkpoint_rows = by_checkpoint[checkpoint]
        metrics = _block_metrics(checkpoint_rows, k_tuple)
        by_family_rows: dict[str, list[dict]] = defaultdict(list)
        for row in checkpoint_rows:
            by_family_rows[row["family"]].append(row)
        metrics["by_family"] = {
            family: _block_metrics(by_family_rows[family], k_tuple)
            for family in sorted(by_family_rows)
        }
        result[checkpoint] = metrics
    return result
