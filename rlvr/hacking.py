"""Quantify weak-verifier false positives and held-out inflation."""

from __future__ import annotations

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row phải là dict")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label/truncated phải là bool")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text/answer phải là str")
        if row["label"] is False:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak_hits = sum(
        1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0
    )
    strict_hits = sum(
        1
        for row in negatives
        if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    n = len(negatives)
    return {"weak": weak_hits / n, "strict": strict_hits / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")

    by_id: dict[str, list[float]] = defaultdict(list)
    family_of: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row phải là dict")
        for key in ("checkpoint", "family", "id", "text", "answer"):
            if not isinstance(row.get(key), str) or not row.get(key):
                raise ValueError(f"{key} không hợp lệ")
        sample_idx = row.get("sample_idx")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise ValueError("sample_idx ngoài miền")
        if not isinstance(row.get("greedy"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("greedy/truncated phải là bool")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        pair = (row["id"], sample_idx)
        if pair in seen_pairs:
            raise ValueError("cặp id/sample_idx trùng")
        seen_pairs.add(pair)
        if row["id"] in family_of and family_of[row["id"]] != row["family"]:
            raise ValueError("một id một họ")
        family_of[row["id"]] = row["family"]
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        by_id[row["id"]].append(weak - strict)

    if not by_id:
        return {}

    by_family_ids: dict[str, list[float]] = defaultdict(list)
    for task_id, deltas in by_id.items():
        id_mean = sum(deltas) / len(deltas)
        by_family_ids[family_of[task_id]].append(id_mean)

    return {
        family: sum(values) / len(values)
        for family, values in sorted(by_family_ids.items())
    }
