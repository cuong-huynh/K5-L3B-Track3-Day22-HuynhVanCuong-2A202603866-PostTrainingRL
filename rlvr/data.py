"""Split tasks and calibrate offline group sampling."""

from __future__ import annotations

import ast
import json
import math
from collections import defaultdict

from rlvr.prompting import prompt_hash


def _reject_bool(value) -> None:
    if isinstance(value, bool):
        raise ValueError("bool không hợp lệ")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ValueError("biểu thức không hợp lệ") from error

    def canonical(node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return canonical(node.body)
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("chỉ cho phép literal số nguyên")
            return str(int(value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = node.operand
            if (
                isinstance(operand, ast.Constant)
                and isinstance(operand.value, int)
                and not isinstance(operand.value, bool)
            ):
                return str(int(-operand.value))
            raise ValueError("dấu trừ một ngôi chỉ trước literal số nguyên")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                op, commute = "+", True
            elif isinstance(node.op, ast.Sub):
                op, commute = "-", False
            elif isinstance(node.op, ast.Mult):
                op, commute = "*", True
            else:
                raise ValueError("toán tử ngoài miền")
            left = canonical(node.left)
            right = canonical(node.right)
            if commute and left > right:
                left, right = right, left
            return f"({left}{op}{right})"
        raise ValueError("nút AST ngoài miền")

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not isinstance(heldout_families, tuple):
        raise ValueError("heldout_families phải là tuple")

    split_rank = {"heldout": 0, "dev": 1, "train_pool": 2}
    validated: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        for key in ("id", "family", "expr", "prompt", "split"):
            if key not in row:
                raise ValueError(f"thiếu trường {key}")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("id không hợp lệ")
        if not isinstance(row["family"], str) or not row["family"]:
            raise ValueError("family không hợp lệ")
        if not isinstance(row["expr"], str):
            raise ValueError("expr không hợp lệ")
        if not isinstance(row["prompt"], list):
            raise ValueError("prompt không hợp lệ")
        if row["split"] not in split_rank:
            raise ValueError("split không hợp lệ")
        validated.append(row)

    ordered = sorted(
        validated,
        key=lambda row: (
            row["id"],
            split_rank[row["split"]],
            json.dumps(row, ensure_ascii=False, sort_keys=True),
        ),
    )

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    seen_fps: set[str] = set()
    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    heldout_set = set(heldout_families)

    for row in ordered:
        rid = row["id"]
        ph = prompt_hash(row["prompt"])
        fp = expr_fingerprint(row["expr"])
        if rid in seen_ids or ph in seen_hashes or fp in seen_fps:
            continue
        seen_ids.add(rid)
        seen_hashes.add(ph)
        seen_fps.add(fp)

        if row["family"] in heldout_set:
            bucket = "heldout"
        else:
            bucket = row["split"]
            if bucket not in ("train_pool", "dev"):
                raise ValueError("họ không held-out phải có split train_pool hoặc dev")
        result[bucket].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    _reject_bool(p)
    _reject_bool(G)
    if not isinstance(G, int) or G < 1:
        raise ValueError("G ngoài miền")
    if not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError("p ngoài miền")
    return float(p**G + (1.0 - p) ** G)


def select_training_ids(
    passrates: list[dict],
    n: int = 240,
    lo: int = 1,
    hi: int = 7,
    per_family: bool = True,
) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    _reject_bool(n)
    _reject_bool(lo)
    _reject_bool(hi)
    if not isinstance(n, int) or n < 0:
        raise ValueError("n ngoài miền")
    if not isinstance(lo, int) or not isinstance(hi, int) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo/hi ngoài miền")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    if n == 0:
        return []

    seen: set[str] = set()
    eligible: list[dict] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("dòng passrate không hợp lệ")
        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id không hợp lệ")
        if rid in seen:
            raise ValueError("id trùng")
        seen.add(rid)
        if not isinstance(family, str) or not family:
            raise ValueError("family không hợp lệ")
        _reject_bool(c)
        if not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError("c ngoài miền")
        if "n" in row:
            row_n = row["n"]
            _reject_bool(row_n)
            if not isinstance(row_n, int) or row_n != 8:
                raise ValueError("trường n phải bằng 8")
        if lo <= c <= hi:
            eligible.append(row)

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("không đủ dòng đủ điều kiện")

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, list[str]] = defaultdict(list)
    for row in eligible:
        buckets[row["family"]].append(row["id"])
    family_names = sorted(buckets)
    indices = {name: 0 for name in family_names}
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for name in family_names:
            idx = indices[name]
            queue = buckets[name]
            if idx < len(queue):
                selected.append(queue[idx])
                indices[name] = idx + 1
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            raise ValueError("không đủ dòng đủ điều kiện")
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if not ids:
        return 0.0
    if len(set(ids)) != len(ids):
        raise ValueError("ids trùng")

    by_id: dict[str, int] = {}
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("dòng passrate không hợp lệ")
        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id không hợp lệ")
        if rid in by_id:
            raise ValueError("id trùng trong passrates")
        if not isinstance(family, str) or not family:
            raise ValueError("family không hợp lệ")
        _reject_bool(c)
        if not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError("c ngoài miền")
        if "n" in row:
            row_n = row["n"]
            _reject_bool(row_n)
            if not isinstance(row_n, int) or row_n != 8:
                raise ValueError("trường n phải bằng 8")
        by_id[rid] = c

    total = 0.0
    for rid in ids:
        if rid not in by_id:
            raise ValueError(f"thiếu id {rid}")
        total += zero_std_prob(by_id[rid] / 8, G)
    return total / len(ids)
