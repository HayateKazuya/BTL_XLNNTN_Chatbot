# -*- coding: utf-8 -*-
"""
Bộ giải quy tắc, tính toán học vụ trực diện & chốt chặn ngoài phạm vi (Rule Engine & OOS Gate) cho HUMG.
=========================================================================================================
- 100% thuần Python (0 MB mô hình AI, 0 Cloud API, 0 LLM, < 0.3ms/câu hỏi).
- Phong cách trả lời: TRỰC DIỆN, NGẮN GỌN, đưa kết quả số ngay dòng đầu tiên.
- Bám sát 100% bộ 5 văn bản PDF chính thức của HUMG:
  QĐ 388/2013/QĐ-ĐTĐH, QĐ 768/QĐ-MĐC (2021), QĐ 1164/QĐ-MĐC (2021),
  QĐ 2346/QĐ-MĐC (2025), QĐ 2523/QĐ-MĐC (2025).
"""

from decimal import Decimal, ROUND_HALF_UP, ROUND_CEILING
import math
import re
import unicodedata
from typing import Optional, Tuple, List, Dict


OOS_REJECTION_MESSAGE = (
    "Mình chỉ hỗ trợ giải đáp **Quy chế đào tạo & Chuẩn đầu ra của HUMG** thôi nên chưa trả lời giúp bạn câu này được. "
    "Bạn cần hỏi hay tính điểm môn học, tín chỉ, học lại, chuẩn đầu ra hoặc xét tốt nghiệp thì cứ nhắn mình nhé!"
)


def _round_dec(val: float, digits: int = 1) -> float:
    q = Decimal("1") if digits == 0 else Decimal("0." + "0" * (digits - 1) + "1")
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _ceil_dec(val: float, digits: int = 2) -> float:
    scale = 10 ** digits
    return math.ceil((val - 1e-9) * scale) / scale


def _strip_acc(text: str) -> str:
    text = str(text).replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn").lower()


def _has_phrase(q_na: str, phrases) -> bool:
    for p in phrases:
        if re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", q_na):
            return True
    return False


# ==============================================================================
# 0. BỘ LỌC TỪ CHỐI THẲNG CÂU HỎI LAN MAN / NGOÀI PHẠM VI QUY CHẾ ĐÀO TẠO (OOS)
# ==============================================================================
_HARD_OOS_PATTERNS_NA = [
    r"\b(?:ky tuc xa|ktx|tien phong)\b",
    r"\b(?:cang tin|quan com|com bui|quan an|tra sua|ca phe)\b",
    r"\b(?:gui xe|bai xe|ve xe|xe buyt|xe bus)\b",
    r"\b(?:wifi|mat khau|password|quen tai khoan)\b",
    r"\b(?:sdt|so dien thoai|hotline)\b",
    r"\b(?:lich nghi tet|tet nguyen dan|nghi tet|lich khai giang)\b",
    r"\b(?:chup ky yeu|ao cu nhan|thue le phuc|le phuc tot nghiep)\b",
    r"\b(?:cau lac bo|clb bong da|guitar|giai bong da|lich thi dau|mua he xanh)\b",
    r"\b(?:in an|photo gia re|quan photo)\b",
    r"\b(?:phong y te|kham suc khoe|bao hiem y te|bhyt)\b",
    r"\b(?:hieu truong|pho hieu truong)\b.*\b(?:la ai|ten gi)\b",
    r"\b(?:thanh lap nam nao|lich su truong)\b",
    r"\b(?:thu vien)\b.*\b(?:mo cua|dong cua|may gio)\b",
    r"\b(?:thay nao|co nao|giang vien nao|ai)\s+day\s+mon\b",
    r"\b(?:hoc\s+giao trinh nao|sach nao)\s+(?:la\s+)?(?:tot nhat|hay nhat)\b",
    r"\b(?:di hoc quoc phong|hoc quan su)\b.*\b(?:mang dien thoai|tap trung o dau|o khu nao)\b",
    r"\b(?:lam lai|mat)\s+(?:the sinh vien|giay bao nhap hoc)\b",
    r"\b(?:vay von)\s+(?:ngan hang|tin dung)\b",
    r"\b(?:xin giay xac nhan sinh vien)\b.*\b(?:phong nao|vay von)\b",
    r"\b(?:giay gioi thieu thuc tap)\b.*\b(?:dau do)\b",
    r"\b(?:nop hoc phi)\b.*\b(?:app ngan hang|khong mat phi|tai khoan ngan hang)\b",
    r"\b(?:thoi tiet|troi mua|co mua khong|nhiet do|du bao thoi tiet)\b",
    r"\b(?:code python|viet code|quicksort|giai phuong trinh|lap trinh giup|viet chuong trinh)\b",
    r"\b(?:nguoi yeu|crush|that tinh|chia tay|tu van tinh cam|ke chuyen cuoi)\b",
    r"\b(?:gia vang|bitcoin|chung khoan|xo so|ket qua bong da)\b",
]
_HARD_OOS_COMPILED = [re.compile(pat) for pat in _HARD_OOS_PATTERNS_NA]

_ACADEMIC_DOMAIN_ANCHORS_NA = [
    "tin chi", "tc", "hoc phan", "mon hoc", "chuong trinh dao tao", "ctdt",
    "hoc ky", "ky phu", "ky he", "nam dao tao", "thoi gian hoc", "toi da",
    "dang ky", "rut hoc phan", "huy hoc phan", "hoc lai", "hoc cai thien", "cai thien diem",
    "hoc vuot", "tien quyet", "hoc truoc", "song hanh",
    "diem a", "diem b", "diem c", "diem d", "diem f", "a+", "b+", "c+", "d+",
    "xep hang", "chuyen can", "qua trinh", "giua ky", "cuoi ky", "cam thi", "vang thi", "hoan thi", "phuc khao",
    "gpa", "tbc", "diem trung binh", "thang diem", "he 4", "he 10", "lam tron", "qua mon",
    "canh bao hoc tap", "canh bao", "buoc thoi hoc", "thoi hoc", "bao luu", "nghi hoc tam thoi",
    "thuc tap", "tttn", "ttdn", "do an", "datn", "khoa luan", "kltn", "bao ve", "phan bien",
    "tot nghiep", "ra truong", "xep loai", "ha bac", "ha bang", "bang gioi", "bang xuat sac",
    "song nganh", "hai chuong trinh", "chuyen nganh", "chuyen truong", "lien thong", "van bang 2",
    "hoc trao doi", "cong nhan tin chi", "mien tru", "dvht", "don vi hoc trinh",
    "chuan dau ra", "cdr", "ngoai ngu", "tieng anh", "tin hoc", "cntt",
    "ielts", "toeic", "vstep", "toefl", "aptis", "cambridge", "hsk", "mos", "ic3", "icdl",
    "gdtc", "the chat", "gdqp", "quoc phong",
    "quy che", "quyet dinh", "2346", "768", "388", "1164", "2523",
    "k65", "k66", "k67", "k68", "k69", "k70", "k71",
    "khoa 65", "khoa 66", "khoa 67", "khoa 68", "khoa 69", "khoa 70", "khoa 71",
    "hoc phi", "hoc bong", "ren luyen", "vlvh", "vua lam vua hoc", "truc tuyen",
]


def is_explicit_out_of_scope(query: str) -> bool:
    if not query or not str(query).strip():
        return True
    q_na = _strip_acc(query)
    q_na = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", q_na)).strip()

    if re.search(r"\bdiem chuan\b", q_na) and not _has_phrase(
        q_na,
        [
            "chuyen nganh", "chuyen truong", "chuyen tu nganh", "song nganh",
            "hai chuong trinh", "nganh thu hai", "nganh 2", "dieu 23", "dieu 25",
        ],
    ):
        return True

    for rx in _HARD_OOS_COMPILED:
        if rx.search(q_na):
            return True
    return False


def has_academic_anchor(query: str) -> bool:
    q_na = _strip_acc(query)
    if _has_phrase(q_na, _ACADEMIC_DOMAIN_ANCHORS_NA):
        return True
    if re.search(r"\b(?:vao truong|nhap hoc)\b", q_na) and re.search(r"\b20[12]\d\b", q_na):
        return True
    return False


SCALE_10_TO_4 = [
    (9.0, "A+", 4.0),
    (8.5, "A", 3.7),
    (8.0, "B+", 3.5),
    (7.0, "B", 3.0),
    (6.5, "C+", 2.5),
    (5.5, "C", 2.0),
    (5.0, "D+", 1.5),
    (4.0, "D", 1.0),
    (0.0, "F", 0.0),
]

LETTER_TO_4: Dict[str, float] = {
    "A+": 4.0, "A": 3.7, "B+": 3.5, "B": 3.0,
    "C+": 2.5, "C": 2.0, "D+": 1.5, "D": 1.0, "F": 0.0,
}

# Mốc điểm hệ 10 chuẩn và mốc tối thiểu nhờ làm tròn 1 chữ số thập phân (vd 8.45 -> 8.5 = A)
GRADE_THRESHOLDS: Dict[str, Tuple[float, float, float]] = {
    "D":  (4.0, 3.95, 1.0),
    "D+": (5.0, 4.95, 1.5),
    "C":  (5.5, 5.45, 2.0),
    "C+": (6.5, 6.45, 2.5),
    "B":  (7.0, 6.95, 3.0),
    "B+": (8.0, 7.95, 3.5),
    "A":  (8.5, 8.45, 3.7),
    "A+": (9.0, 8.95, 4.0),
}


def score10_to_grade(score10: float) -> Tuple[float, str, float]:
    s = _round_dec(score10, 1)
    for threshold, letter, s4 in SCALE_10_TO_4:
        if s >= threshold:
            return s, letter, s4
    return s, "F", 0.0


def classify_gpa(gpa: float) -> str:
    g = _round_dec(gpa, 2)
    if g >= 3.60:
        return "Xuất sắc"
    if g >= 3.20:
        return "Giỏi"
    if g >= 2.50:
        return "Khá"
    if g >= 2.00:
        return "Trung bình"
    if g >= 1.00:
        return "Yếu"
    return "Kém"


# ==============================================================================
# CÁC HÀM TÍNH TOÁN TRỰC TIẾP (DÙNG CHUNG CHO CHAT & SIDEBAR QUICK-CALCULATOR)
# ==============================================================================
def calc_course_score_direct(A: float, B: float, C: float, is_online: bool = False) -> str:
    wA, wB, wC = (0.5, 0.4, 0.1) if is_online else (0.6, 0.3, 0.1)
    ratio_lbl = "50-40-10 (trực tuyến)" if is_online else "60-30-10"
    raw_d = wA * A + wB * B + wC * C
    d10, letter, s4 = score10_to_grade(raw_d)
    status = "Qua môn" if letter != "F" else "Chưa đạt — phải học lại"
    return (
        f"Tổng kết môn của bạn đạt **{d10:.1f} điểm**, tương ứng điểm **{letter}** (**{s4}/4.0** — **{status}**).\n\n"
        f"*(Tính theo tỷ lệ {ratio_lbl}: {wA}×{A:g} + {wB}×{B:g} + {wC}×{C:g} = {raw_d:.2f}, làm tròn 1 chữ số thập phân thành {d10:.1f})*."
    )


def calc_single_target_a_direct(
    B: float,
    C: float,
    target_letter: str,
    is_online: bool = False,
    assumed_c_note: Optional[str] = None,
) -> str:
    t_up = target_letter.upper()
    t_std, t_round, s4 = GRADE_THRESHOLDS[t_up]
    wA, wB, wC = (0.5, 0.4, 0.1) if is_online else (0.6, 0.3, 0.1)

    base = wB * B + wC * C
    a_min_raw = (t_round - base) / wA
    a_std_raw = (t_std - base) / wA
    max_d_raw = wA * 10.0 + base
    max_d10, max_let, _ = score10_to_grade(max_d_raw)

    note_prefix = f"*(Tạm tính {assumed_c_note})* " if assumed_c_note else ""
    grade_desc = "qua môn (điểm **D — 4.0**)" if t_up == "D" else f"điểm **{t_up}** (**{t_std:g}** hệ 10)"

    if a_min_raw > 10.0:
        return (
            f"{note_prefix}Với **B = {B:g}** và **C = {C:g}** thì tiếc là chưa đủ để lên {grade_desc} ở lần học này rồi. "
            f"Dù bài thi cuối kỳ bạn đạt tối đa **10 điểm** thì tổng kết môn cũng chỉ lên được **{max_d10:.1f} điểm ({max_let})** thôi."
        )

    if a_min_raw <= 0.0:
        return (
            f"{note_prefix}Với **B = {B:g}** và **C = {C:g}**, riêng điểm thành phần của bạn ({base:.2f}) đã đủ mức {grade_desc} rồi. "
            f"Tuy nhiên bạn **vẫn bắt buộc phải đi thi cuối kỳ** (đạt trên 0 điểm), vì nếu bỏ thi sẽ bị tính điểm **V = 0 (trượt F cả môn)**."
        )

    a_min_disp = min(10.0, max(0.0, _ceil_dec(a_min_raw, 2)))
    a_std_disp = min(10.0, max(0.0, _ceil_dec(a_std_raw, 2)))

    msg = (
        f"{note_prefix}Với **B = {B:g}** và **C = {C:g}**, bạn cần thi cuối kỳ đạt ít nhất **{a_min_disp:.2f} điểm** "
        f"để đạt {grade_desc} *(do {t_round:.2f} được làm tròn lên {t_std:.1f}; nếu tính chẵn không qua làm tròn là **{a_std_disp:.2f} điểm**)*."
    )
    if not is_online:
        base_on = 0.4 * B + 0.1 * C
        a_on = (t_round - base_on) / 0.5
        if 0.0 < a_on <= 10.0:
            msg += f"\n\n*(Trường hợp môn học trực tuyến 50-40-10 thì cần thi tối thiểu **{_ceil_dec(a_on, 2):.2f} điểm**)*."
    return msg


def calc_target_a_direct(B: float, C: float, is_online: bool = False) -> str:
    wA, wB, wC = (0.5, 0.4, 0.1) if is_online else (0.6, 0.3, 0.1)
    mode_str = "trực tuyến 50-40-10" if is_online else "trực tiếp 60-30-10"
    base = wB * B + wC * C
    targets = [
        ("Qua môn (D)", 4.0, 3.95),
        ("Đạt C (5.5)", 5.5, 5.45),
        ("Đạt B (7.0)", 7.0, 6.95),
        ("Đạt B+ (8.0)", 8.0, 7.95),
        ("Đạt A (8.5)", 8.5, 8.45),
        ("Đạt A+ (9.0)", 9.0, 8.95),
    ]
    rows = [
        f"Với **B = {B:g}** và **C = {C:g}** *(học {mode_str})*, mức điểm thi cuối kỳ bạn cần đạt cho từng mốc như sau:",
        "",
        "| Mức mục tiêu | Thi tối thiểu (nhờ làm tròn) | Tính chẵn | Khả năng |",
        "|---|---|---|---|",
    ]
    for label, t_std, t_round in targets:
        a_std = (t_std - base) / wA
        a_min = (t_round - base) / wA
        if a_min > 10.0:
            rows.append(f"| **{label}** | — | — | Chưa thể đạt |")
        elif a_min <= 0:
            rows.append(f"| **{label}** | > 0 *(vẫn phải đi thi)* | 0.00 | Đã đủ điểm |")
        else:
            a_std_disp = min(10.0, _ceil_dec(max(0.0, a_std), 2))
            a_min_disp = min(10.0, _ceil_dec(max(0.0, a_min), 2))
            rows.append(f"| **{label}** | **{a_min_disp:.2f}** | {a_std_disp:.2f} | Có thể đạt |")
    return "\n".join(rows)


def calc_attendance_direct(total_periods: float, absent_periods: float) -> str:
    pct = (absent_periods / total_periods) * 100.0
    max_ok = int(total_periods * 0.20)
    if pct > 20.0:
        return (
            f"Bạn đã nghỉ **{absent_periods:g}/{int(total_periods)} tiết ({pct:.1f}%)**, vượt ngưỡng tối đa 20% ({max_ok} tiết) "
            f"nên sẽ **bị cấm thi** môn này *(nhận điểm C = 0 và phải học lại)*."
        )
    minus = int(pct // 2)
    c2 = max(0.0, 10.0 - minus)
    return (
        f"Nghỉ **{absent_periods:g}/{int(total_periods)} tiết ({pct:.1f}%)** vẫn nằm trong giới hạn 20% (tối đa {max_ok} tiết) "
        f"nên bạn **vẫn được dự thi**, điểm chuyên cần **c2 còn {c2:.1f} điểm** *(bị trừ {minus} điểm)*."
    )


def calc_deadline_direct(
    start_year: int,
    track: Optional[float] = None,
    is_vlvh: bool = False,
    extra_exempt: float = 0.0,
    has_personal_leave: bool = False,
    birth_note: Optional[str] = None,
) -> str:
    cohort = start_year - 1955
    if cohort >= 69:
        law = "QĐ 2346/2025"
        cdr_note = "Khóa K69+ cần hoàn thành Chuẩn đầu ra Ngoại ngữ & CNTT **trước khi nhận ĐATN** (chứng chỉ TOEIC cần đủ 4 kỹ năng)."

        def calc_max(std_y: float) -> Tuple[float, float]:
            base = (5.5 if std_y > 4.0 else 5.0) if is_vlvh else std_y
            ext = 3.0 if std_y > 4.0 else 2.0
            return base, base + ext + extra_exempt
    elif 66 <= cohort <= 68:
        law = "QĐ 768/2021"
        cdr_note = "Khóa K66–K68 nộp Chuẩn đầu ra trước khi xét tốt nghiệp; riêng quy định cảnh báo học tập áp dụng theo QĐ 2346/2025."

        def calc_max(std_y: float) -> Tuple[float, float]:
            base = (5.5 if std_y > 4.0 else 5.0) if is_vlvh else std_y
            return base, base * 2.0 + extra_exempt
    else:
        return (
            f"Bạn nhập học năm **{start_year}** (khóa **K{cohort}**), áp dụng theo **QĐ 1740/2018** "
            f"*(riêng quy định cảnh báo và buộc thôi học áp dụng chung theo Điều 19 QĐ 2346/2025)*."
        )

    def fmt_deadline(max_total: float) -> str:
        end_val = start_year + max_total
        if abs(end_val - round(end_val)) < 1e-6:
            return f"**năm {int(round(end_val))}**"
        whole = int(end_val)
        return f"**giữa năm {whole + 1}** *(hết HK1 năm học {whole}–{whole + 1})*"

    sys_lbl = "hệ VLVH" if is_vlvh else "hệ Chính quy"
    intro = f"Nhập học năm **{start_year}** thuộc khóa **K{cohort}** *({sys_lbl}, áp dụng {law})*."
    if birth_note:
        intro += f" {birth_note}"
    lines = [intro]

    if track == 4.0:
        b4, m4 = calc_max(4.0)
        lines.append(f"- Ngành hệ **{b4:g} năm** (Cử nhân / Kinh tế / Ngôn ngữ): học tối đa **{m4:g} năm**, hạn cuối tốt nghiệp là {fmt_deadline(m4)}.")
    elif track == 4.5:
        b45, m45 = calc_max(4.5)
        lines.append(f"- Ngành hệ **{b45:g} năm** (Kỹ sư / Kỹ thuật / CNTT): học tối đa **{m45:g} năm**, hạn cuối tốt nghiệp là {fmt_deadline(m45)}.")
    else:
        b4, m4 = calc_max(4.0)
        b45, m45 = calc_max(4.5)
        lines.append(f"- **Hệ Cử nhân / Kinh tế / Ngôn ngữ ({b4:g} năm):** Tối đa **{m4:g} năm** → hạn cuối ra trường là {fmt_deadline(m4)}.")
        lines.append(f"- **Hệ Kỹ sư / Kỹ thuật / CNTT / Mỏ / Địa chất... ({b45:g} năm):** Tối đa **{m45:g} năm** → hạn cuối ra trường là {fmt_deadline(m45)}.")

    if extra_exempt > 0:
        lines.append(f"- *(Đã cộng thêm {extra_exempt:g} năm miễn trừ NVQS / nghỉ ốm có phép)*.")
    if has_personal_leave:
        lines.append("- *Lưu ý:* Thời gian bảo lưu vì lý do cá nhân vẫn tính vào tổng thời gian tối đa ở trên.")
    else:
        lines.append(f"- *Lưu ý:* {cdr_note}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# 1. Tra cứu Năm nhập học / Mã khóa -> Khóa, Quy chế & Hạn chót tốt nghiệp
# ------------------------------------------------------------------------------
_TECH_MAJORS_NA = [
    "cntt", "cong nghe thong tin", "ky thuat phan mem", "khoa hoc may tinh", "mang may tinh",
    "tri tue nhan tao", "an toan thong tin", "khai thac mo", "tuyen khoang", "dia chat",
    "dia ky thuat", "thuy van", "dau khi", "loc hoa dau", "nang luong", "trac dia",
    "ban do", "quan ly dat dai", "dia chinh", "co dien", "co khi", "tu dong hoa",
    "co dien tu", "ky thuat o to", "xay dung", "cau duong", "cong trinh", "ky thuat moi truong",
    "vat lieu", "ky thuat hoa", "ky su", "he ky thuat", "nganh ky thuat", "khoa mo", "nganh mo",
]
_ECON_MAJORS_NA = [
    "kinh te", "quan tri kinh doanh", "qtkd", "ke toan", "tai chinh", "ngan hang",
    "thuong mai", "marketing", "du lich", "ngon ngu anh", "nna", "ngon ngu trung",
    "nntq", "he cu nhan", "nganh kinh te",
]


def solve_enrollment_deadline(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if "388" in q_na or "2017 ve truoc" in q_na or "truoc 2017" in q_na:
        return None
    if _has_phrase(q_na, ["lien thong", "van bang 2", "bang thu 2", "bang thu hai", "bang hai", "he cao dang"]):
        return None

    has_duration_kw = _has_phrase(
        q_na,
        [
            "toi da", "nam nao", "bao gio", "han chot", "han cuoi", "den bao gio",
            "toi nam nao", "den nam nao", "hoan thanh", "ra truong", "tot nghiep",
            "duoc hoc may nam", "hoc toi da", "het han", "qua han", "gia han",
            "k may", "khoa may", "thuoc khoa nao", "con may nam",
        ],
    )
    if not has_duration_kw:
        return None

    m_year = re.search(
        r"(?:vao truong|nhap hoc|nhap truong|tuyen sinh|trung tuyen|do dai hoc|vao humg|vao mo|hoc tu|hoc o mo tu|khoa tuyen sinh|bat dau hoc|vao dai hoc|vao nam)"
        r"(?:\s+(?:vao|tu|nam|cua|toi|em|minh|la|=|:)){0,5}\s*(20(?:1[8-9]|2[0-9]))\b",
        q_na,
    )
    if not m_year:
        m_year = re.search(r"\bnam\s+(?:nhap hoc\s+)?(?:cua\s+(?:toi|em|minh)\s+)?(?:la\s+)?(20(?:1[8-9]|2[0-8]))\b", q_na)
        if m_year:
            yr_cand = int(m_year.group(1))
            if re.search(rf"(?:quy che|quyet dinh|qd|luat|moi|sua doi|ban hanh|hien tai|nay la)\s*(?:nam\s*)?{yr_cand}", q_na):
                m_year = None

    m_cohort = re.search(r"\b(?:k|khoa)\s*(6[4-9]|7[0-3])\b", q_na)
    m_birth = re.search(r"(?:\bsinh nam\s*(200[2-9])\b|\b2k([2-9])\b)", q_na)
    birth_note = None
    if not m_year and m_cohort:
        if not _has_phrase(q_na, ["toi da", "nam nao", "han chot", "han cuoi", "den bao gio", "duoc hoc may nam", "hoc may nam", "het han"]):
            return None

    if m_year:
        start_year = int(m_year.group(1))
    elif m_cohort:
        start_year = 1955 + int(m_cohort.group(1))
    elif m_birth:
        byr = int(m_birth.group(1)) if m_birth.group(1) else (2000 + int(m_birth.group(2)))
        start_year = byr + 18
        birth_note = f"*(Giả định sinh năm `{byr}` nhập học năm `{start_year} = K{start_year - 1955}`)*"
    else:
        return None

    is_vlvh = _has_phrase(q_na, ["vlvh", "vua lam vua hoc", "vua hoc vua lam"])
    track = None
    if re.search(r"\b4[.,]5\s*nam\b", q_na) or _has_phrase(q_na, _TECH_MAJORS_NA):
        track = 4.5
    elif re.search(r"\b4\s*nam\b", q_na) or _has_phrase(q_na, _ECON_MAJORS_NA):
        track = 4.0

    nvqs_y = 0.0
    m_nvqs = re.search(r"(?:nghia vu quan su|nvqs|bo doi)\s*(\d+(?:[.,]\d+)?)\s*nam", q_na)
    if m_nvqs:
        nvqs_y = float(m_nvqs.group(1).replace(",", "."))

    sick_y = 0.0
    m_sick = re.search(r"(?:nghi om|chua benh|dieu tri|tai nan)\s*(\d+(?:[.,]\d+)?)\s*nam", q_na)
    if m_sick:
        sick_y = min(2.0, float(m_sick.group(1).replace(",", ".")))

    has_personal_leave = _has_phrase(q_na, ["bao luu", "ly do ca nhan", "nhu cau ca nhan"])
    return calc_deadline_direct(
        start_year=start_year,
        track=track,
        is_vlvh=is_vlvh,
        extra_exempt=nvqs_y + sick_y,
        has_personal_leave=has_personal_leave,
        birth_note=birth_note,
    )


# ------------------------------------------------------------------------------
# 2. Lộ trình tốt nghiệp khi còn nợ X môn / chưa TTTN / chưa ĐATN
# ------------------------------------------------------------------------------
def solve_graduation_roadmap(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if not _has_phrase(
        q_na,
        [
            "bao gio ra truong", "bao gio co the ra truong", "khi nao ra truong",
            "bao lau ra truong", "bao lau", "mat bao lau", "may hoc ky nua",
            "duoc di thuc tap", "di thuc tap", "thuc tap tot nghiep", "thuc tap doanh nghiep",
            "tttn", "ttdn",
        ],
    ):
        return None
    m_rem = re.search(r"(?:con|no|vuong)(?:\s+no|\s+lai|\s+dang\s+hoc|\s+cua\s+toi|\s+cua\s+em)?\s*(?:dung\s*|toi da\s*)?(\d{1,2})\s*(?:mon|hoc phan)", q_na)
    if not m_rem:
        return None
    n_mon = int(m_rem.group(1))
    chua_tt = any(k in q_na for k in ["chua thuc tap", "chua dang ky thuc tap", "chua di thuc tap", "chua di tttn", "chua di ttdn", "chua tttn", "chua ttdn"])
    if n_mon <= 2:
        step_note = f"kỳ này học nốt {n_mon} môn + đi thực tập, kỳ sau làm ĐATN" if chua_tt else f"hoàn tất nốt {n_mon} môn + bảo vệ ĐATN"
        return (
            f"Chỉ còn **{n_mon} môn** (≤ 2 môn) thì bạn **đã đủ điều kiện đăng ký đi Thực tập tốt nghiệp ngay** *(miễn GPA tích lũy ≥ 2.0)*. "
            f"Nếu thuận lợi, bạn sẽ mất khoảng **1 – 2 học kỳ** ({step_note}) rồi chờ xét cấp bằng trong tối đa 3 tháng — lưu ý phải trả xong cả {n_mon} môn này trước ngày bảo vệ ĐATN nhé."
        )
    return (
        f"Đang còn nợ **{n_mon} môn** (> 2 môn) nên bạn **chưa đủ điều kiện đi Thực tập tốt nghiệp ngay** *(quy chế chỉ cho nợ tối đa 2 môn)*. "
        f"Bạn nên đăng ký học lại ở kỳ phụ (5 tuần học + 1 tuần thi) để gỡ bớt ít nhất **{n_mon - 2} môn** xuống còn ≤ 2 môn rồi mới đi thực tập và làm ĐATN *(dự kiến khoảng 2 – 3 học kỳ)*."
    )


# ------------------------------------------------------------------------------
# 3. Tình huống có điểm B, C nhưng ngủ quên / bỏ thi cuối kỳ
# ------------------------------------------------------------------------------
def solve_exam_absence_with_scores(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if not _has_phrase(q_na, ["ngu quen", "bo thi", "vang thi", "khong di thi", "quen lich thi"]):
        return None
    has_bc = bool(
        re.search(r"\b(?:diem\s+)?[bc]\b", q_na)
        or _has_phrase(q_na, ["qua trinh", "chuyen can", "giua ky"])
    )
    if not has_bc:
        return None
    return (
        "Nếu bạn vắng thi cuối kỳ không phép (ngủ quên, tự ý bỏ thi) thì sẽ bị tính điểm **V = 0 cho toàn bộ học phần (trượt F)** — không được lấy điểm B, C kéo qua môn và phải học lại.\n\n"
        "*(Chỉ khi có lý do chính đáng kèm minh chứng được Khoa duyệt **Hoãn thi (H)** thì bạn mới được bảo lưu điểm B, C để thi bù kỳ sau)*."
    )


# ------------------------------------------------------------------------------
# 4 & 5. Tính điểm học phần xuôi (A, B, C / b1..b3 / c1..c2) & Tính ngược điểm A
# ------------------------------------------------------------------------------
_FILLER_WORDS = (
    r"(?:\s+(?!va\b|con\b|nhung\b|thi\b|vay\b|nen\b|de\b|nham\b|can\b|phai\b|muon\b|"
    r"diem\s+[abc]\b|[abc]\s*(?:=|:|la|duoc|dat|cua)\b|"
    r"qua\s+trinh\b|giua\s+ky\b|chuyen\s+can\b|cuoi\s+ky\b)[a-z]+){0,6}"
)
_SCORE_NUM = r"(\d+(?:[.,]\d+)?)(?!\s*(?:tc|tin|tiet|buoi|gio|nam|mon|hoc\s+phan|%)\b)"


def _find_component_score(q_na: str, comp_letter: str, alt_names_pat: str) -> Optional[float]:
    # 1) <tên thành phần> [của tôi / của em / hiện tại / là / được / = ...] <số>
    # Chặn trường hợp chữ cái đứng ngay sau từ chỉ mục tiêu ("xếp hạng A", "đạt loại B", "để được C")
    neg_target_prefix = r"(?<!xep hang )(?<!xep loai )(?<!hang )(?<!loai )(?<!muc )(?<!diem chu )(?<!de )(?<!nhan )(?<!len )"
    pat1 = (
        rf"{neg_target_prefix}\b(?:(?:diem\s+)?{comp_letter}|{alt_names_pat})"
        rf"{_FILLER_WORDS}\s*(?:=|:)?\s*{_SCORE_NUM}"
    )
    for m in re.finditer(pat1, q_na):
        # Đảm bảo không phải kiểu "cần bao nhiêu điểm A ... 8.5"
        prefix_ctx = q_na[max(0, m.start() - 22) : m.start()]
        if re.search(r"\b(?:can|may|bao nhieu)\s+(?:diem\s*)?$", prefix_ctx):
            continue
        val = float(m.group(1).replace(",", "."))
        if 0.0 <= val <= 10.0:
            return val

    # 2) <số> điểm <tên thành phần> (vd: "được 7 điểm B và 10 điểm C")
    pat2 = rf"\b{_SCORE_NUM}\s*diem\s+(?:{comp_letter}|{alt_names_pat})\b"
    m2 = re.search(pat2, q_na)
    if m2:
        val = float(m2.group(1).replace(",", "."))
        if 0.0 <= val <= 10.0:
            return val
    return None


def _detect_specific_target_grade(q_na: str) -> Optional[str]:
    """Bắt chính xác hạng điểm mục tiêu mà sinh viên hỏi (vd: 'nhận xếp hạng A', 'để đạt B+', 'qua môn')."""
    # Nếu sinh viên hỏi nhiều mốc cùng lúc ("qua môn hoặc đạt B+", "được B hay A") -> trả None để hiện bảng đầy đủ
    if re.search(r"\b(?:qua\s+mon|[abcd]\+?)\s+(?:hoac|hay)\s+(?:dat\s+|duoc\s+|len\s+|hang\s+|loai\s+)?(?:qua\s+mon|[abcd]\+?)(?!\w)", q_na):
        return None

    # 1. Nêu rõ "xếp hạng X", "xếp loại X", "hạng X", "loại X", "điểm chữ X", "mức X"
    m_explicit = re.search(
        r"\b(?:xep\s+hang|xep\s+loai|hang|loai|diem\s+chu|muc)\s*(a\+|a|b\+|b|c\+|c|d\+|d)(?!\w)",
        q_na,
    )
    if m_explicit:
        return m_explicit.group(1).upper()

    # 2. Sau liên từ chỉ mục đích: "để [tôi/em] [nhận/đạt/được/lên/có/lấy] [điểm/xếp hạng...] X"
    m_purpose = re.search(
        r"\b(?:de|nham|muon|phan\s+dau)\s+(?:(?:toi|em|minh|mon\s+nay|mon\s+do)\s+)?"
        r"(?:(?:nhan|dat|duoc|len|co|lay|kiem)\s+){0,2}"
        r"(?:(?:xep\s+hang|xep\s+loai|hang|loai|muc|diem\s+chu|diem|tong\s+ket)\s+)?"
        r"(a\+|a|b\+|b|c\+|c|d\+|d)(?!\w)",
        q_na,
    )
    if m_purpose:
        return m_purpose.group(1).upper()

    # 3. Hỏi qua môn / không trượt / thoát F -> mục tiêu D (4.0)
    if _has_phrase(q_na, ["qua mon", "khong truot", "khong rot", "khong tach", "thoat f", "du dau", "do mon"]):
        # Chỉ trả về D nếu sinh viên không đồng thời hỏi "qua môn hoặc đạt B+" (nếu hỏi nhiều mốc -> hiện bảng!)
        if not re.search(r"\b(?:hoac|hay|va)\s+(?:dat|duoc|len|hang|loai)?\s*[abc]\+?(?!\w)", q_na):
            return "D"

    # 4. "đạt/được/lên/nhận B+ / A+" (các điểm có dấu + hoàn toàn không bao giờ nhầm với tên thành phần A, B, C)
    m_plus = re.search(r"\b(?:dat|duoc|len|nhan)\s+(?:diem\s+)?([abcd]\+)(?!\w)", q_na)
    if m_plus:
        return m_plus.group(1).upper()

    return None


def solve_course_or_target_a(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    # Tránh nhầm với câu hỏi liệt kê GPA nhiều môn ("3 tín A, 2 tín B, 4 tín C")
    if len(re.findall(r"\b[1-9]\s*(?:tc|tin)\b", q_na)) >= 2:
        return None

    is_online = _has_phrase(q_na, ["truc tuyen", "online"]) or "50-40-10" in q_na

    b_subs = [float(x.replace(",", ".")) for x in re.findall(r"\bb[123]\b[^0-9,\.;]{0,20}?(\d+(?:[.,]\d+)?)", q_na)]
    c_subs = [float(x.replace(",", ".")) for x in re.findall(r"\bc[12]\b[^0-9,\.;]{0,20}?(\d+(?:[.,]\d+)?)", q_na)]
    b_subs = [v for v in b_subs if 0.0 <= v <= 10.0]
    c_subs = [v for v in c_subs if 0.0 <= v <= 10.0]

    A = _find_component_score(q_na, "a", r"thi\s+cuoi\s+ky|diem\s+thi\s+cuoi\s+ky|cuoi\s+ky")
    B = (sum(b_subs) / len(b_subs)) if b_subs else _find_component_score(q_na, "b", r"diem\s+qua\s+trinh|qua\s+trinh|kiem\s+tra\s+giua\s+ky|giua\s+ky")
    C = (sum(c_subs) / len(c_subs)) if c_subs else _find_component_score(q_na, "c", r"diem\s+chuyen\s+can|chuyen\s+can")

    asking_target_a = bool(
        _has_phrase(
            q_na,
            [
                "can bao nhieu", "can may", "can dat bao nhieu", "can thi bao nhieu", "can thi may",
                "phai bao nhieu", "phai dat bao nhieu", "phai thi bao nhieu", "phai duoc bao nhieu",
                "thi bao nhieu", "thi may diem", "bao nhieu diem nua", "may diem nua",
                "toi thieu bao nhieu", "it nhat bao nhieu", "may diem a", "bao nhieu diem a",
                "can a", "cuoi ky can", "con co hoi", "co co hoi", "co the dat", "co kha nang dat",
            ],
        )
        or re.search(r"\bcan\b[^?]{0,30}\bdiem\b", q_na)
    )

    specific_target = _detect_specific_target_grade(q_na)

    # Nếu đang hỏi cần thi bao nhiêu điểm (chưa thi A), đảm bảo không bắt nhầm A từ câu hỏi
    if asking_target_a and not re.search(r"\b(?:diem\s+a|thi\s+cuoi\s+ky|cuoi\s+ky)\b[^0-9,\.;]{0,20}\d", q_na):
        A = None

    # Trường hợp 1: Đã có đủ A, B, C -> Tính điểm tổng kết trực diện
    if A is not None and B is not None and C is not None and not asking_target_a:
        return calc_course_score_direct(A, B, C, is_online=is_online)

    # Trường hợp 2: Có B và C, hỏi điểm thi A cần đạt
    if B is not None and C is not None and (asking_target_a or specific_target is not None):
        if specific_target is not None:
            return calc_single_target_a_direct(B, C, specific_target, is_online=is_online)
        return calc_target_a_direct(B, C, is_online=is_online)

    # Trường hợp 3: Sinh viên chỉ mới cho điểm B (quên nêu điểm chuyên cần C) nhưng hỏi cần thi bao nhiêu
    if B is not None and C is None and A is None and asking_target_a:
        t_let = specific_target or "D"
        return calc_single_target_a_direct(
            B, 10.0, t_let, is_online=is_online, assumed_c_note="chuyên cần C = 10 do bạn chưa nêu C"
        )

    # Trường hợp 4: Sinh viên chỉ hỏi trung bình điểm B từ các bài b1, b2, b3
    if len(b_subs) >= 2 and A is None and C is None and not asking_target_a:
        return f"Điểm quá trình **B** trung bình của bạn là **({ ' + '.join(f'{x:g}' for x in b_subs) }) / {len(b_subs)} = {B:.2f} điểm**."

    return None


# ------------------------------------------------------------------------------
# 6. Tính điểm chuyên cần c2, Kiểm tra cấm thi (> 20%) & Số tiết nghỉ tối đa
# ------------------------------------------------------------------------------
def solve_attendance(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if not _has_phrase(q_na, ["cam thi", "chuyen can", "c2", "nghi", "vang", "cup", "bung", "tron"]):
        return None

    m_tc = re.search(r"\b([1-6])\s*(?:tc|tin(?:\s+chi)?)\b", q_na)
    m_tot = (
        re.search(r"(?:tong(?:\s+cong)?|mon|hoc\s+phan)(?:\s+cua\s+(?:toi|em|minh))?(?:\s+co|\s+la)?\s*(\d{2,3})\s*(?:tiet|gio)\b", q_na)
        or re.search(r"(?:tren|/)\s*(?:tong\s*)?(\d{2,3})\s*(?:tiet|gio)\b", q_na)
    )
    m_shift = (
        re.search(r"(?:ca|moi\s+buoi|1\s+buoi)\s*([1-5])\s*(?:tiet|gio)\b", q_na)
        or re.search(r"\b([1-5])\s*(?:tiet|gio)\s*(?:/|1|mot)\s*buoi\b", q_na)
    )
    _abs_verb = r"(?:nghi|vang|cup|bung|tron)(?:\s+(?:hoc|mat|het|tong\s+cong|khoang|toi|den|da|khong\s+phep|mat\s+roi))*"
    m_abs_p = re.search(rf"{_abs_verb}\s*(\d+(?:[.,]\d+)?)\s*(?:tiet|gio)\b", q_na)
    m_abs_b = re.search(rf"{_abs_verb}\s*(\d+(?:[.,]\d+)?)\s*buoi\b", q_na)

    total_periods = None
    if m_tot:
        total_periods = float(m_tot.group(1))
    elif m_tc:
        total_periods = int(m_tc.group(1)) * 15.0

    if total_periods is None:
        return None

    if m_abs_p:
        abs_p = float(m_abs_p.group(1).replace(",", "."))
        return calc_attendance_direct(total_periods, abs_p)

    if m_abs_b and m_shift:
        buoi = float(m_abs_b.group(1).replace(",", "."))
        p_per_b = int(m_shift.group(1))
        abs_p = buoi * p_per_b
        return f"*(Nghỉ {buoi:g} buổi × {p_per_b} tiết = {abs_p:g} tiết)* — " + calc_attendance_direct(total_periods, abs_p)

    if m_abs_b:
        buoi = float(m_abs_b.group(1).replace(",", "."))
        max_ok = int(total_periods * 0.20)
        parts = []
        for p_per_b in (2, 3, 4):
            ap = buoi * p_per_b
            pct = (ap / total_periods) * 100.0
            if pct > 20.0:
                parts.append(f"- **Ca {p_per_b} tiết/buổi** ({ap:g}/{int(total_periods)} tiết = {pct:.1f}%): **Bị cấm thi** (C = 0).")
            else:
                c2 = max(0.0, 10.0 - int(pct // 2))
                parts.append(f"- **Ca {p_per_b} tiết/buổi** ({ap:g}/{int(total_periods)} tiết = {pct:.1f}%): **Được dự thi**, điểm chuyên cần **c2 = {c2:.1f}**.")
        return (
            f"Môn **{int(total_periods)} tiết** được nghỉ tối đa **20% ({max_ok} tiết)**. Với **{buoi:g} buổi** đã nghỉ, kết quả tùy theo số tiết mỗi buổi của bạn:\n"
            + "\n".join(parts)
        )

    if _has_phrase(q_na, ["toi da", "bao nhieu tiet", "may tiet", "bao nhieu buoi", "may buoi"]):
        max_ok = int(total_periods * 0.20)
        return (
            f"Với môn **{int(total_periods)} tiết**, bạn được nghỉ tối đa **{max_ok} tiết (20%)** mà vẫn được đi thi; nghỉ từ **{max_ok + 1} tiết** trở lên sẽ bị cấm thi.\n"
            f"- Quy ra số buổi: tối đa **{max_ok // 2} buổi** (ca 2 tiết), **{max_ok // 3} buổi** (ca 3 tiết) hoặc **{max_ok // 4} buổi** (ca 4 tiết)."
        )
    return None


# ------------------------------------------------------------------------------
# 7. Tính GPA từ danh sách môn (vd "3 tín A, 2 tín B+, 4 tín 6.0")
# ------------------------------------------------------------------------------
def solve_gpa_from_list(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    pairs = re.findall(r"\b([1-9])\s*(?:tc|tin(?:\s+chi)?)\s*(?:diem\s*|dat\s*|duoc\s*)?([abcdf]\+?|\d(?:[.,]\d{1,2})?|10(?:[.,]0)?)(?!\w)", q_na)
    if len(pairs) < 2:
        pairs = re.findall(r"\b([1-9])\s*[:=]\s*([abcdf]\+?|\d(?:[.,]\d{1,2})?|10(?:[.,]0)?)(?!\w)", q_na)
    if len(pairs) < 2:
        return None

    sem_w, sem_c, cum_w, cum_c = 0.0, 0, 0.0, 0
    items_desc = []
    for c_str, g_str in pairs:
        c = int(c_str)
        up = g_str.upper()
        if up in LETTER_TO_4:
            let, s4 = up, LETTER_TO_4[up]
        else:
            val = float(g_str.replace(",", "."))
            if val <= 4.0 and ("." in g_str or "," in g_str) and "thang 4" in q_na:
                let, s4 = f"{val:g}", val
            else:
                _, let, s4 = score10_to_grade(val)
        sem_w += s4 * c
        sem_c += c
        if s4 >= 1.0:
            cum_w += s4 * c
            cum_c += c
        items_desc.append(f"`{c}TC` ({let}={s4})")

    gpa_sem = _round_dec(sem_w / sem_c, 2) if sem_c > 0 else 0.0
    gpa_cum = _round_dec(cum_w / cum_c, 2) if cum_c > 0 else 0.0
    return (
        f"Với các môn đã nhập ({', '.join(items_desc)}), **GPA học kỳ** của bạn đạt **{gpa_sem:.2f}/4.0** *(loại **{classify_gpa(gpa_sem)}**, tính trên {sem_c} TC)* "
        f"và **GPA tích lũy** (chỉ tính môn đạt) là **{gpa_cum:.2f}/4.0** *({cum_c} TC)*."
    )


# ------------------------------------------------------------------------------
# 8. Giả lập cải thiện điểm 1 môn nâng GPA tích lũy
# ------------------------------------------------------------------------------
def solve_gpa_improvement(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if not _has_phrase(q_na, ["cai thien", "hoc lai", "keo gpa", "nang gpa"]):
        return None
    m_gpa = re.search(r"(?:gpa|tbc)(?:\s+(?:cua\s+(?:toi|em|minh)|tich\s+luy|hien\s+tai|dang|la|dat|duoc|=|:))*\s*(\d[.,]\d{1,2})", q_na)
    m_tot = re.search(r"(\d{2,3})\s*(?:tc|tin(?:\s+chi)?)", q_na)
    m_mon = re.search(r"mon(?:\s+do|\s+nay)?\s*(\d)\s*(?:tc|tin(?:\s+chi)?)", q_na)
    m_pair = re.search(r"tu\s*(?:diem\s*|hang\s*)?([cdf]\+?|[0-4][.,]\d)\s*len\s*(?:diem\s*|hang\s*)?([abcdf]\+?|[0-4][.,]\d)", q_na)
    if not (m_gpa and m_tot and m_mon and m_pair):
        return None

    cur_gpa = float(m_gpa.group(1).replace(",", "."))
    tot_c = int(m_tot.group(1))
    mon_c = int(m_mon.group(1))
    if tot_c <= 0 or mon_c > tot_c:
        return None

    def to4(tok: str) -> float:
        up = tok.upper()
        return LETTER_TO_4[up] if up in LETTER_TO_4 else float(tok.replace(",", "."))

    old4, new4 = to4(m_pair.group(1)), to4(m_pair.group(2))
    delta = (mon_c * (new4 - old4)) / tot_c
    new_gpa = _round_dec(cur_gpa + delta, 2)
    return (
        f"Khi cải thiện môn **{mon_c} TC** này, GPA tích lũy của bạn sẽ tăng thêm **+{delta:.3f}**, từ {cur_gpa:.2f} lên **{new_gpa:.2f}/4.0** *(xếp loại **{classify_gpa(new_gpa)}**)*."
    )


# ------------------------------------------------------------------------------
# 9. Tính GPA mục tiêu cần đạt trong N tín chỉ kỳ tới để đạt hạng bằng
# ------------------------------------------------------------------------------
def solve_target_gpa_next_semester(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if not _has_phrase(q_na, ["ky toi", "ky sau", "con lai", "hoc them", "can dat", "can gpa", "trung binh may", "len bang", "dat bang"]):
        return None

    m_cur_c = (
        re.search(r"(?:tich luy|da hoc|hien co|dang co)(?:\s+(?:duoc|cua\s+(?:toi|em|minh)|la))*?\s*(\d{2,3})\s*(?:tc|tin)", q_na)
        or re.search(r"\b(\d{2,3})\s*(?:tc|tin(?:\s+chi)?)\s*tich luy\b", q_na)
    )
    m_new_c = re.search(r"(?:ky toi|ky sau|con|con lai|hoc them|dang ky(?:\s+them)?)(?:\s+(?:toi|em|minh|hoc|dang\s+ky))*?\s*(\d{1,2})\s*(?:tc|tin)", q_na)
    m_cur_gpa = re.search(r"(?:gpa|tbc|diem trung binh)(?:\s+(?:cua\s+(?:toi|em|minh)|tich\s+luy|hien\s+tai|dang|la|dat|duoc|=|:))*\s*([1-3][.,]\d{1,2})", q_na)

    if not (m_cur_c and m_new_c and m_cur_gpa):
        return None

    cur_c = int(m_cur_c.group(1))
    new_c = int(m_new_c.group(1))
    cur_gpa = float(m_cur_gpa.group(1).replace(",", "."))
    if cur_c <= 0 or new_c <= 0:
        return None

    target_gpa = None
    m_target_num = re.search(r"(?:len|dat|muc tieu)\s*(?:gpa\s*)?([23][.,]\d{1,2})", q_na)
    if m_target_num:
        target_gpa = float(m_target_num.group(1).replace(",", "."))
    elif "xuat sac" in q_na:
        target_gpa = 3.60
    elif "gioi" in q_na:
        target_gpa = 3.20
    elif "kha" in q_na:
        target_gpa = 2.50
    elif "trung binh" in q_na or "ra truong" in q_na:
        target_gpa = 2.00

    if target_gpa is None or target_gpa <= cur_gpa:
        return None

    eff_target = max(0.0, target_gpa - 0.005)
    req_exact = (target_gpa * (cur_c + new_c) - cur_gpa * cur_c) / new_c
    req_round = (eff_target * (cur_c + new_c) - cur_gpa * cur_c) / new_c
    max_possible = _round_dec((cur_gpa * cur_c + 4.0 * new_c) / (cur_c + new_c), 2)

    if req_round > 4.0:
        return (
            f"Chỉ với **{new_c} TC** học mới thì **chưa thể kéo GPA lên {target_gpa:.2f}** được *(dù đạt tuyệt đối A+ = 4.0 cả {new_c} TC thì GPA tối đa cũng chỉ lên **{max_possible:.2f}** thôi)*. "
            f"Bạn nên kết hợp đăng ký **học cải thiện** một số môn cũ đang bị điểm D, D+ hoặc C nhé."
        )

    return (
        f"Để kéo GPA tích lũy từ {cur_gpa:.2f} ({cur_c} TC) lên **{target_gpa:.2f} ({classify_gpa(target_gpa)})**, trong **{new_c} TC** sắp tới bạn cần đạt trung bình ít nhất "
        f"**{_ceil_dec(max(0.0, req_round), 2):.2f}/4.0** *(nhờ làm tròn từ {eff_target:.3f}; nếu tính chẵn là **{_ceil_dec(min(4.0, req_exact), 2):.2f}/4.0**)*."
    )


# ------------------------------------------------------------------------------
# 10. Kiểm tra Năm đào tạo & Cảnh báo học tập (Điều 18 & 19 QĐ 2346 - mọi khóa)
# ------------------------------------------------------------------------------
def solve_standing_warning(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    m_cred = (
        re.search(r"tich luy(?:\s+(?:duoc|cua\s+(?:toi|em|minh)|hien\s+tai|la|=|:))*?\s*(\d{1,3})\s*(?:tc|tin)", q_na)
        or re.search(r"(?:co|duoc)\s*(\d{2,3})\s*(?:tc|tin(?:\s+chi)?)\s*tich luy", q_na)
    )
    if not m_cred:
        return None

    credits = int(m_cred.group(1))
    if credits < 32:
        yr, min_gpa = 1, 1.2
    elif credits <= 64:
        yr, min_gpa = 2, 1.4
    elif credits <= 95:
        yr, min_gpa = 3, 1.6
    elif credits <= 127:
        yr, min_gpa = 4, 1.8
    else:
        yr, min_gpa = 5, 1.8

    m_gpa = re.search(r"(?:gpa|tbc|dtb|diem trung binh)(?:\s+(?:cua\s+(?:toi|em|minh)|tich\s+luy|hien\s+tai|dang|la|dat|duoc|=|:))*\s*(\d[.,]\d{1,2})", q_na)
    m_debt = re.search(r"no(?:\s+dong)?\s*(\d{1,2})\s*(?:tc|tin)", q_na)
    m_fail_ratio = re.search(r"truot\s*(\d{1,2})\s*/\s*(\d{1,2})\s*(?:tc|tin)", q_na)

    warns = []
    gpa_val = float(m_gpa.group(1).replace(",", ".")) if m_gpa else None
    if gpa_val is not None and gpa_val < min_gpa:
        warns.append(f"GPA tích lũy `{gpa_val:.2f} < {min_gpa:.1f}` (ngưỡng Năm {yr})")
    if m_debt and int(m_debt.group(1)) > 24:
        warns.append(f"nợ đọng `{m_debt.group(1)} TC > 24 TC`")
    if m_fail_ratio:
        f_c, tot_c = int(m_fail_ratio.group(1)), int(m_fail_ratio.group(2))
        if tot_c > 0 and (f_c / tot_c) > 0.5:
            warns.append(f"trượt `{f_c}/{tot_c} TC` (`{f_c/tot_c*100:.1f}% > 50%`)")

    gpa_str = f", học lực **{classify_gpa(gpa_val)}** (GPA {gpa_val:.2f})" if gpa_val is not None else ""
    if warns:
        return (
            f"Với **{credits} TC** tích lũy (xếp **Sinh viên Năm {yr}**{gpa_str}), bạn sẽ **bị cảnh báo học tập** do {', '.join(warns)}. "
            f"Ở học kỳ chính kế tiếp, bạn chỉ được đăng ký từ **10 TC đến tối đa 14 TC**."
        )
    if gpa_val is not None or m_debt or m_fail_ratio:
        return (
            f"Với **{credits} TC** tích lũy (xếp **Sinh viên Năm {yr}**{gpa_str}), hiện bạn **không bị cảnh báo học tập** "
            f"*(ngưỡng cảnh báo của Năm {yr} là GPA tích lũy < {min_gpa:.1f}, nợ đọng > 24 TC hoặc trượt > 50% số tín trong kỳ)*."
        )
    return f"Tích lũy **{credits} TC** được xếp là **Sinh viên Năm {yr}** *(ngưỡng GPA tích lũy cảnh báo của Năm {yr} là dưới **{min_gpa:.1f}**)*."


# ------------------------------------------------------------------------------
# 11. Kiểm tra quỹ 5% tín chỉ học lại hạ bậc bằng Xuất sắc / Giỏi
# ------------------------------------------------------------------------------
def solve_honor_quota(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if not (_has_phrase(q_na, ["ha bang", "ha bac", "5 phan tram", "giu bang gioi", "bang xuat sac"]) or "5%" in q_na):
        return None
    m_tot = re.search(r"(?:nganh|chuong trinh|ctdt|tong)(?:\s+(?:cua|toi|em|minh|la|co|hoc))*?\s*(\d{3})\s*(?:tc|tin)", q_na)
    if not m_tot:
        return None
    tot_c = int(m_tot.group(1))
    limit = tot_c * 0.05

    m_retake = re.search(r"(?:truot|hoc lai|cai thien)(?:\s+va\s+cai\s+thien|\s+tong\s+cong|\s+het|\s+mat)?\s*(\d{1,2})\s*(?:tc|tin)", q_na)
    is_improve_only = ("cai thien" in q_na) and ("truot" not in q_na) and ("hoc lai" not in q_na)
    is_k69 = bool(re.search(r"\b(?:k|khoa)\s*(?:69|7\d)\b", q_na) or "2024" in q_na or "2025" in q_na)
    is_k66_68 = bool(re.search(r"\b(?:k|khoa)\s*6[678]\b", q_na) or any(y in q_na for y in ("2021", "2022", "2023")))

    if m_retake:
        rc = int(m_retake.group(1))
        if is_k69 and is_improve_only:
            return (
                f"Bạn **không bị hạ bằng** nhé! Với khóa **K69+** (QĐ 2346/2025), học cải thiện các môn đã qua (D, D+, C) **không bị tính** vào ngưỡng 5% ({limit:.2f} TC), trường chỉ tính tín chỉ học lại do trượt F thôi."
            )
        over = rc > limit
        verdict = "bạn sẽ **bị hạ 1 bậc bằng** (Xuất sắc xuống Giỏi; Giỏi xuống Khá)" if over else f"bạn **không bị hạ bằng** *(vẫn nằm trong giới hạn 5% = {limit:.2f} TC)*"
        scope = "K69+ chỉ tính môn trượt F" if is_k69 else ("K66–K68 tính cả học lại và học cải thiện" if is_k66_68 else "lưu ý K66–K68 tính cả học cải thiện, còn K69+ chỉ tính môn trượt F")
        return f"Với **{rc}/{tot_c} TC** (ngưỡng 5% là **{limit:.2f} TC**), {verdict} *({scope})*."
    return f"Với chương trình **{tot_c} TC**, giới hạn 5% để không bị hạ bằng Giỏi/Xuất sắc là tối đa **{limit:.2f} TC** *(tức không quá {int(limit)} TC; K69+ chỉ tính môn trượt F, còn K66–K68 tính cả môn cải thiện)*."


# ------------------------------------------------------------------------------
# 12. Tra cứu nhanh quy đổi điểm chứng chỉ Ngoại ngữ & CNTT (QĐ 1164 & 2523)
# ------------------------------------------------------------------------------
def solve_certificate_lookup(query: str) -> Optional[str]:
    q_na = _strip_acc(query)

    m_ielts = re.search(r"\bielts(?:\s+(?:cua\s+(?:toi|em|minh)|dat|duoc|la|=|:))*\s*(\d(?:[.,]\d)?)\b", q_na)
    if m_ielts:
        sc = float(m_ielts.group(1).replace(",", "."))
        if sc < 4.0:
            return f"Mức **IELTS {sc:g}** hiện **chưa đạt Chuẩn đầu ra Bậc 3** (cần từ 4.0 trở lên) và cũng chưa được miễn học phần Tiếng Anh nhé."
        if sc < 5.5:
            return (
                f"Với **IELTS {sc:g}**, bạn **đã đạt Chuẩn đầu ra Ngoại ngữ Bậc 3** (hệ Đại trà), nhưng **chưa được miễn học Tiếng Anh 1, 2, 3, 4** *(cần từ IELTS **5.5** trở lên mới được miễn học và quy đổi điểm)*."
            )
        if sc < 6.0:
            return (
                "Với **IELTS 5.5**, bạn **đạt Chuẩn đầu ra Bậc 4** (đủ cho cả Đại trà, CLC và CTTT) và **được miễn học** với mức quy đổi: **TA1 = 10, TA2 = 10, TA3 = 9, TA4 = 9** *(ngành Ngôn ngữ Anh: TATH 1, 2 = 8)*."
            )
        if sc < 7.0:
            return (
                f"Với **IELTS {sc:g}**, bạn **đạt Chuẩn đầu ra Bậc 4** (Đại trà, CLC, CTTT) và **được miễn học** toàn bộ **TA1, TA2, TA3, TA4 = 10 điểm** *(ngành Ngôn ngữ Anh: TATH 1, 2 = 9)*."
            )
        return (
            f"Với **IELTS {sc:g}**, bạn **đạt Chuẩn đầu ra Bậc 5+** (đủ cho mọi ngành kể cả Ngôn ngữ Anh) và được quy đổi tối đa **10 điểm** cho tất cả học phần Tiếng Anh."
        )

    m_vstep = re.search(r"\bvstep(?:\s+(?:cua\s+(?:toi|em|minh)|dat|duoc|la|=|:))*\s*(\d(?:[.,]\d)?|10)\b", q_na)
    if m_vstep:
        sc = float(m_vstep.group(1).replace(",", "."))
        if sc < 4.0:
            return f"**VSTEP {sc:g}** hiện chưa đạt Chuẩn đầu ra Bậc 3 (cần từ 4.0 trở lên) và chưa được miễn học Tiếng Anh."
        if sc < 6.0:
            return f"Với **VSTEP {sc:g}**, bạn **đã đạt Chuẩn đầu ra Bậc 3** (Đại trà), nhưng **chưa được miễn học TA1–TA4** *(cần từ VSTEP 6.0 trở lên)*."
        if sc <= 7.5:
            return f"Với **VSTEP {sc:g}**, bạn **đạt Chuẩn đầu ra Bậc 4** (Đại trà & CLC) và được miễn học: **TA1 = 10, TA2 = 10, TA3 = 9, TA4 = 9** *(TATH 1, 2 = 8)*."
        if sc < 8.5:
            return f"Với **VSTEP {sc:g}**, bạn **đạt Chuẩn đầu ra Bậc 4** (Đại trà & CLC) và được miễn toàn bộ **TA1–TA4 = 10 điểm** *(TATH 1, 2 = 9)*."
        return f"Với **VSTEP {sc:g}**, bạn **đạt Chuẩn đầu ra Bậc 5** (đủ cho mọi ngành kể cả Ngôn ngữ Anh) và được quy đổi **10 điểm** toàn bộ học phần Tiếng Anh."

    m_mos = re.search(r"\bmos(?:\s+specialist)?(?:\s+(?:tong|dat|duoc|la|=|:))*\s*(\d{4})\b", q_na)
    if m_mos:
        sc = int(m_mos.group(1))
        if sc >= 2400:
            pts = 10 if sc >= 2700 else 9
            return f"**MOS Specialist tổng {sc} điểm** (đủ 3/5 mô-đun) được công nhận **đạt Chuẩn đầu ra CNTT** và quy đổi **{pts} điểm** môn Tin học đại cương."

    m_ic3 = re.search(r"\bic3(?:\s+(?:tong|dat|duoc|la|=|:))*\s*(\d{4})\b", q_na)
    if m_ic3:
        sc = int(m_ic3.group(1))
        if sc >= 2330:
            pts = 10 if sc >= 2670 else 9
            return f"**IC3 tổng {sc} điểm** (3 mô-đun) được công nhận **đạt Chuẩn đầu ra CNTT** và quy đổi **{pts} điểm** môn Tin học đại cương."

    m_icdl = re.search(r"\bicdl(?:\s+(?:tong|dat|duoc|la|=|:))*\s*(\d{4})\b", q_na)
    if m_icdl:
        sc = int(m_icdl.group(1))
        if sc >= 1441:
            pts = 10 if sc >= 1621 else 9
            return f"**ICDL Profile tổng {sc} điểm** (5 mô-đun) được công nhận **đạt Chuẩn đầu ra CNTT** và quy đổi **{pts} điểm** môn Tin học đại cương."

    if "toeic" in q_na:
        m_lr = re.search(r"(?:l\s*&?\s*r|nghe\s*doc)\s*(?:=|:|dat|duoc|la)?\s*(\d{3})\b", q_na)
        m_sw = re.search(r"(?:s\s*&?\s*w|noi\s*viet)\s*(?:=|:|dat|duoc|la)?\s*(\d{3})\b", q_na)
        if m_lr and m_sw:
            lr, sw = int(m_lr.group(1)), int(m_sw.group(1))
            if lr >= 850 and sw >= 330:
                return f"**TOEIC 4 kỹ năng (L&R {lr}, S&W {sw})** đạt **Bậc 5** (đủ mọi ngành kể cả Ngôn ngữ Anh) và miễn toàn bộ TA1–TA4, TATH 1–2 = **10 điểm**."
            if lr >= 730 and sw >= 290:
                return f"**TOEIC 4 kỹ năng (L&R {lr}, S&W {sw})** đạt **Bậc 4** (Đại trà, CLC, CTTT) và miễn TA1–TA4 = **10 điểm** *(TATH 1–2 = 9)*."
            if lr >= 600 and sw >= 270:
                return f"**TOEIC 4 kỹ năng (L&R {lr}, S&W {sw})** đạt **Bậc 4** (Đại trà & CLC), miễn **TA1, 2 = 10; TA3, 4 = 9** *(TATH 1–2 = 8)*."
            if lr >= 450 and sw >= 190:
                return f"**TOEIC 4 kỹ năng (L&R {lr}, S&W {sw})** đã **đạt Chuẩn đầu ra Bậc 3** (cho cả K69+), nhưng **chưa đủ mức miễn học TA1–TA4** *(cần L&R ≥ 600 và S&W ≥ 270)*."
            return f"**TOEIC (L&R {lr}, S&W {sw})** hiện **chưa đạt Bậc 3** *(cần đồng thời L&R ≥ 450 và S&W ≥ 190)*."
        m_one = re.search(r"\btoeic\b[^.?!]{0,55}?\b([2-9]\d{2})\b", q_na)
        if m_one:
            sc = int(m_one.group(1))
            if sc >= 450:
                return (
                    f"Với mức **TOEIC {sc} điểm**:\n"
                    f"- **Nếu bạn là K69+ (nhập học từ 2024):** Cần có thêm bài thi **Nói - Viết (S&W ≥ 190)** để đủ **TOEIC 4 kỹ năng** mới được tính Chuẩn đầu ra Bậc 3 *(chỉ có 2 kỹ năng Nghe - Đọc là chưa đủ)*.\n"
                    f"- **Nếu bạn từ K68 trở về trước:** Đã đủ mức Bậc 3 hệ Đại trà (L&R ≥ 450)."
                )
    return None


# ------------------------------------------------------------------------------
# 13. Quy đổi Đơn vị học trình (ĐVHT) -> Tín chỉ
# ------------------------------------------------------------------------------
def solve_dvht(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    m = re.search(r"\b([1-8])\s*(?:dvht|don vi hoc trinh)\b", q_na)
    if not m:
        return None
    dv = int(m.group(1))
    tc = (dv + 1) // 2
    return f"**{dv} ĐVHT** được quy đổi tương đương **{tc} tín chỉ** *(nguyên tắc: 1–2 ĐVHT = 1 TC; 3–4 = 2 TC; 5–6 = 3 TC; 7–8 = 4 TC)*."


# ------------------------------------------------------------------------------
# 14. Kiểm tra làm tròn & quy đổi điểm tổng kết hệ 10 nhạy cảm (3.95, 8.45...)
# ------------------------------------------------------------------------------
def solve_score10_conversion(query: str) -> Optional[str]:
    q_na = _strip_acc(query)
    if _has_phrase(q_na, ["ielts", "vstep", "toeic", "toefl", "hsk", "mos", "ic3", "gpa", "tbc", "tich luy", "tiet", "buoi"]):
        return None
    has_grade_ask = bool(
        _has_phrase(q_na, ["qua mon", "truot", "rot", "tach", "lam tron", "diem chu", "he 4", "thang 4", "xep hang"])
        or re.search(r"\b(?:duoc|len|dat|nhan)(?:\s+duoc)?(?:\s+xep\s+hang|\s+hang|\s+loai|\s+diem|\s+muc)?\s*[abcdf]\+?(?!\w)", q_na)
    )
    if not has_grade_ask:
        return None

    cand_nums = []
    for m in re.finditer(r"\b(\d(?:[.,]\d{1,2})?|10(?:[.,]0+)?)\b(?!\s*(?:tc|tin|nam|mon|hoc\s+phan|ky)\b)", q_na):
        val = float(m.group(1).replace(",", "."))
        if 0.0 <= val <= 10.0:
            cand_nums.append(val)
    if not cand_nums:
        return None

    dec_nums = [v for v in cand_nums if abs(v - round(v)) > 1e-6]
    raw_s = dec_nums[0] if dec_nums else cand_nums[-1]
    rounded_s, letter, s4 = score10_to_grade(raw_s)
    passed = letter != "F"
    improve_note = (
        "có thể đăng ký học cải thiện nếu muốn nâng điểm"
        if letter in {"C", "D+", "D"}
        else ("bắt buộc phải học lại" if letter == "F" else "đã đạt từ mức B trở lên nên không thuộc diện học cải thiện")
    )
    status_lbl = "Qua môn" if passed else "Chưa đạt — trượt môn"
    return (
        f"Mức **{raw_s:g} điểm** được làm tròn 1 chữ số thập phân thành **{rounded_s:.1f}**, tương ứng điểm **{letter} ({s4}/4.0 — {status_lbl})** "
        f"*({improve_note})*."
    )


SOLVERS = [
    solve_enrollment_deadline,
    solve_graduation_roadmap,
    solve_exam_absence_with_scores,
    solve_course_or_target_a,
    solve_attendance,
    solve_gpa_from_list,
    solve_gpa_improvement,
    solve_target_gpa_next_semester,
    solve_standing_warning,
    solve_honor_quota,
    solve_certificate_lookup,
    solve_dvht,
    solve_score10_conversion,
]


def resolve_academic_query(query: str) -> Optional[str]:
    """Trả về câu trả lời tính toán/suy luận trực diện, ngắn gọn nếu câu hỏi chứa số liệu/năm/điểm cụ thể."""
    if not query or not query.strip():
        return None
    if is_explicit_out_of_scope(query):
        return None
    for solver in SOLVERS:
        try:
            ans = solver(query)
            if ans:
                return ans
        except Exception:
            continue
    return None
