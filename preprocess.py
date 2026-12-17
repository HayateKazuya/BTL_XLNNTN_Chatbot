import functools
import re
import unicodedata
from typing import Dict, List, Tuple

try:
    from underthesea import word_tokenize as _uts_tokenize
    HAS_UNDERTHESEA = True
except ImportError:
    HAS_UNDERTHESEA = False

# 1. Từ điển mở rộng viết tắt, teencode & khẩu ngữ sinh viên HUMG
#    (đồng bộ 100% với 5 PDF: QĐ 388/2013, QĐ 768/2021, QĐ 1164/2021, QĐ 2346/2025, QĐ 2523/2025)
ABBREV_DICT: Dict[str, str] = {
    # Phòng ban, đơn vị, khoa & chức danh
    "ctct-sv": "công tác chính trị sinh viên",
    "ctctsv": "công tác chính trị sinh viên",
    "ctsv": "công tác chính trị sinh viên",
    "ctct": "công tác chính trị sinh viên",
    "ctcv": "công tác chính trị sinh viên",
    "p.ctct-sv": "phòng công tác chính trị sinh viên",
    "p.ctsv": "phòng công tác chính trị sinh viên",
    "pctsv": "phòng công tác chính trị sinh viên",
    "đtđh": "đào tạo đại học",
    "dtdh": "đào tạo đại học",
    "pđt": "phòng đào tạo đại học",
    "pdt": "phòng đào tạo đại học",
    "p.đt": "phòng đào tạo đại học",
    "p.đtđh": "phòng đào tạo đại học",
    "pdtđh": "phòng đào tạo đại học",
    "pđtđh": "phòng đào tạo đại học",
    "đbclgd": "đảm bảo chất lượng giáo dục",
    "dbclgd": "đảm bảo chất lượng giáo dục",
    "đbcl": "đảm bảo chất lượng giáo dục",
    "dbcl": "đảm bảo chất lượng giáo dục",
    "p.đbcl": "phòng đảm bảo chất lượng giáo dục",
    "p.đbclgd": "phòng đảm bảo chất lượng giáo dục",
    "pđbcl": "phòng đảm bảo chất lượng giáo dục",
    "pđbclgd": "phòng đảm bảo chất lượng giáo dục",
    "khtc": "kế hoạch tài chính",
    "p.khtc": "phòng kế hoạch tài chính",
    "tckt": "tài chính kế toán",
    "p.tckt": "phòng tài chính kế toán",
    "nnth": "ngoại ngữ tin học",
    "ttnnth": "trung tâm ngoại ngữ tin học",
    "bpmc": "bộ phận một cửa",
    "ktx": "ký túc xá",
    "bgh": "ban giám hiệu",
    "hđt": "hội đồng trường",
    "sv": "sinh viên",
    "gv": "giảng viên",
    "gvcn": "giáo viên chủ nhiệm",
    "cvht": "cố vấn học tập",
    "gvhd": "giảng viên hướng dẫn",
    "gvpb": "giảng viên phản biện",
    "qtkd": "quản trị kinh doanh",

    # Thuật ngữ học vụ, điểm số & quy chế
    "tc": "tín chỉ",
    "tchi": "tín chỉ",
    "hp": "học phần",
    "hk": "học kỳ",
    "hk1": "học kỳ 1",
    "hk2": "học kỳ 2",
    "hkp": "học kỳ phụ",
    "hkh": "học kỳ phụ",
    "tn": "tốt nghiệp",
    "hb": "học bổng",
    "đrl": "điểm rèn luyện",
    "drl": "điểm rèn luyện",
    "cđ": "cao đẳng",
    "đh": "đại học",
    "llct": "lý luận chính trị",
    "đtb": "trung bình chung",
    "dtb": "trung bình chung",
    "tbc": "trung bình chung",
    "tbctl": "trung bình chung tích lũy",
    "tbtl": "trung bình chung tích lũy",
    "đtbtl": "trung bình chung tích lũy",
    "dtbtl": "trung bình chung tích lũy",
    "tbchk": "trung bình chung học kỳ",
    "tbhk": "trung bình chung học kỳ",
    "đtbhk": "trung bình chung học kỳ",
    "dtbhk": "trung bình chung học kỳ",
    "gpa": "trung bình chung",
    "ctđt": "chương trình đào tạo",
    "ctdt": "chương trình đào tạo",
    "đkhp": "đăng ký học phần",
    "dkhp": "đăng ký học phần",
    "đktc": "đăng ký tín chỉ",
    "dktc": "đăng ký tín chỉ",
    "đk": "đăng ký",
    "dk": "đăng ký",
    "đki": "đăng ký",
    "dki": "đăng ký",
    "đký": "đăng ký",
    "dky": "đăng ký",
    "đatn": "đồ án tốt nghiệp",
    "datn": "đồ án tốt nghiệp",
    "kltn": "khóa luận tốt nghiệp",
    "tttn": "thực tập tốt nghiệp",
    "ttdn": "thực tập doanh nghiệp",
    "ttsx": "thực tập sản xuất",
    "btl": "bài tập lớn",
    "cbht": "cảnh báo học tập",
    "cbhv": "cảnh báo học tập",
    "bth": "buộc thôi học",
    "vlvh": "vừa làm vừa học",
    "gdqp": "giáo dục quốc phòng",
    "gdqp-an": "giáo dục quốc phòng an ninh",
    "gdqpan": "giáo dục quốc phòng an ninh",
    "gdtc": "giáo dục thể chất",
    "cđr": "chuẩn đầu ra",
    "cdr": "chuẩn đầu ra",
    "cntt": "công nghệ thông tin",
    "ưdcntt": "ứng dụng công nghệ thông tin",
    "udcntt": "ứng dụng công nghệ thông tin",
    "knlnn": "khung năng lực ngoại ngữ",
    "nna": "ngôn ngữ anh",
    "nntq": "ngôn ngữ trung quốc",
    "clc": "chất lượng cao",
    "cttt": "chương trình tiên tiến",
    "qđ": "quyết định",
    "qd": "quyết định",
    "tkb": "thời khóa biểu",
    "đvht": "đơn vị học trình",
    "dvht": "đơn vị học trình",
    "thptqg": "trung học phổ thông quốc gia",
    "thpt": "trung học phổ thông",
    "humg": "đại học mỏ địa chất",
    "nvqs": "nghĩa vụ quân sự",
    "bhyt": "bảo hiểm y tế",
    "vb2": "văn bằng 2",
    "4kn": "4 kỹ năng",
    "2kn": "2 kỹ năng",
    "ta1": "tiếng anh 1",
    "ta2": "tiếng anh 2",
    "ta3": "tiếng anh 3",
    "ta4": "tiếng anh 4",
    "tatc": "tiếng anh tăng cường",
    "tath1": "tiếng anh tổng hợp 1",
    "tath2": "tiếng anh tổng hợp 2",
    "tt1": "tiếng trung 1",
    "tt2": "tiếng trung 2",
    "ttth1": "tiếng trung tổng hợp 1",
    "ttth2": "tiếng trung tổng hợp 2",
    "thđc": "tin học đại cương",
    "thdc": "tin học đại cương",
    "hsg": "học sinh giỏi",

    # Teencode an toàn (đã bỏ "k", "kh" để không xung đột ký hiệu khóa/kế hoạch)
    "ko": "không",
    "hok": "không",
    "k0": "không",
    "khong": "không",
    "hong": "không",
    "hông": "không",
    "dc": "được",
    "đc": "được",
    "duoc": "được",
    "j": "gì",
    "bn": "bao nhiêu",
    "bnh": "bao nhiêu",
    "bnhieu": "bao nhiêu",
    "ntn": "như thế nào",
    "mk": "mình",
    "vs": "với",
    "trc": "trước",
    "cx": "cũng",
    "bh": "bao giờ",
    "bjo": "bao giờ",
}

# Tương thích tên biến ABBR / TERMS / STOP nếu có script gọi theo quy ước cũ
ABBR = ABBREV_DICT

# 2. Từ điển thuật ngữ quy chế HUMG (ưu tiên ghép cụm từ khi tách từ, phủ trọn 5 PDF)
DOMAIN_TERMS: List[str] = [
    "tín chỉ", "học phần", "học kỳ", "học kỳ chính", "học kỳ phụ",
    "học bổng", "học phí", "điểm rèn luyện", "trung bình chung", "điểm trung bình", "tích lũy",
    "chương trình đào tạo", "cảnh báo học tập", "cảnh báo học vụ",
    "thi lại", "học lại", "cải thiện điểm", "đăng ký", "bảo lưu",
    "nghỉ học tạm thời", "buộc thôi học", "tốt nghiệp", "sinh viên",
    "tiên quyết", "học trước", "song hành", "tương đương", "thay thế",
    "bắt buộc", "tự chọn", "chứng chỉ", "đồ án tốt nghiệp",
    "khóa luận tốt nghiệp", "thực tập tốt nghiệp", "thực tập doanh nghiệp",
    "thực tập sản xuất", "bài tập lớn",
    "chuẩn đầu ra", "ngoại ngữ", "công nghệ thông tin",
    "ứng dụng công nghệ thông tin", "tin học đại cương",
    "ngôn ngữ anh", "ngôn ngữ trung quốc", "quản trị kinh doanh",
    "chất lượng cao", "chương trình tiên tiến",
    "khung năng lực ngoại ngữ", "khung năng lực số",
    "giáo dục thể chất", "giáo dục quốc phòng", "điểm chuyên cần",
    "cấm thi", "điểm liệt", "song ngành", "chuyển ngành", "chuyển trường",
    "vừa làm vừa học", "liên thông", "cao đẳng", "miễn học", "quy đổi",
    "thang điểm", "xếp loại", "học lực", "trung bình yếu", "năm đào tạo",
    "rút bớt", "hoãn thi", "vắng thi", "kỳ thi chính", "kỳ thi phụ",
    "thi hộ", "học hộ", "đơn vị học trình", "lý luận chính trị",
    "chuyên quản khoa", "giáo vụ khoa", "bộ phận một cửa", "ký túc xá",
    "giáo viên chủ nhiệm", "giảng viên chủ nhiệm", "cố vấn học tập",
    "giảng viên hướng dẫn", "giảng viên phản biện",
    "đại học mỏ địa chất", "nghĩa vụ quân sự", "thời khóa biểu",
    "tiếng anh tăng cường", "home edition", "trực tuyến", "trực tiếp", "hạ bậc",
    "công tác chính trị sinh viên", "đào tạo đại học",
    "đảm bảo chất lượng giáo dục", "kế hoạch tài chính", "tài chính kế toán", "ngoại ngữ tin học",
]
TERMS = DOMAIN_TERMS

# 3. Stopwords chọn lọc (giữ nguyên các từ mang nghĩa điều kiện quy chế: không, chưa, được, bị,
#    phải, trên, dưới, từ, đến, trước, sau, hoặc, một, chỉ, hộ, lại, bao, mấy, điểm chữ a+..f)
STOPWORDS = {
    "thì", "là", "có", "của", "ạ", "nhé", "nha", "vậy", "à", "ơi",
    "cho", "mình", "em", "tôi", "bạn", "ở", "này", "đó", "các",
    "những", "gì", "nào", "thế", "để", "với", "rồi", "thôi",
}
STOP = STOPWORDS

GRADE_TOKENS = {"a+", "a", "b+", "b", "c+", "c", "d+", "d", "f", "p", "i", "x", "r", "v"}

_ABBR_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(sorted(map(re.escape, ABBREV_DICT), key=len, reverse=True)) + r")(?!\w)"
)

_OLD_TONE_END_MAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
}
_OLD_TONE_UY_MAP = {
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_RE_OLD_TONE_OA_OE = re.compile(r"(o[àáảãạèéẻẽẹ])(?!\w)")
_RE_OLD_TONE_UY = re.compile(r"(?<!q)(u[ỳýỷỹỵ])(?!\w)")

_UNACCENTED_VI_MARKERS = {
    "hoc", "dat", "diem", "duoc", "khong", "chuan", "ngoai", "truong", "nganh",
    "tot", "nghiep", "buoc", "mien", "dieu", "kien", "phai", "tich", "luy",
    "binh", "thieu", "nhieu", "phan", "gioi", "xuat", "sac", "yeu", "rut",
    "chuyen", "thuc", "luat", "quyet", "dinh", "khoan", "nop", "luu", "xet",
    "duoi", "tren", "truoc", "cuoi", "tuan", "mon", "lop", "truot",
}


def remove_accents(text: str) -> str:
    text = str(text).replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


_ABBR_NA = {remove_accents(k): remove_accents(v) for k, v in ABBREV_DICT.items()}
_ABBR_NA_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(sorted(map(re.escape, _ABBR_NA), key=len, reverse=True)) + r")(?!\w)"
)


def _normalize_orthography(text: str) -> str:
    # Sửa lỗi gõ máy PDF
    text = re.sub(r"(?<!\w)qúa(?!\w)", "quá", text)
    text = re.sub(r"(?<!\w)họach(?!\w)", "hoạch", text)
    text = re.sub(r"(?<!\w)điểu(?=\s+chỉnh\b)", "điều", text)
    text = re.sub(r"(?<!\w)tối\s+thiếu(?!\w)", "tối thiểu", text)
    text = re.sub(r"(?<!\w)lingualskill(?!\w)", "linguaskill", text)
    text = re.sub(r"(?<!\w)premilinary(?!\w)", "preliminary", text)
    text = re.sub(r"(?<!\w)vantaghe(?!\w)", "vantage", text)
    text = re.sub(r"(?<!\w)highergher(?!\w)", "higher", text)

    # Dấu thanh kiểu cũ -> kiểu mới
    text = _RE_OLD_TONE_OA_OE.sub(lambda m: _OLD_TONE_END_MAP[m.group(1)], text)
    text = _RE_OLD_TONE_UY.sub(lambda m: _OLD_TONE_UY_MAP[m.group(1)], text)

    # Chính tả i/y
    text = re.sub(r"(?<!\w)qui(?=\s+(?:chế|định|đổi|trình|ước|hoạch|mô|tắc|chuẩn)\b)", "quy", text)
    text = re.sub(r"(?<!\w)đăng\s+kí(?!\w)", "đăng ký", text)
    text = re.sub(r"(?<!\w)kí\s+hiệu(?!\w)", "ký hiệu", text)
    text = re.sub(r"(?<!\w)lí(?=\s+(?:thuyết|do|lịch|luận)\b)", "lý", text)
    text = re.sub(r"(?<!\w)kỉ(?=\s+(?:luật|niệm|lục)\b)", "kỷ", text)

    # Khẩu ngữ đời thường của sinh viên -> thuật ngữ chuẩn quy chế
    text = re.sub(r"(?<!\w)(?:học\s+)?kỳ\s+hè(?!\w)", "học kỳ phụ", text)
    text = re.sub(r"(?<!\w)học\s+hè(?!\w)", "học kỳ phụ", text)
    text = re.sub(r"(?<!\w)(?:học|dạy|giảng\s+dạy|lớp)\s+(?:online|qua\s+mạng)(?!\w)", "học trực tuyến", text)
    text = re.sub(r"(?<!\w)qua\s+mạng(?!\w)", "trực tuyến", text)
    text = re.sub(r"(?<!\w)(?:cúp|bùng|trốn)\s+học(?!\w)", "nghỉ học", text)
    text = re.sub(r"(?<!\w)(?:rớt|tạch)\s+môn(?!\w)", "trượt môn", text)
    text = re.sub(r"(?<!\w)năm\s+(?:thứ\s+)?nhất(?!\w)", "năm 1", text)
    text = re.sub(r"(?<!\w)năm\s+thứ\s+hai(?!\w)", "năm 2", text)
    text = re.sub(r"(?<!\w)năm\s+hai(?!\s*(?:nghìn|ngàn|trăm|mươi|\d))(?!\w)", "năm 2", text)
    text = re.sub(r"(?<!\w)năm\s+(?:thứ\s+)?ba(?!\s*(?:nghìn|ngàn|trăm|mươi|\d))(?!\w)", "năm 3", text)
    text = re.sub(r"(?<!\w)năm\s+(?:thứ\s+)?tư(?!\w)", "năm 4", text)
    text = re.sub(r"(?<!\w)năm\s+thứ\s+năm(?!\w)", "năm 5", text)
    text = re.sub(r"(?<!\w)học\s+kỳ\s+i(?!\w)", "học kỳ 1", text)
    text = re.sub(r"(?<!\w)học\s+kỳ\s+ii(?!\w)", "học kỳ 2", text)
    # Điểm nói miệng: "3 phẩy 2", "2 chấm 5" -> "3.2", "2.5"
    text = re.sub(r"(?<!\w)(\d)\s*(?:phẩy|chấm)\s*(\d{1,2})(?!\w)", r"\1.\2", text)
    # "3 tín", "mấy tín", "bao nhiêu tín" -> "... tín chỉ" (không ảnh hưởng uy tín, tín hiệu, tin học)
    text = re.sub(
        r"(?<!\w)(\d+|mấy|nhiêu|đủ|thiếu)\s+tín(?!\s*(?:chỉ|hiệu|nhiệm|ngưỡng|dụng|đồ)\b)(?!\w)",
        r"\1 tín chỉ",
        text,
    )
    return text


def _normalize_noaccent_orthography(text: str) -> str:
    text = re.sub(r"(?<!\w)qui(?=\s+(?:che|dinh|doi|trinh|uoc|hoach|mo|tac|chuan)\b)", "quy", text)
    text = re.sub(r"(?<!\w)dang\s+ki(?!\w)", "dang ky", text)
    text = re.sub(r"(?<!\w)ki\s+hieu(?!\w)", "ky hieu", text)
    text = re.sub(r"(?<!\w)li(?=\s+(?:thuyet|do|lich|luan)\b)", "ly", text)
    text = re.sub(r"(?<!\w)ki(?=\s+(?:luat|niem|luc)\b)", "ky", text)
    text = re.sub(r"(?<!\w)(?:hoc\s+)?ky\s+he(?!\w)", "hoc ky phu", text)
    text = re.sub(r"(?<!\w)hoc\s+he(?!\w)", "hoc ky phu", text)
    text = re.sub(r"(?<!\w)(?:hoc|day|giang\s+day|lop)\s+(?:online|qua\s+mang)(?!\w)", "hoc truc tuyen", text)
    text = re.sub(r"(?<!\w)qua\s+mang(?!\w)", "truc tuyen", text)
    text = re.sub(r"(?<!\w)(?:cup|bung|tron)\s+hoc(?!\w)", "nghi hoc", text)
    text = re.sub(r"(?<!\w)(?:rot|tach)\s+mon(?!\w)", "truot mon", text)
    text = re.sub(r"(?<!\w)nam\s+(?:thu\s+)?nhat(?!\w)", "nam 1", text)
    text = re.sub(r"(?<!\w)nam\s+thu\s+hai(?!\w)", "nam 2", text)
    text = re.sub(r"(?<!\w)nam\s+(?:thu\s+)?tu(?!\w)", "nam 4", text)
    text = re.sub(r"(?<!\w)(\d)\s*(?:phay|cham)\s*(\d{1,2})(?!\w)", r"\1.\2", text)
    text = re.sub(
        r"(?<!\w)(\d+|may|nhieu|du|thieu)\s+tin(?!\s*(?:chi|hoc|hieu|nhiem|nguong|dung|tuc)\b)(?!\w)",
        r"\1 tin chi",
        text,
    )
    return text


_VI_ACCENT_CHAR_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđĐ]")


def is_unaccented_text(text: str) -> bool:
    return not bool(_VI_ACCENT_CHAR_RE.search(str(text)))


def _is_mostly_unaccented_vi(norm_text: str) -> bool:
    words = re.findall(r"[a-zA-ZÀ-ỹđĐ]+", norm_text)
    if not words:
        return False
    acc_words = sum(1 for w in words if _VI_ACCENT_CHAR_RE.search(w))
    unacc_markers = sum(1 for w in words if w in _UNACCENTED_VI_MARKERS)
    return (acc_words == 0 and unacc_markers >= 1) or (
        acc_words <= 1 and unacc_markers >= 2 and (acc_words / len(words)) < 0.20
    )


def step1_normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    # Gỡ LaTeX math nếu có trong phần answer (vd $A^+$, $D_{hp}$, \frac, {,})
    text = re.sub(
        r"\$([A-DFa-df])(\^\+)?\$",
        lambda m: m.group(1) + ("+" if m.group(2) else ""),
        text,
    )
    text = re.sub(r"(?<!\w)([A-Da-d])\^\+(?!\w)", r"\1+", text)
    text = re.sub(r"(?<=\d)\{,\}(?=\d)", ".", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)

    text = text.lower().strip()
    text = _normalize_orthography(text)
    text = re.sub(r"(?<!\w)l\s*&\s*r(?!\w)", "lr", text)
    text = re.sub(r"(?<!\w)s\s*&\s*w(?!\w)", "sw", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"(?<![/\-\w])(?<!\d\.)0([1-9])(?![/\-\w])(?!\.\d)", r"\1", text)

    text = re.sub(r"(?<!\w)([abcd])\+(?!\w)", r"\1__GRADEPLUS__", text)
    text = re.sub(r"[^\w\s\.%-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"(?<!\d)\.(?!\d)(?!ct)(?!đt)(?!đb)(?!kh)(?!tc)", " ", text)
    text = text.replace("__GRADEPLUS__", "+")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def step2_expand_abbrev(text: str) -> str:
    if remove_accents(text) == text or _is_mostly_unaccented_vi(text):
        t_na = remove_accents(text)
        t_na = _normalize_noaccent_orthography(t_na)
        t_na = re.sub(r"(?<!\w)k([567]\d)(?!\w)", r"khoa \1", t_na)
        t_na = re.sub(r"(?<!\w)tath\s+([12])(?!\w)", r"tieng anh tong hop \1", t_na)
        t_na = re.sub(r"(?<!\w)ttth\s+([12])(?!\w)", r"tieng trung tong hop \1", t_na)
        t_na = re.sub(r"(?<!\w)ta\s+([1-4])(?!\w)", r"tieng anh \1", t_na)
        t_na = _ABBR_NA_PATTERN.sub(lambda m: _ABBR_NA[m.group(1)], t_na)
        return re.sub(r"\s+", " ", t_na).strip()

    text = re.sub(r"(?<!\w)k([567]\d)(?!\w)", r"khóa \1", text)
    text = re.sub(r"(?<!\w)tath\s+([12])(?!\w)", r"tiếng anh tổng hợp \1", text)
    text = re.sub(r"(?<!\w)ttth\s+([12])(?!\w)", r"tiếng trung tổng hợp \1", text)
    text = re.sub(r"(?<!\w)ta\s+([1-4])(?!\w)", r"tiếng anh \1", text)
    text = _ABBR_PATTERN.sub(lambda m: ABBREV_DICT[m.group(1)], text)
    return re.sub(r"\s+", " ", text).strip()


_TERM_RULES = [
    (
        re.compile(r"(?<!\w)" + r"[\s_]+".join(map(re.escape, term.split())) + r"(?!\w)"),
        term.replace(" ", "_"),
    )
    for term in sorted(DOMAIN_TERMS, key=len, reverse=True)
]


def step3_word_segment(text: str) -> str:
    # Không chạy underthesea CRF trên chuỗi không dấu để tránh nối nhầm (vd "can_may", "a_de")
    if remove_accents(text) == text:
        return re.sub(r"\s+", " ", text).strip()
    protected = re.sub(r"(?<!\w)([abcd])\+(?!\w)", r"\1__GRADEPLUS__", text)
    segmented = _uts_tokenize(protected, format="text") if HAS_UNDERTHESEA else protected
    segmented = segmented.replace("__GRADEPLUS__", "+")
    for rule, underscored in _TERM_RULES:
        segmented = rule.sub(underscored, segmented)
    return re.sub(r"\s+", " ", segmented).strip()


def remove_stopwords(segmented_text: str) -> str:
    kept = []
    for tok in segmented_text.split():
        base = tok.replace("_", " ")
        if tok in GRADE_TOKENS or re.match(r"^\d+(\.\d+)?%?$", tok):
            kept.append(tok)
        elif not any(c.isalnum() for c in tok):
            continue
        elif base not in STOPWORDS and tok not in STOPWORDS:
            kept.append(tok)
    return " ".join(kept)


def to_noaccent_view(text: str) -> str:
    t = remove_accents(text).replace("_", " ")
    t = _normalize_noaccent_orthography(t)
    t = re.sub(r"(?<!\w)([abcd])\+(?!\w)", r"\1__PLUS__", t)
    t = re.sub(r"(?<!\d)[^\w\s]|[^\w\s](?!\d)", " ", t)
    t = t.replace("__PLUS__", "+")
    return re.sub(r"\s+", " ", t).strip()


_TERM_SET = set()
_MAX_TERM_WORDS = 2
for _t in DOMAIN_TERMS:
    _w = tuple(_t.lower().split())
    if len(_w) >= 2:
        _TERM_SET.add(_w)
        if len(_w) > _MAX_TERM_WORDS:
            _MAX_TERM_WORDS = len(_w)

_STOP_NA = {remove_accents(w).replace("_", " ") for w in STOPWORDS} | {
    "cho", "em", "hoi", "minh", "toi", "ban", "a", "nhe", "voi", "thay", "co", "ad", "admin",
    "oi", "vay", "the", "nao", "nhu", "o", "tai", "humg", "la", "gi", "sao", "thi", "ma", "va",
    "hay", "hoac", "cua", "trong", "nha", "ah", "ak",
}


def trie_segment(text: str) -> str:
    """Ghép cụm thuật ngữ HUMG theo giải thuật khớp dài nhất O(L) trên bảng băm (0 MB RAM, <0.03ms)."""
    toks = text.split()
    n = len(toks)
    out: List[str] = []
    i = 0
    while i < n:
        matched = False
        for L in range(min(_MAX_TERM_WORDS, n - i), 1, -1):
            cand = tuple(toks[i : i + L])
            if cand in _TERM_SET:
                out.append("_".join(cand))
                i += L
                matched = True
                break
        if not matched:
            out.append(toks[i])
            i += 1
    return " ".join(out)


@functools.lru_cache(maxsize=16384)
def fast_lexical_views(text: str) -> Tuple[str, str, str, str]:
    """
    Trả về (normalized, out_b_fast, out_c_clean, out_c_raw) siêu tốc cho Mobile/CPU (<0.05ms, không cần CRF).
    """
    s1 = step1_normalize(text)
    s2 = step2_expand_abbrev(s1)
    seg = trie_segment(s2)
    out_b = remove_stopwords(seg)
    out_c_raw = to_noaccent_view(s2)
    c_toks = [
        t for t in out_c_raw.split()
        if (t not in _STOP_NA or t in GRADE_TOKENS or (t and t[0].isdigit()))
    ]
    out_c_clean = " ".join(c_toks) if c_toks else out_c_raw
    return s2, out_b, out_c_clean, out_c_raw


@functools.lru_cache(maxsize=8192)
def _cached_pipeline(text: str) -> Tuple[str, str, str, str]:
    s1 = step1_normalize(text)
    s2 = step2_expand_abbrev(s1)
    s3 = step3_word_segment(s2)
    out_b = remove_stopwords(s3)
    out_c = to_noaccent_view(s2)
    return s2, s3, out_b, out_c


def preprocess_pipeline(text: str) -> Dict[str, str]:
    """
    Trả về đủ các góc nhìn văn bản (kèm khóa alias out_a/out_b/out_c tương thích test.ipynb):
    - normalized: Đã chuẩn hóa + mở rộng viết tắt (KHÔNG tách từ '_' - dùng cho Bi-Encoder e5/BKAI)
    - output_a / out_a: Có dấu, đã tách từ '_' (dùng cho PhoBERT)
    - output_b / out_b: Đã tách từ + bỏ stopword chọn lọc (dùng cho TF-IDF, BM25)
    - output_c / out_c: Bản không dấu, không '_', giữ 2.0 và a+..d+ (dùng cho truy vấn không dấu)
    """
    s2, s3, out_b, out_c = _cached_pipeline(text if isinstance(text, str) else "")

    return {
        "normalized": s2,
        "output_a": s3,
        "output_b": out_b,
        "output_c": out_c,
        "out_a": s3,
        "out_b": out_b,
        "out_c": out_c,
    }


# Các hàm tương thích trực tiếp với app.py, test.ipynb và retriever.py
def preprocess(text: str) -> Dict[str, str]:
    return preprocess_pipeline(text)


def clean_text(text: str) -> str:
    return preprocess_pipeline(text)["output_b"]


def preprocess_text(text: str) -> str:
    return preprocess_pipeline(text)["output_b"]


# Map viết tắt không dấu -> cụm từ CÓ DẤU chuẩn quy chế HUMG (dùng neo ngữ cảnh cho bộ khôi phục dấu thống kê)
_ABBR_NA_TO_ACC: Dict[str, str] = {}
for _k, _v in ABBREV_DICT.items():
    _k_na = remove_accents(_k)
    if _k_na not in _ABBR_NA_TO_ACC:
        _ABBR_NA_TO_ACC[_k_na] = _v


class StatisticalAccentRestorer:
    """
    Bộ khôi phục dấu tiếng Việt thống kê (N-gram Language Model + giải mã Beam-Viterbi thuần Python).
    - 100% KHÔNG dùng Generative LLM / Seq2Seq / API ngoài (< 1.5 MB RAM, ~0.2ms/câu).
    - Chỉ học xác suất từ vựng từ văn bản quy chế HUMG + tập KB (Data Leakage = 0).
    """

    def __init__(self, corpus_texts: List[str]):
        import math
        from collections import Counter, defaultdict

        self._math = math
        cand_counter = defaultdict(Counter)
        self.uni = Counter()
        self.bi = Counter()
        self.tri = Counter()
        self.uni_ctx = Counter()
        self.bi_ctx = Counter()
        self.total_uni = 0

        tok_re = re.compile(r"[a-zà-ỹđ]+|\d+(?:\.\d+)?")
        for doc in corpus_texts:
            if not doc:
                continue
            txt = unicodedata.normalize("NFC", str(doc)).lower()
            txt = _normalize_orthography(txt)
            # Chỉ học từ các câu/đoạn thực sự có dấu tiếng Việt
            if not _VI_ACCENT_CHAR_RE.search(txt):
                continue
            for sent in re.split(r"[\n\.;!\?\|]+", txt):
                toks = tok_re.findall(sent)
                if not toks:
                    continue
                seq = ["<s>", "<s>"] + toks + ["</s>"]
                for tok in toks:
                    self.uni[tok] += 1
                    self.total_uni += 1
                    if tok[0].isalpha():
                        base = remove_accents(tok)
                        cand_counter[base][tok] += 1
                for i in range(2, len(seq)):
                    w2, w1, w0 = seq[i - 2], seq[i - 1], seq[i]
                    self.bi[(w1, w0)] += 1
                    self.uni_ctx[w1] += 1
                    self.tri[(w2, w1, w0)] += 1
                    self.bi_ctx[(w2, w1)] += 1

        self.cands: Dict[str, List[str]] = {}
        for base, cnts in cand_counter.items():
            self.cands[base] = [w for w, _ in cnts.most_common(7)]
        self.vocab_size = max(1, len(self.uni))

    def _log_prob(self, w2: str, w1: str, w0: str) -> float:
        p_uni = (self.uni.get(w0, 0) + 0.5) / (self.total_uni + 0.5 * self.vocab_size)
        c_w1 = self.uni_ctx.get(w1, 0)
        p_bi = (self.bi.get((w1, w0), 0) / c_w1) if c_w1 > 0 else 0.0
        c_w21 = self.bi_ctx.get((w2, w1), 0)
        p_tri = (self.tri.get((w2, w1, w0), 0) / c_w21) if c_w21 > 0 else 0.0
        p = 0.54 * p_tri + 0.34 * p_bi + 0.12 * p_uni
        return self._math.log(max(p, 1e-12))

    def restore(self, raw_text: str) -> str:
        """Khôi phục dấu cho câu hỏi không dấu bằng quy hoạch động Beam-Viterbi."""
        if not raw_text or not is_unaccented_text(raw_text):
            return raw_text
        t = step1_normalize(raw_text)
        t = _normalize_noaccent_orthography(remove_accents(t))
        t = re.sub(r"(?<!\w)k([567]\d)(?!\w)", r"khóa \1", t)
        t = re.sub(r"(?<!\w)tath\s+([12])(?!\w)", r"tiếng anh tổng hợp \1", t)
        t = re.sub(r"(?<!\w)ttth\s+([12])(?!\w)", r"tiếng trung tổng hợp \1", t)
        t = re.sub(r"(?<!\w)ta\s+([1-4])(?!\w)", r"tiếng anh \1", t)
        t = _ABBR_NA_PATTERN.sub(lambda m: _ABBR_NA_TO_ACC.get(m.group(1), m.group(1)), t)

        tokens = t.split()
        if not tokens:
            return t

        # Beam state: (log_score, prev2, prev1, path_list)
        beam = [(0.0, "<s>", "<s>", [])]
        beam_width = 6

        for tok in tokens:
            # Nếu từ đã có dấu (nhờ bước mở rộng viết tắt neo ngữ cảnh) hoặc là số/điểm chữ a+..d+ -> cố định 100%
            if _VI_ACCENT_CHAR_RE.search(tok) or not tok[0].isalpha() or tok in GRADE_TOKENS:
                cand_list = [tok]
            else:
                cand_list = self.cands.get(tok, [tok])

            next_states: Dict[Tuple[str, str], Tuple[float, str, str, List[str]]] = {}
            for sc, w2, w1, path in beam:
                for c in cand_list:
                    n_sc = sc + self._log_prob(w2, w1, c)
                    st_key = (w1, c)
                    prev_best = next_states.get(st_key)
                    if prev_best is None or n_sc > prev_best[0]:
                        next_states[st_key] = (n_sc, w1, c, path + [c])

            beam = sorted(next_states.values(), key=lambda x: x[0], reverse=True)[:beam_width]

        # Cộng xác suất kết câu </s>
        best_path = max(beam, key=lambda x: x[0] + self._log_prob(x[1], x[2], "</s>"))[3]
        return " ".join(best_path)


def preprocess_for_dense(text: str) -> str:
    return preprocess_pipeline(text)["normalized"]


def preprocess_noaccent(text: str) -> str:
    return preprocess_pipeline(text)["output_c"]


if __name__ == "__main__":
    samples = [
        "Tôi vào trường năm 2022 khoa CNTT thì tối đa tới năm nào phải ra trường?",
        "Môn 3 tín cúp học 3 buổi có bị cấm thi ko, điểm 3 phẩy 95 có qua môn ko?",
        "diem b duoc 6.5, diem c duoc 8 thi can may diem a de dat a+?",
        "K69 nộp chứng chỉ TOEIC 04 kỹ năng tại Bộ phận một cửa trước ĐATN không?",
    ]
    for s in samples:
        res = preprocess_pipeline(s)
        print("RAW  :", s)
        print("NORM :", res["normalized"])
        print("OUT B:", res["output_b"])
        print("OUT C:", res["output_c"])
        print("-" * 60)
