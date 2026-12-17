# -*- coding: utf-8 -*-
"""
Bộ truy xuất FAQ Quy chế Đào tạo HUMG — 100% Offline, Không LLM, Không Cloud API.
==================================================================================
Hỗ trợ 3 tầng truy xuất cục bộ (tự động thích ứng Laptop GPU 4GB VRAM & CPU/Mobile):
1. Fielded Multi-View + Cholesky Sparse Ridge (~15 MB RAM, ~2.5 ms/truy vấn, 0 MB nơ-ron).
2. Hybrid V3 (BKAI-KB Max-Sim + Dual-BM25 + Fielded Sparse Ridge) chạy offline trên CUDA/CPU.
3. Hybrid V3 + Cross-Encoder BAAI/bge-reranker-v2-m3 (FP16 trên CUDA, an toàn cho 4GB VRAM).

Tích hợp sẵn:
- StatisticalAccentRestorer (N-gram Beam-Viterbi thuần Python <1.5 MB, ~0.2 ms/câu, Data Leakage = 0).
- Chốt chặn từ chối thẳng câu hỏi ngoài phạm vi Quy chế đào tạo (Hard OOS Gate + Ngưỡng BKAI Cosine).
"""

import glob
import json
import os
import re
import time
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from scipy.linalg import solve as scipy_solve
from scipy.sparse import csr_matrix, hstack, vstack as sp_vstack
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize

import preprocess as pp

try:
    from rank_bm25 import BM25Okapi as _BM25Okapi
except ImportError:
    _BM25Okapi = None

try:
    from rule_engine import (
        resolve_academic_query as _resolve_rule,
        is_explicit_out_of_scope as _is_explicit_oos,
        has_academic_anchor as _has_academic_anchor,
        OOS_REJECTION_MESSAGE,
    )
except ImportError:
    _resolve_rule = None
    _is_explicit_oos = lambda q: False
    _has_academic_anchor = lambda q: True
    OOS_REJECTION_MESSAGE = (
        "Xin chào! Mình là Chatbot chuyên hỗ trợ sinh viên trong mảng Quy chế đào tạo của Trường Đại học Mỏ - Địa chất (HUMG). "
        "Câu hỏi của bạn nằm ngoài phạm vi Quy chế đào tạo nên mình xin phép không trả lời nhé!"
    )


def _minmax(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-9:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


_HIST_388_QUERY_RE = re.compile(
    r"(?<!\w)(?:388|2013|don\s+vi\s+hoc\s+trinh|dvht|nien\s+giam|chuyen\s+quan|cao\s+dang)(?!\w)"
)


class SparseBM25:
    """Okapi BM25 vector hóa trên ma trận thưa CSR float32 (0 phụ thuộc ngoài, ~0.1ms/truy vấn)."""

    def __init__(self, docs: List[str], k1: float = 1.45, b: float = 0.70):
        self.k1 = k1
        self.b = b
        self.cv = CountVectorizer(token_pattern=r"(?u)\b\w[\w\+\.]*\b")
        tf = self.cv.fit_transform(docs).astype(np.float32)
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(dl.mean()) if dl.size > 0 and dl.mean() > 0 else 1.0
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

        tf_coo = tf.tocoo()
        denom = tf_coo.data + k1 * (1.0 - b + b * (dl[tf_coo.row] / avgdl))
        weights = (tf_coo.data * (k1 + 1.0) / np.maximum(denom, 1e-9)) * self.idf[tf_coo.col]
        self.doc_matrix = csr_matrix((weights, (tf_coo.row, tf_coo.col)), shape=tf.shape, dtype=np.float32)

    def get_scores(self, query: str) -> np.ndarray:
        if not query:
            return np.zeros(self.doc_matrix.shape[0], dtype=np.float32)
        q_vec = (self.cv.transform([query]) > 0).astype(np.float32)
        return np.asarray(self.doc_matrix.dot(q_vec.T).toarray()).ravel()


def load_faqs(json_path: str = "faq_humg_full.json") -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["faqs"] if isinstance(data, dict) and "faqs" in data else data


_KEEP_UPPER_ACRONYMS = {
    "HUMG", "CNTT", "ĐATN", "KLTN", "TTTN", "TTDN", "GDTC", "GDQP", "AN",
    "IELTS", "TOEIC", "VSTEP", "TOEFL", "APTIS", "HSK", "MOS", "IC3", "ICDL",
    "GPA", "TBC", "TC", "CTĐT", "ĐVHT", "QĐ", "MĐC", "CĐR", "VLVH", "CLC",
    "CTTT", "NNA", "QTKD", "THPT", "BGDĐT", "GD", "ĐT", "SV", "HK1", "HK2",
    "TA1", "TA2", "TA3", "TA4", "TATH", "K65", "K66", "K67", "K68", "K69", "K70", "K71",
    "A", "B", "C", "D", "F", "H", "V", "I",
}


def _soften_allcaps_verdict(text: str) -> str:
    """Chuyển các câu mở đầu IN HOA GẮT (**KHÔNG ĐƯỢC...!**) thành giọng tự nhiên, nhẹ nhàng."""
    def _repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        plain = re.sub(r"`[^`]*`", "", inner)
        letters = [ch for ch in plain if ch.isalpha()]
        if len(letters) < 6:
            return m.group(0)
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        if upper_ratio < 0.78:
            return m.group(0)

        # Tách giữ nguyên các đoạn trong dấu `...`
        parts = re.split(r"(`[^`]+`)", inner)
        out_parts: List[str] = []
        first_word_done = False
        for pt in parts:
            if pt.startswith("`") and pt.endswith("`"):
                out_parts.append(pt)
                first_word_done = True
                continue
            words = pt.split(" ")
            new_words = []
            for w in words:
                if not w:
                    new_words.append(w)
                    continue
                core = re.sub(r"^[^\w]+|[^\w]+$", "", w)
                if core in _KEEP_UPPER_ACRONYMS or re.match(r"^[ABCD]\+$", core):
                    new_words.append(w)
                    first_word_done = True
                else:
                    lw = w.lower()
                    if not first_word_done and any(c.isalpha() for c in lw):
                        lw = lw[0].upper() + lw[1:]
                        first_word_done = True
                    new_words.append(lw)
            out_parts.append(" ".join(new_words))

        res = "".join(out_parts)
        res = re.sub(r"^Tuyệt đối không\b", "Không", res)
        res = re.sub(r"!+$", ".", res)
        return f"**{res}**"

    return re.sub(r"^\*\*([^*\n]{6,110})\*\*", _repl, text)


def polish_faq_tone(text: str) -> str:
    """Vuốt gọn câu chữ quy chế để đọc tự nhiên như trợ lý chat, bớt chất văn bản hành chính."""
    if not text:
        return ""
    s = text.strip()
    s = _soften_allcaps_verdict(s)

    # Rút gọn tên gọi văn bản dài dòng lặp đi lặp lại trong câu
    s = re.sub(
        r"(?:Chương\s+[IVX]+\s+)?(?:Quy chế đào tạo|Quy định(?: đào tạo)?)\s*(?:ban hành kèm theo\s*)?\(?(?:Quyết định(?: số)?|QĐ)\s*(\d+)/QĐ-MĐC(?:\s*ngày\s*\d{1,2}/\d{1,2}/(20\d{2}))?\)?",
        lambda m: f"QĐ {m.group(1)}/{m.group(2)}" if m.group(2) else f"QĐ {m.group(1)}",
        s,
    )
    s = re.sub(
        r"(?:Quyết định(?: số)?|QĐ)\s*(\d+)/QĐ-MĐC(?:\s*(?:ngày\s*\d{1,2}/\d{1,2}/|năm\s*)(20\d{2}))?",
        lambda m: f"QĐ {m.group(1)}/{m.group(2)}" if m.group(2) else f"QĐ {m.group(1)}",
        s,
    )
    s = re.sub(r"QĐ\s*(\d+)\s+ngày\s+\d{1,2}/\d{1,2}/(20\d{2})", r"QĐ \1/\2", s)
    s = re.sub(r"Quyết định(?: số)?\s*388/2013/QĐ-ĐTĐH(?:\s*ngày\s*\d{1,2}/\d{1,2}/2013)?", "QĐ 388/2013", s)

    # Lược bỏ các ngoặc đối chiếu điều khoản cũ dài dòng gây ngắt mạch đọc
    s = re.sub(r"\s*\((?:tương ứng|cũng như|cùng|kết hợp)\s+[^)\n]{8,95}\)", "", s)

    # Bỏ câu dẫn hành chính "Căn cứ Điều ...:" đứng ngay sau câu kết luận mở đầu
    s = re.sub(r"(?<=\.\*\*)\s*(?:Căn cứ|Theo)\s+[^:\n]{8,140}:\s*", "\n\n", s)

    # Bỏ câu dẫn hành chính rỗng kiểu "Theo Điều ... quy định cụ thể như sau:" nếu ngay sau đó đã là gạch đầu dòng / mục
    s = re.sub(
        r"^(?:Theo|Căn cứ|Phần\s+\*\*Ghi chú)[^\n]{10,260}(?:như sau|sau đây):\s*\n+",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"^Theo\s+\*\*[^*\n]{4,80}\*\*(?:\s+và\s+[^:\n]{4,60})?:\s*\n+(?=[-*1-9|])",
        "",
        s,
    )

    # Biến tiêu đề '### 1. ...' trong khung chat hẹp thành dòng in đậm gọn (hoặc bỏ nếu chỉ ghi "Căn cứ quy định")
    lines_out: List[str] = []
    for line in s.splitlines():
        m_h = re.match(r"^#{1,4}\s*(?:\d+[\.\)]\s*)?(.+)$", line.strip())
        if m_h:
            h_title = m_h.group(1).strip()
            if re.match(r"^(?:Căn cứ\s+(?:pháp lý|quy định)|Nguyên tắc\s+pháp lý)", h_title, flags=re.IGNORECASE):
                continue
            h_title = re.sub(r"\s*\((?:Khoản|Điều|Điểm)[^)]*\)\s*$", "", h_title).strip()
            lines_out.append(f"**{h_title}**")
        else:
            lines_out.append(line)

    s = "\n".join(lines_out)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def compact_source_citation(source: str) -> str:
    """Rút gọn chuỗi nguồn trích dẫn dài ở chân tin nhắn cho vừa màn hình điện thoại / khung chat cạnh web."""
    if not source:
        return "Quy chế đào tạo HUMG"
    s = str(source).split("—")[0].strip()
    s = re.sub(
        r"(?:Quy chế đào tạo\s*\()?(?:Quyết định(?: số)?|QĐ)\s*(\d+)/QĐ-MĐC(?:\s*ngày\s*\d{1,2}/\d{1,2}/(20\d{2}))?\)?",
        lambda m: f"QĐ {m.group(1)}/{m.group(2)}" if m.group(2) else f"QĐ {m.group(1)}",
        s,
    )
    s = re.sub(r"Quyết định(?: số)?\s*388/2013/QĐ-ĐTĐH(?:\s*ngày\s*\d{1,2}/\d{1,2}/2013)?", "QĐ 388/2013", s)
    parts = [p.strip() for p in s.split(";") if p.strip()]
    short = " • ".join(parts[:2])
    if len(short) > 86:
        short = short[:83].rstrip(" ,;(") + "..."
    return short


def split_concise_and_detail(answer: str, max_words: int = 140) -> Tuple[str, Optional[str]]:
    """
    Tách & vuốt gọn câu trả lời FAQ thành:
    - concise: Phần trả lời trực diện, tự nhiên (~50–140 từ, không cắt ngang bảng Markdown/công thức).
    - detail: Phần diễn giải chi tiết, bảng mở rộng & đối chiếu khóa cũ (đặt trong mục 'Xem thêm').
    """
    clean = re.sub(r"^__CALC_[A-Z_]+__\s*", "", str(answer or "")).strip()
    if not clean:
        return "", None

    extra_tail = ""
    if "\n\n---\n" in clean:
        head_part, tail_part = clean.split("\n\n---\n", 1)
        if len(head_part.split()) >= 22:
            clean = head_part.strip()
            extra_tail = tail_part.strip()

    # Tách riêng dòng tiêu đề '### ...' thành block độc lập
    clean_norm = re.sub(r"\n(#{1,4}\s+[^\n]+)\n", r"\n\n\1\n\n", clean)
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", clean_norm) if b.strip()]

    # Nếu đoạn đầu chỉ là câu dẫn hành chính kết thúc bằng dấu ':' và phía sau còn nội dung thực -> bỏ đoạn dẫn rỗng
    if (
        len(raw_blocks) >= 2
        and "\n" not in raw_blocks[0]
        and re.match(r"^(?:Theo|Căn cứ|Phần\s+\*\*Ghi chú)", raw_blocks[0], flags=re.IGNORECASE)
        and raw_blocks[0].rstrip().endswith(":")
    ):
        raw_blocks = raw_blocks[1:]

    def _is_pure_heading(s: str) -> bool:
        return s.startswith("#") and ("\n" not in s)

    total_w = sum(len(b.split()) for b in raw_blocks)
    if total_w <= max_words:
        return polish_faq_tone("\n\n".join(raw_blocks)), (extra_tail or None)

    kept: List[str] = []
    rest_start = len(raw_blocks)
    acc_words = 0

    for idx, blk in enumerate(raw_blocks):
        is_heading = _is_pure_heading(blk)
        bw = len(blk.split())

        if (
            is_heading
            and acc_words >= 55
            and kept
            and not _is_pure_heading(kept[-1])
            and not kept[-1].rstrip().endswith(":")
        ):
            rest_start = idx
            break

        if acc_words >= max_words and kept and not _is_pure_heading(kept[-1]) and not kept[-1].rstrip().endswith(":"):
            rest_start = idx
            break

        kept.append(blk)
        acc_words += bw

    while len(kept) > 1 and _is_pure_heading(kept[-1]):
        rest_start -= 1
        kept.pop()

    concise = polish_faq_tone("\n\n".join(kept))
    rem_blocks = raw_blocks[rest_start:]
    rem_text = "\n\n".join(rem_blocks).strip()
    if extra_tail:
        rem_text = f"{rem_text}\n\n---\n\n{extra_tail}".strip() if rem_text else extra_tail

    return concise, (rem_text if rem_text else None)


class HUMGRetriever:
    """
    Động cơ truy xuất FAQ Quy chế HUMG 100% Offline:
    - Chế độ nhẹ CPU/Mobile (`use_dense=False`): Fielded Multi-View + Cholesky Sparse Ridge (~15 MB).
    - Chế độ Hybrid V3 (`use_dense=True`): BKAI Bi-Encoder (Max-Sim) + Dual-BM25 + Fielded Sparse Ridge.
    - Chế độ Hybrid V3 + Reranker (`use_reranker=True`): Chấm lại Top-12 bằng BAAI/bge-reranker-v2-m3 (FP16).
    """

    def __init__(
        self,
        faqs: Optional[List[Dict[str, Any]]] = None,
        faq_path: Optional[str] = None,
        kb_utterances: Optional[List[Dict[str, Any]]] = None,
        use_dense: bool = False,
        dense_model_name: str = "bkai-foundation-models/vietnamese-bi-encoder",
        use_reranker: bool = False,
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
        rerank_top_k: int = 12,
        use_accent_restorer: bool = True,
        md_corpus_dir: Optional[str] = None,
        device: Optional[str] = None,
        oos_threshold: Optional[float] = None,
        suggest_threshold: Optional[float] = None,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if faqs is None:
            faqs = load_faqs(faq_path or os.path.join(base_dir, "faq_humg_full.json"))

        self.faqs = faqs
        self.faq_ids = [item["id"] for item in faqs]
        self.faq_map = {item["id"]: item for item in faqs}
        self.id_to_idx = {fid: i for i, fid in enumerate(self.faq_ids)}
        self.n_faqs = len(faqs)
        self.rerank_top_k = rerank_top_k

        # Nhận diện các FAQ lịch sử thuần QĐ 388/2013 để bảo vệ sinh viên khóa hiện hành
        self.is_pure_388 = np.zeros(self.n_faqs, dtype=bool)
        for i, item in enumerate(faqs):
            src = str(item.get("source", ""))
            q_txt = str(item.get("question", ""))
            if ("388" in src or "388" in q_txt) and ("2346" not in src and "768" not in src and "2523" not in src):
                self.is_pure_388[i] = True

        if kb_utterances is None:
            kb_utterances = []
            for item in faqs:
                for q in [item["question"]] + list(item.get("paraphrases", [])):
                    kb_utterances.append({"faq_id": item["id"], "text": q})

        # 0. Bộ khôi phục dấu thống kê Beam-Viterbi (chỉ học từ 5 văn bản .md + câu có dấu trong KB + Answer -> 0% Leakage)
        self.restorer: Optional[pp.StatisticalAccentRestorer] = None
        if use_accent_restorer:
            search_md_dir = md_corpus_dir or os.path.dirname(base_dir)
            md_files = sorted(glob.glob(os.path.join(search_md_dir, "*.md")))
            md_texts = []
            for mp in md_files:
                try:
                    with open(mp, "r", encoding="utf-8") as mf:
                        md_texts.append(mf.read())
                except Exception:
                    pass
            acc_kb_texts = [str(r["text"]) for r in kb_utterances if not pp.is_unaccented_text(str(r["text"]))]
            ans_texts = [str(x.get("answer", "")) for x in faqs]
            self.restorer = pp.StatisticalAccentRestorer(md_texts + acc_kb_texts + ans_texts)

        self.kb_texts_raw: List[str] = []
        self.kb_norm: List[str] = []
        self.kb_seg: List[str] = []
        self.kb_out_b: List[str] = []
        self.kb_out_c: List[str] = []
        self.kb_out_craw: List[str] = []
        kb_idx_list: List[int] = []

        grouped_b: List[List[str]] = [[] for _ in range(self.n_faqs)]
        grouped_c: List[List[str]] = [[] for _ in range(self.n_faqs)]
        grouped_acc_raw: List[List[str]] = [[] for _ in range(self.n_faqs)]
        grouped_all_raw: List[List[str]] = [[] for _ in range(self.n_faqs)]

        for row in kb_utterances:
            fid = row["faq_id"]
            if fid not in self.id_to_idx:
                continue
            idx = self.id_to_idx[fid]
            txt = str(row["text"])
            work_txt = self.restorer.restore(txt) if (self.restorer and pp.is_unaccented_text(txt)) else txt
            s2, out_b, _, _ = pp.fast_lexical_views(work_txt)
            _, _, out_c, out_craw = pp.fast_lexical_views(txt)
            s3_seg = pp.trie_segment(s2)

            self.kb_texts_raw.append(txt)
            self.kb_norm.append(s2)
            self.kb_seg.append(s3_seg)
            self.kb_out_b.append(out_b)
            self.kb_out_c.append(out_c)
            self.kb_out_craw.append(out_craw)
            kb_idx_list.append(idx)

            grouped_b[idx].append(out_b)
            grouped_c[idx].append(out_c)
            grouped_all_raw[idx].append(txt)
            if not pp.is_unaccented_text(txt):
                grouped_acc_raw[idx].append(txt)

        self.kb_faq_indices = np.array(kb_idx_list, dtype=np.int32)
        self.kb_faq_counts = np.maximum(1, np.bincount(self.kb_faq_indices, minlength=self.n_faqs)).astype(np.float32)

        qdoc_b = [" ".join(grouped_b[i]) if grouped_b[i] else "" for i in range(self.n_faqs)]
        qdoc_c = [" ".join(grouped_c[i]) if grouped_c[i] else "" for i in range(self.n_faqs)]

        adoc_b, adoc_c = [], []
        rich_docs_acc, rich_docs_noacc = [], []
        self.faq_qa_docs: List[str] = []

        for i, item in enumerate(faqs):
            ans_clean = re.sub(r"^__CALC_[A-Z_]+__\s*", "", str(item.get("answer", "")))
            self.faq_qa_docs.append(f"{item.get('question', '')}\n{ans_clean[:1000]}")
            _, ab, ac, _ = pp.fast_lexical_views(f"{ans_clean} {item.get('source', '')}")
            adoc_b.append(ab)
            adoc_c.append(ac)

            acc_q_join = " ".join(grouped_acc_raw[i]) if grouped_acc_raw[i] else item.get("question", "")
            all_q_join = " ".join(grouped_all_raw[i]) if grouped_all_raw[i] else item.get("question", "")
            _, rb, _, _ = pp.fast_lexical_views(f"{acc_q_join} {ans_clean}")
            _, _, _, rc = pp.fast_lexical_views(f"{all_q_join} {ans_clean}")
            rich_docs_acc.append(rb)
            rich_docs_noacc.append(rc)

        # 1. Bộ 3 Vectorizer đa góc nhìn (Fielded Multi-View)
        tok_pat = r"(?u)\b\w[\w\+\.]*\b"
        self.vec_b = TfidfVectorizer(
            ngram_range=(1, 3), sublinear_tf=True, max_df=0.78, max_features=36000, dtype=np.float32, token_pattern=tok_pat
        )
        self.vec_c = TfidfVectorizer(
            ngram_range=(1, 3), sublinear_tf=True, max_df=0.78, max_features=36000, dtype=np.float32, token_pattern=tok_pat
        )
        self.vec_ch = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_df=0.82, max_features=40000, dtype=np.float32
        )

        self.vec_b.fit(self.kb_out_b + adoc_b)
        self.vec_c.fit(self.kb_out_c + adoc_c)
        self.vec_ch.fit(self.kb_out_craw)

        self.X_utt_b = self.vec_b.transform(self.kb_out_b)
        self.X_utt_c = self.vec_c.transform(self.kb_out_c)
        self.X_utt_ch = self.vec_ch.transform(self.kb_out_craw)

        self.X_qdoc_b = self.vec_b.transform(qdoc_b)
        self.X_qdoc_c = self.vec_c.transform(qdoc_c)
        self.X_adoc_b = self.vec_b.transform(adoc_b)
        self.X_adoc_c = self.vec_c.transform(adoc_c)

        # 2. Fielded BM25 + Rich Dual-BM25 (trên question + kb_paraphrases + answer)
        self.bm25_qb = SparseBM25(qdoc_b, k1=1.4, b=0.65)
        self.bm25_qc = SparseBM25(qdoc_c, k1=1.4, b=0.65)
        self.bm25_ac = SparseBM25(adoc_c, k1=1.5, b=0.75)

        if _BM25Okapi is not None:
            self.okapi_rich_acc = _BM25Okapi([d.split() for d in rich_docs_acc])
            self.okapi_rich_noacc = _BM25Okapi([d.split() for d in rich_docs_noacc])
        else:
            self.okapi_rich_acc = None
            self.okapi_rich_noacc = None
        self.sparse_rich_acc = SparseBM25(rich_docs_acc, k1=1.5, b=0.75)
        self.sparse_rich_noacc = SparseBM25(rich_docs_noacc, k1=1.5, b=0.75)

        # 3. Bộ phân loại Cholesky Dual-to-Primal Sparse Ridge (< 4 MB RAM, fit 100% trên KB)
        tr_b = list(self.kb_out_b) + [f"{qdoc_b[i]} {adoc_b[i]}" for i in range(self.n_faqs)]
        tr_c = list(self.kb_out_c) + [f"{qdoc_c[i]} {adoc_c[i]}" for i in range(self.n_faqs)]
        tr_ch = list(self.kb_out_craw) + list(qdoc_c)
        tr_y = list(kb_idx_list) + list(range(self.n_faqs))

        for b_i, c_i, ch_i, y_i in zip(self.kb_out_b, self.kb_out_c, self.kb_out_craw, kb_idx_list):
            if b_i != c_i:
                tr_b.append(c_i)
                tr_c.append(c_i)
                tr_ch.append(ch_i)
                tr_y.append(y_i)

        X_tr = normalize(
            hstack(
                [
                    self.vec_b.transform(tr_b) * 1.0,
                    self.vec_c.transform(tr_c) * 0.95,
                    self.vec_ch.transform(tr_ch) * 0.72,
                ],
                format="csr",
                dtype=np.float32,
            ),
            norm="l2",
        )

        n_samples = X_tr.shape[0]
        Y_onehot = np.zeros((n_samples, self.n_faqs), dtype=np.float32)
        Y_onehot[np.arange(n_samples), np.array(tr_y, dtype=np.int32)] = 1.0

        K = (X_tr @ X_tr.T).toarray().astype(np.float32)
        K[np.diag_indices(n_samples)] += 0.38
        Alpha = scipy_solve(K, Y_onehot, assume_a="pos", overwrite_a=True, overwrite_b=True).astype(np.float32)
        del K

        w_blocks = []
        for s_col in range(0, self.n_faqs, 64):
            e_col = min(self.n_faqs, s_col + 64)
            blk = (Alpha[:, s_col:e_col].T @ X_tr).astype(np.float32)
            blk[np.abs(blk) < 0.012] = 0.0
            w_blocks.append(csr_matrix(blk, dtype=np.float32))
            del blk
        del Alpha, X_tr
        self.W_ridge = sp_vstack(w_blocks, format="csr", dtype=np.float32)
        del w_blocks

        # 4. Nhánh Dense Bi-Encoder cục bộ (bkai-foundation-models/vietnamese-bi-encoder)
        self.use_dense = False
        self.dense_model = None
        self.kb_embs_norm = None
        self.kb_embs_seg = None
        self.dense_model_name = dense_model_name
        self.device = "cpu"

        if use_dense:
            try:
                hf_hub_cache = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
                dense_cache_dir = os.path.join(hf_hub_cache, "models--" + dense_model_name.replace("/", "--"))
                if os.path.isdir(dense_cache_dir):
                    os.environ.setdefault("HF_HUB_OFFLINE", "1")
                    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                import torch
                from sentence_transformers import SentenceTransformer

                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                try:
                    self.dense_model = SentenceTransformer(dense_model_name, device=self.device, local_files_only=True)
                except Exception:
                    self.dense_model = SentenceTransformer(dense_model_name, device=self.device)

                is_e5 = "e5" in dense_model_name.lower()
                enc_norm = [("passage: " + t if is_e5 else t) for t in self.kb_norm]
                self.kb_embs_norm = self.dense_model.encode(
                    enc_norm, batch_size=64, normalize_embeddings=True, show_progress_bar=False
                ).astype("float32")

                if not is_e5:
                    self.kb_embs_seg = self.dense_model.encode(
                        self.kb_seg, batch_size=64, normalize_embeddings=True, show_progress_bar=False
                    ).astype("float32")
                self.use_dense = True
            except Exception:
                self.use_dense = False

        # 5. Nhánh Cross-Encoder Reranker cục bộ (BAAI/bge-reranker-v2-m3 ở FP16, không tràn 4GB VRAM)
        self.use_reranker = False
        self.reranker_model = None
        self.reranker_model_name = reranker_model_name

        if use_reranker and self.use_dense:
            try:
                import torch
                from sentence_transformers import CrossEncoder

                rr_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
                try:
                    self.reranker_model = CrossEncoder(
                        reranker_model_name,
                        max_length=384,
                        device=self.device,
                        local_files_only=True,
                        model_kwargs=rr_kwargs,
                    )
                except Exception:
                    self.reranker_model = CrossEncoder(
                        reranker_model_name,
                        max_length=384,
                        device=self.device,
                        model_kwargs=rr_kwargs,
                    )
                self.use_reranker = True
            except Exception:
                self.use_reranker = False

        # Ngưỡng Cosine Similarity / Độ tin cậy mặc định cho OOS và Gợi ý Top-3
        if oos_threshold is not None:
            self.oos_threshold = oos_threshold
        else:
            self.oos_threshold = 0.46 if self.use_dense else 0.25

        if suggest_threshold is not None:
            self.suggest_threshold = suggest_threshold
        else:
            self.suggest_threshold = 0.58 if self.use_dense else 0.38

    def memory_footprint_mb(self) -> float:
        """Tính dung lượng RAM của các ma trận chỉ mục thưa và embedding KB (MB)."""
        mats = [
            self.X_utt_b, self.X_utt_c, self.X_utt_ch,
            self.X_qdoc_b, self.X_qdoc_c, self.X_adoc_b, self.X_adoc_c,
            self.bm25_qb.doc_matrix, self.bm25_qc.doc_matrix, self.bm25_ac.doc_matrix,
            self.W_ridge,
        ]
        total_bytes = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in mats)
        if self.kb_embs_norm is not None:
            total_bytes += self.kb_embs_norm.nbytes
        if self.kb_embs_seg is not None:
            total_bytes += self.kb_embs_seg.nbytes
        return total_bytes / (1024.0 * 1024.0)

    def _agg_per_faq(self, utt_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        max1 = np.zeros(self.n_faqs, dtype=np.float32)
        np.maximum.at(max1, self.kb_faq_indices, utt_scores)
        sums = np.bincount(self.kb_faq_indices, weights=utt_scores, minlength=self.n_faqs).astype(np.float32)
        agg = 0.74 * max1 + 0.26 * (sums / self.kb_faq_counts)
        return agg, max1

    def _score_sparse_ridge_single(self, q_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_norm, q_b, q_c, q_craw = pp.fast_lexical_views(q_str)
        is_noacc = pp.is_unaccented_text(q_str)

        vb = self.vec_b.transform([q_b])
        vc = self.vec_c.transform([q_c])
        vch = self.vec_ch.transform([q_craw])

        vq_ridge = normalize(
            hstack([vb * 1.0, vc * 0.95, vch * 0.72], format="csr", dtype=np.float32),
            norm="l2",
        )
        ridge_raw = self.W_ridge.dot(vq_ridge.T).toarray().ravel()
        s_ridge = _minmax(ridge_raw)

        s_utt_c, max_utt_c = self._agg_per_faq(self.X_utt_c.dot(vc.T).toarray().ravel())
        s_utt_ch, max_utt_ch = self._agg_per_faq(self.X_utt_ch.dot(vch.T).toarray().ravel())
        s_qdoc_c = self.X_qdoc_c.dot(vc.T).toarray().ravel()
        s_adoc_c = self.X_adoc_c.dot(vc.T).toarray().ravel()

        bm25_qc_raw = self.bm25_qc.get_scores(q_c)
        bm25_ac_raw = self.bm25_ac.get_scores(q_c)
        s_bm25_qc = _minmax(bm25_qc_raw)
        s_bm25_ac = _minmax(bm25_ac_raw)

        if is_noacc:
            max_utt_b = max_utt_c
            lex_score = (
                0.34 * s_ridge
                + 0.20 * s_utt_c
                + 0.12 * s_utt_ch
                + 0.12 * s_qdoc_c
                + 0.09 * s_adoc_c
                + 0.08 * s_bm25_qc
                + 0.05 * s_bm25_ac
            )
        else:
            s_utt_b, max_utt_b = self._agg_per_faq(self.X_utt_b.dot(vb.T).toarray().ravel())
            s_qdoc_b = self.X_qdoc_b.dot(vb.T).toarray().ravel()
            s_adoc_b = self.X_adoc_b.dot(vb.T).toarray().ravel()
            bm25_qb_raw = self.bm25_qb.get_scores(q_b)
            s_bm25_qb = _minmax(bm25_qb_raw)

            lex_score = (
                0.34 * s_ridge
                + 0.18 * s_utt_b
                + 0.08 * s_utt_c
                + 0.08 * s_utt_ch
                + 0.10 * s_qdoc_b
                + 0.08 * (0.6 * s_adoc_b + 0.4 * s_adoc_c)
                + 0.08 * s_bm25_qb
                + 0.06 * s_bm25_ac
            )

        if not _HIST_388_QUERY_RE.search(q_craw):
            lex_score = np.where(self.is_pure_388, lex_score * 0.55, lex_score)

        word_sims = np.maximum.reduce([max_utt_b, max_utt_c, s_qdoc_c * 0.85, s_adoc_c * 0.82])
        lex_confs = np.maximum(word_sims, np.minimum(word_sims * 1.35, max_utt_ch * 0.82))
        high_bm25_mask = (word_sims >= 0.20) & (bm25_qc_raw > 12.0)
        lex_confs = np.where(high_bm25_mask, np.maximum(lex_confs, np.minimum(0.85, bm25_qc_raw / 24.0)), lex_confs)
        return lex_score.astype(np.float32), ridge_raw.astype(np.float32), lex_confs.astype(np.float32), bm25_qc_raw

    def _score_dual_bm25(self, q_clean_acc: str, q_noacc_raw: str) -> np.ndarray:
        if self.okapi_rich_acc is not None and self.okapi_rich_noacc is not None:
            s_acc = np.asarray(self.okapi_rich_acc.get_scores(q_clean_acc.split()), dtype=np.float32)
            s_na = np.asarray(self.okapi_rich_noacc.get_scores(q_noacc_raw.split()), dtype=np.float32)
        else:
            s_acc = self.sparse_rich_acc.get_scores(q_clean_acc)
            s_na = self.sparse_rich_noacc.get_scores(q_noacc_raw)
        return 0.5 * _minmax(s_acc) + 0.5 * _minmax(s_na)

    def search(self, query: str, top_k: int = 5, enable_reranker: Optional[bool] = None) -> List[Dict[str, Any]]:
        if not query or not str(query).strip():
            return []
        q_raw = str(query).strip()
        is_raw_noacc = pp.is_unaccented_text(q_raw)
        q_restored = self.restorer.restore(q_raw) if (self.restorer and is_raw_noacc) else q_raw

        q_norm, q_b, _, _ = pp.fast_lexical_views(q_restored)
        _, _, _, q_craw = pp.fast_lexical_views(q_raw)
        q_seg = pp.trie_segment(q_norm)

        # 1. Nhánh Fielded Multi-View + Sparse Ridge
        s_ridge_mv, ridge_raw, lex_confs, _ = self._score_sparse_ridge_single(q_restored)
        if is_raw_noacc and q_restored != q_raw:
            s_ridge_raw_na, ridge_raw_na, lex_confs_na, _ = self._score_sparse_ridge_single(q_raw)
            s_ridge_mv = 0.55 * s_ridge_mv + 0.45 * s_ridge_raw_na
            ridge_raw = np.maximum(ridge_raw, ridge_raw_na)
            lex_confs = np.maximum(lex_confs, lex_confs_na)

        # 2. Nhánh Hybrid V3 (BKAI-KB Max-Sim + Dual-BM25 + Sparse Ridge)
        bkai_raw: Optional[np.ndarray] = None
        rerank_probs: Dict[int, float] = {}

        if self.use_dense and self.dense_model is not None and self.kb_embs_norm is not None:
            is_e5 = "e5" in self.dense_model_name.lower()
            if is_e5:
                q_emb = self.dense_model.encode(
                    ["query: " + q_norm], normalize_embeddings=True, show_progress_bar=False
                ).astype("float32")[0]
                bkai_raw = np.full(self.n_faqs, -1.0, dtype=np.float32)
                np.maximum.at(bkai_raw, self.kb_faq_indices, np.dot(self.kb_embs_norm, q_emb))
            else:
                q_pair = self.dense_model.encode(
                    [q_norm, q_seg], normalize_embeddings=True, show_progress_bar=False
                ).astype("float32")
                sim_norm = np.full(self.n_faqs, -1.0, dtype=np.float32)
                np.maximum.at(sim_norm, self.kb_faq_indices, np.dot(self.kb_embs_norm, q_pair[0]))
                if self.kb_embs_seg is not None:
                    sim_seg = np.full(self.n_faqs, -1.0, dtype=np.float32)
                    np.maximum.at(sim_seg, self.kb_faq_indices, np.dot(self.kb_embs_seg, q_pair[1]))
                    bkai_raw = 0.5 * sim_norm + 0.5 * sim_seg
                else:
                    bkai_raw = sim_norm

            s_dual_bm25 = self._score_dual_bm25(q_b, q_craw)
            v3_scores = 0.50 * _minmax(bkai_raw) + 0.20 * _minmax(s_dual_bm25) + 0.30 * _minmax(s_ridge_mv)
            if not _HIST_388_QUERY_RE.search(q_craw):
                v3_scores = np.where(self.is_pure_388, v3_scores * 0.60, v3_scores)

            # 3. Nhánh BGE-Reranker-v2-m3 (FP16) chấm lại Top-12 ứng viên
            do_rerank = self.use_reranker if enable_reranker is None else (bool(enable_reranker) and self.use_reranker)
            if do_rerank and self.reranker_model is not None:
                cand_k = max(top_k, self.rerank_top_k)
                cands = np.argsort(v3_scores)[::-1][:cand_k].tolist()
                pairs = [(q_norm, self.faq_qa_docs[idx]) for idx in cands]
                logits = self.reranker_model.predict(pairs, batch_size=12, show_progress_bar=False)
                probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float32)))

                v3_norm = _minmax(v3_scores)
                final_scores = np.full(self.n_faqs, -1e9, dtype=np.float32)
                for idx, pr in zip(cands, probs):
                    p_val = float(pr)
                    rerank_probs[idx] = p_val
                    final_scores[idx] = 0.85 * p_val + 0.15 * float(v3_norm[idx])
            else:
                final_scores = v3_scores
        else:
            final_scores = s_ridge_mv

        top_indices = np.argsort(final_scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            lex_c = float(lex_confs[idx])
            ridge_c = float(np.clip(ridge_raw[idx], 0.0, 1.0))
            bkai_c = float(np.clip(bkai_raw[idx], 0.0, 1.0)) if bkai_raw is not None else lex_c
            rr_p = rerank_probs.get(int(idx))

            if rr_p is not None and bkai_raw is not None:
                conf = float(0.55 * rr_p + 0.35 * bkai_c + 0.10 * lex_c)
            elif bkai_raw is not None:
                conf = float(0.60 * bkai_c + 0.25 * lex_c + 0.15 * ridge_c)
            else:
                conf = float(min(0.99, 0.62 * lex_c + 0.38 * ridge_c))

            faq_obj = self.faqs[idx]
            results.append({
                "faq": faq_obj,
                "faq_id": self.faq_ids[idx],
                "intent": faq_obj.get("intent", ""),
                "question": faq_obj.get("question", ""),
                "answer": faq_obj.get("answer", ""),
                "source": faq_obj.get("source", ""),
                "score": float(final_scores[idx]),
                "confidence": conf,
                "bkai_sim": bkai_c,
                "rerank_prob": rr_p,
                "lexical_sim": lex_c,
            })
        return results

    def answer(
        self,
        query: str,
        top_k: int = 5,
        oos_threshold: Optional[float] = None,
        suggest_threshold: Optional[float] = None,
        use_rule_solver: bool = True,
        enable_reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Trả lời trọn gói 3 vùng quyết định (100% Offline):
        - 'oos': Từ chối thẳng câu hỏi lan man / ngoài mảng Quy chế đào tạo HUMG.
        - 'suggest_top3': Độ tương đồng trung bình -> Gợi ý 3 nút bấm Top-3 FAQ gần nhất.
        - 'answered': Độ tin cậy cao (hoặc có kết quả tính toán trực tiếp) -> Trả lời + đính kèm gợi ý liên quan.
        """
        t0 = time.perf_counter()
        oos_th = self.oos_threshold if oos_threshold is None else oos_threshold
        sug_th = max(oos_th + 0.04, self.suggest_threshold if suggest_threshold is None else suggest_threshold)

        # Chốt chặn 1: Từ chối thẳng các câu hỏi ngoài phạm vi Quy chế đào tạo
        if _is_explicit_oos(query):
            return {
                "query": query,
                "status": "oos",
                "is_oos": True,
                "oos_message": OOS_REJECTION_MESSAGE,
                "confidence": 0.0,
                "bkai_sim": 0.0,
                "rule_answer": None,
                "best": None,
                "top_k": [],
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        rule_ans = _resolve_rule(query) if (use_rule_solver and _resolve_rule is not None) else None
        cands = self.search(query, top_k=top_k, enable_reranker=enable_reranker)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        best = cands[0] if cands else None
        bkai_sim = best["bkai_sim"] if best else 0.0
        conf = best["confidence"] if best else 0.0
        rr_prob = best["rerank_prob"] if best else None
        in_domain_kw = _has_academic_anchor(query)

        # Chốt chặn 2: Ngưỡng Cosine Similarity BKAI + neo từ vựng học vụ + xác suất Cross-Encoder
        effective_oos_th = oos_th if in_domain_kw else (oos_th + 0.10)
        is_low_rerank = (rr_prob is not None) and (rr_prob < 0.035) and (bkai_sim < oos_th + 0.08)

        if rule_ans is None and (best is None or bkai_sim < effective_oos_th or is_low_rerank):
            return {
                "query": query,
                "status": "oos",
                "is_oos": True,
                "oos_message": OOS_REJECTION_MESSAGE,
                "confidence": conf,
                "bkai_sim": bkai_sim,
                "rule_answer": None,
                "best": best,
                "top_k": cands,
                "latency_ms": latency_ms,
            }

        if rule_ans is None and bkai_sim < sug_th and (rr_prob is None or rr_prob < 0.35):
            status = "suggest_top3"
        else:
            status = "answered"

        concise_faq, detail_faq = split_concise_and_detail(best["answer"]) if best else ("", None)

        return {
            "query": query,
            "status": status,
            "is_oos": False,
            "oos_message": None,
            "confidence": conf,
            "bkai_sim": bkai_sim,
            "rule_answer": rule_ans,
            "concise_faq": concise_faq,
            "detail_faq": detail_faq,
            "best": best,
            "top_k": cands,
            "latency_ms": latency_ms,
        }
