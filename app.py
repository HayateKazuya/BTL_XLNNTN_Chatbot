# -*- coding: utf-8 -*-
"""
Trợ lý Học vụ HUMG — Giao diện Khung Chat Gọn nhẹ (Web Addon & Mobile/Android Ready)
====================================================================================
- Hoạt động độc lập 100% cục bộ (0 Cloud API, 0 mô hình sinh ngôn ngữ lớn).
- Thiết kế tối giản theo phong cách khung chat gắn cạnh trang web / ứng dụng di động.
"""

import gc
import os
import re

_HF_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
if os.path.isdir(
    os.path.join(_HF_CACHE, "models--bkai-foundation-models--vietnamese-bi-encoder")
):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import streamlit as st

from retriever import (
    HUMGRetriever,
    compact_source_citation,
    load_faqs,
    split_concise_and_detail,
)
from rule_engine import (
    OOS_REJECTION_MESSAGE,
    calc_attendance_direct,
    calc_course_score_direct,
    calc_deadline_direct,
    calc_target_a_direct,
)

try:
    import torch  # noqa: F401
    import sentence_transformers  # noqa: F401

    HAS_DENSE_LIBS = True
except ImportError:
    HAS_DENSE_LIBS = False


# ==========================================
# 1. CẤU HÌNH KHUNG WIDGET / MOBILE VIEWPORT
# ==========================================
st.set_page_config(
    page_title="Trợ lý Học vụ HUMG",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
/* Ẩn thanh công cụ mặc định của Streamlit để giống Web Addon / App Android */
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="collapsedControl"], section[data-testid="stSidebar"] {
    display: none !important;
}

/* Khung hẹp chuẩn ChatGPT Side-Panel trên máy tính & full màn hình trên điện thoại */
.block-container {
    max-width: 480px !important;
    padding-top: 0.55rem !important;
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
    padding-bottom: 4.8rem !important;
    margin: 0 auto !important;
}

[data-testid="stBottomBlockContainer"] {
    max-width: 480px !important;
    padding: 0.35rem 0.85rem 0.6rem 0.85rem !important;
    margin: 0 auto !important;
}

/* Thanh tiêu đề gọn nhẹ ở đỉnh khung chat */
.addon-header {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 0 6px 0;
}
.addon-title {
    font-size: 1.02rem;
    font-weight: 700;
    line-height: 1.2;
    margin: 0;
}
.addon-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
    margin-right: 4px;
}
.addon-sub {
    font-size: 0.74rem;
    opacity: 0.65;
    margin: 0;
}

/* Màn hình chào tối giản khi chưa có tin nhắn */
.welcome-box {
    text-align: center;
    padding: 2.2rem 0.6rem 1.1rem 0.6rem;
}
.welcome-icon {
    font-size: 1.9rem;
    margin-bottom: 0.35rem;
}
.welcome-heading {
    font-size: 1.08rem;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.welcome-desc {
    font-size: 0.83rem;
    opacity: 0.68;
    margin-bottom: 0.6rem;
}

/* Nút bấm gợi ý bo tròn nhẹ nhàng, dễ chạm trên cảm ứng */
.stButton > button {
    border-radius: 14px !important;
    font-size: 0.83rem !important;
    font-weight: 400 !important;
    padding: 0.38rem 0.75rem !important;
    min-height: 2.2rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    line-height: 1.35 !important;
}

/* Tinh chỉnh tin nhắn & bảng biểu không tràn màn hình điện thoại */
[data-testid="stChatMessage"] {
    padding: 0.55rem 0.45rem !important;
    font-size: 0.92rem !important;
    line-height: 1.52 !important;
}
[data-testid="stChatMessage"] p {
    margin-bottom: 0.45rem !important;
}
[data-testid="stChatMessage"] table {
    display: block;
    overflow-x: auto;
    white-space: nowrap;
    font-size: 0.82rem !important;
}
.humg-source {
    font-size: 0.73rem;
    opacity: 0.55;
    margin-top: 0.35rem;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang khởi động trợ lý...")
def get_retriever(light_mode: bool) -> HUMGRetriever:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    faqs = load_faqs(os.path.join(base_dir, "faq_humg_full.json"))
    use_dense = (not light_mode) and HAS_DENSE_LIBS
    return HUMGRetriever(
        faqs=faqs,
        use_dense=use_dense,
        dense_model_name="bkai-foundation-models/vietnamese-bi-encoder",
        use_reranker=False,
    )


if "light_mode" not in st.session_state:
    st.session_state["light_mode"] = not HAS_DENSE_LIBS
if "messages" not in st.session_state:
    st.session_state["messages"] = []

engine = get_retriever(st.session_state["light_mode"])


# ==========================================
# 2. THANH TIÊU ĐỀ GỌN & POPUP TÍNH NHANH
# ==========================================
col_brand, col_calc, col_reset = st.columns([6.6, 1.7, 1.5], vertical_alignment="center")

with col_brand:
    st.markdown(
        """
        <div class="addon-header">
            <div>
                <div class="addon-title">🎓 Trợ lý HUMG</div>
                <div class="addon-sub"><span class="addon-dot"></span>Quy chế đào tạo • Offline</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_calc:
    with st.popover("🧮", help="Công cụ tính nhanh", use_container_width=True):
        t_score, t_att, t_dl = st.tabs(["Điểm thi", "Nghỉ học", "Ra trường"])

        with t_score:
            c_mode = st.radio(
                "Bạn muốn tính:",
                ["Điểm thi A cần đạt", "Điểm tổng kết môn"],
                horizontal=True,
                key="qc_mode",
            )
            c_onl = st.checkbox("Môn học trực tuyến (50-40-10)", value=False, key="qc_onl")
            b_in = st.number_input("Điểm quá trình B:", 0.0, 10.0, 7.0, 0.5, key="qc_b")
            c_in = st.number_input("Điểm chuyên cần C:", 0.0, 10.0, 10.0, 0.5, key="qc_c")
            if c_mode == "Điểm tổng kết môn":
                a_in = st.number_input("Điểm thi cuối kỳ A:", 0.0, 10.0, 7.5, 0.5, key="qc_a")
                if st.button("Tính ngay", use_container_width=True, key="btn_abc"):
                    st.session_state["direct_tool_output"] = (
                        f"Tính điểm môn với A = {a_in:g}, B = {b_in:g}, C = {c_in:g}",
                        calc_course_score_direct(a_in, b_in, c_in, is_online=c_onl),
                    )
                    st.rerun()
            else:
                if st.button("Xem các mốc điểm cần thi", use_container_width=True, key="btn_ta"):
                    st.session_state["direct_tool_output"] = (
                        f"Điểm B = {b_in:g}, C = {c_in:g} thì cần thi mấy điểm?",
                        calc_target_a_direct(b_in, c_in, is_online=c_onl),
                    )
                    st.rerun()

        with t_att:
            tc_sel = st.selectbox(
                "Số tín chỉ môn học:",
                ["2 tín chỉ (30 tiết)", "3 tín chỉ (45 tiết)", "4 tín chỉ (60 tiết)"],
                index=1,
                key="qc_tc",
            )
            tot_p = 30.0 if tc_sel.startswith("2") else (45.0 if tc_sel.startswith("3") else 60.0)
            abs_p = st.number_input("Số tiết đã nghỉ không phép:", 0.0, tot_p, 6.0, 1.0, key="qc_abs")
            if st.button("Kiểm tra chuyên cần", use_container_width=True, key="btn_att"):
                st.session_state["direct_tool_output"] = (
                    f"Môn {int(tot_p)} tiết, nghỉ {abs_p:g} tiết có bị cấm thi không?",
                    calc_attendance_direct(tot_p, abs_p),
                )
                st.rerun()

        with t_dl:
            yr_in = st.number_input("Năm nhập học:", 2018, 2027, 2022, 1, key="qc_yr")
            tr_sel = st.selectbox(
                "Hệ ngành học:",
                ["Tất cả các hệ", "Cử nhân / Kinh tế (4 năm)", "Kỹ sư / Kỹ thuật / CNTT (4.5 năm)"],
                index=0,
                key="qc_tr",
            )
            tr_v = None if tr_sel.startswith("Tất cả") else (4.0 if "4 năm" in tr_sel else 4.5)
            if st.button("Tra hạn tốt nghiệp", use_container_width=True, key="btn_dl"):
                st.session_state["direct_tool_output"] = (
                    f"Nhập học năm {int(yr_in)} thì tối đa năm nào phải tốt nghiệp?",
                    calc_deadline_direct(int(yr_in), track=tr_v),
                )
                st.rerun()

        if HAS_DENSE_LIBS:
            st.divider()
            new_light = st.toggle(
                "Chế độ siêu nhẹ Mobile (~15 MB)",
                value=st.session_state["light_mode"],
                help="Bật khi chạy trên thiết bị RAM thấp không dùng bộ nhúng BKAI.",
            )
            if new_light != st.session_state["light_mode"]:
                st.session_state["light_mode"] = new_light
                st.rerun()

with col_reset:
    if st.button("↻", help="Đoạn chat mới", use_container_width=True):
        st.session_state["messages"] = []
        gc.collect()
        st.rerun()

st.markdown("<hr style='margin: 0.15rem 0 0.65rem 0; opacity: 0.15;'>", unsafe_allow_html=True)


# ==========================================
# 3. XỬ LÝ SỰ KIỆN TỪ NÚT GỢI Ý & QUICK-CALC
# ==========================================
if "selected_faq_id" in st.session_state:
    chosen_fid = st.session_state.pop("selected_faq_id")
    if chosen_fid in engine.faq_map:
        faq_item = engine.faq_map[chosen_fid]
        st.session_state["messages"].append({"role": "user", "content": faq_item["question"]})
        short_txt, more_txt = split_concise_and_detail(faq_item["answer"])
        src_short = compact_source_citation(faq_item.get("source", ""))
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": short_txt,
                "source": src_short,
                "detail_body": more_txt,
                "suggestions": [],
            }
        )

if "direct_tool_output" in st.session_state:
    u_q, calc_ans = st.session_state.pop("direct_tool_output")
    st.session_state["messages"].append({"role": "user", "content": u_q})
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": calc_ans,
            "source": "Quy chế đào tạo HUMG (QĐ 2346/2025 & QĐ 768/2021)",
            "detail_body": None,
            "suggestions": [],
        }
    )


# ==========================================
# 4. MÀN HÌNH CHÀO TỐI GIẢN HOẶC LUỒNG CHAT
# ==========================================
if not st.session_state["messages"]:
    st.markdown(
        """
        <div class="welcome-box">
            <div class="welcome-icon">🎓</div>
            <div class="welcome-heading">Mình có thể giúp gì cho bạn?</div>
            <div class="welcome-desc">Hỏi nhanh quy chế, tính điểm cần thi, kiểm tra nghỉ học hoặc hạn ra trường tại HUMG.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    starter_prompts = [
        "Điểm C của tôi là 10 và điểm B là 7, cần bao nhiêu điểm để đạt hạng A?",
        "Vào trường năm 2022 thì tối đa năm nào phải tốt nghiệp?",
        "Môn 3 tín nghỉ 4 buổi ca 3 tiết có bị cấm thi không?",
        "IELTS 5.0 có được miễn học Tiếng Anh 1, 2 không?",
    ]
    for idx_sp, sp in enumerate(starter_prompts):
        if st.button(f"💬  {sp}", key=f"starter_{idx_sp}", use_container_width=True):
            st.session_state["pending_query"] = sp
            st.rerun()

num_msgs = len(st.session_state["messages"])
for m_idx, msg in enumerate(st.session_state["messages"]):
    is_last = m_idx == num_msgs - 1
    avatar = "🧑" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("source"):
            st.markdown(
                f"<div class='humg-source'>Nguồn: {msg['source']}</div>",
                unsafe_allow_html=True,
            )
        if msg.get("detail_body"):
            with st.expander("Xem chi tiết quy định"):
                st.markdown(msg["detail_body"])

        # Chỉ hiển thị chip gợi ý ở tin nhắn mới nhất để luồng chat luôn sạch gọn như ChatGPT
        sugs = msg.get("suggestions") or []
        if is_last and sugs:
            st.caption(msg.get("suggestion_header", "Gợi ý liên quan:"))
            for s_idx, sug in enumerate(sugs):
                if st.button(
                    f"↳ {sug['question']}",
                    key=f"sug_{m_idx}_{s_idx}_{sug['faq_id']}",
                    use_container_width=True,
                ):
                    st.session_state["selected_faq_id"] = sug["faq_id"]
                    st.rerun()


# ==========================================
# 5. XỬ LÝ CÂU HỎI MỚI TỪ NGƯỜI DÙNG
# ==========================================
user_query = st.chat_input("Nhắn câu hỏi về quy chế, điểm số...")
if "pending_query" in st.session_state:
    user_query = st.session_state.pop("pending_query")

if user_query:
    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_query)

    resp = engine.answer(
        user_query,
        top_k=4,
        use_rule_solver=True,
        enable_reranker=False,
    )

    status = resp["status"]
    best = resp["best"]
    cands = resp["top_k"]

    reply_text = ""
    src_text = None
    detail_to_store = None
    sugs_to_store = []
    sug_header = "Có thể bạn cũng quan tâm:"

    with st.chat_message("assistant", avatar="🎓"):
        if status == "oos":
            reply_text = resp["oos_message"] or OOS_REJECTION_MESSAGE
            st.markdown(reply_text)

        elif status == "suggest_top3":
            reply_text = "Ý bạn đang muốn hỏi cụ thể về mục nào dưới đây nhỉ?"
            sug_header = "Chọn nội dung bạn cần xem:"
            st.markdown(reply_text)
            st.caption(sug_header)
            for s_idx, r in enumerate(cands[:3]):
                sugs_to_store.append({"faq_id": r["faq_id"], "question": r["question"]})
                if st.button(
                    f"↳ {r['question']}",
                    key=f"live_fb_{s_idx}_{r['faq_id']}",
                    use_container_width=True,
                ):
                    st.session_state["selected_faq_id"] = r["faq_id"]
                    st.rerun()

        else:
            faq = best["faq"]
            src_text = compact_source_citation(faq.get("source", ""))

            if resp["rule_answer"]:
                reply_text = resp["rule_answer"]
                full_ref = re.sub(r"^__CALC_[A-Z_]+__\s*", "", str(faq["answer"])).strip()
                detail_to_store = full_ref
            else:
                reply_text = resp.get("concise_faq") or faq["answer"]
                detail_to_store = resp.get("detail_faq")
                for r in cands[1:3]:
                    sugs_to_store.append({"faq_id": r["faq_id"], "question": r["question"]})

            st.markdown(reply_text)
            if src_text:
                st.markdown(
                    f"<div class='humg-source'>Nguồn: {src_text}</div>",
                    unsafe_allow_html=True,
                )
            if detail_to_store:
                with st.expander("Xem chi tiết quy định"):
                    st.markdown(detail_to_store)

            if sugs_to_store:
                st.caption(sug_header)
                for s_idx, sug in enumerate(sugs_to_store):
                    if st.button(
                        f"↳ {sug['question']}",
                        key=f"live_rel_{s_idx}_{sug['faq_id']}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_faq_id"] = sug["faq_id"]
                        st.rerun()

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": reply_text,
            "source": src_text,
            "detail_body": detail_to_store,
            "suggestions": sugs_to_store,
            "suggestion_header": sug_header,
        }
    )
