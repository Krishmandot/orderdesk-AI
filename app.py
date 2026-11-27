"""
app.py – OrderDesk AI: Multi-Industry AI Business Assistant Platform.

Two completely separate user experiences:
  1. Seller Portal (Business Owner Dashboard + Conversational Onboarding)
  2. Customer Portal (Isolated per-seller chat via ?chat=<seller_id_or_slug> or Customer Login)
  Plus Platform Admin view for admin@orderdesk.ai.

Run: python -m streamlit run app.py
"""

import html
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ai_service
import assistant_engine
import auth
import config
import db
import onboarding
import rag_engine
from decision import load_model_bundle

st.set_page_config(
    page_title="OrderDesk AI — Multi-Industry Assistant Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark SaaS CSS ────────────────────────────────────────────────────────
st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #0b0f19 0%, #0f172a 100%);
    color: #f3f4f6;
}
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #1f2937;
}
[data-testid="stHeader"] {
    background: rgba(11, 15, 25, 0.85);
    backdrop-filter: blur(8px);
}
[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1f2937;
    padding: 14px 16px;
    border-radius: 12px;
}
.chat-wrapper {
    background: radial-gradient(circle at top right, #111c26 0%, #0b141a 100%);
    border: 1px solid #1f2937;
    border-top: none;
    border-radius: 0 0 14px 14px;
    padding: 20px 16px;
    min-height: 400px;
    max-height: 500px;
    overflow-y: auto;
}
.chat-user { display: flex; justify-content: flex-end; margin: 10px 0; }
.chat-user .bubble {
    background: #005c4b; color: #e9edef; padding: 11px 15px;
    border-radius: 16px 16px 4px 16px; max-width: 68%;
    font-size: 14.5px; line-height: 1.55; word-wrap: break-word;
    border: 1px solid rgba(16, 185, 129, 0.25);
}
.chat-bot { display: flex; justify-content: flex-start; margin: 10px 0; align-items: flex-start; }
.chat-bot .avatar {
    width: 36px; height: 36px; border-radius: 50%;
    background: linear-gradient(135deg, #10b981, #059669);
    display: flex; align-items: center; justify-content: center;
    color: #06281e; font-size: 17px; margin-right: 10px; flex-shrink: 0;
}
.chat-bot .bubble {
    background: #1f2937; color: #f3f4f6; padding: 11px 15px;
    border-radius: 16px 16px 16px 4px; max-width: 72%;
    font-size: 14.5px; line-height: 1.55; word-wrap: break-word;
    border: 1px solid #374151;
}
.header-bar {
    background: linear-gradient(90deg, #064e3b 0%, #111827 100%);
    color: #f9fafb; padding: 14px 20px; border-radius: 14px 14px 0 0;
    border: 1px solid #1f2937; display: flex; align-items: center; gap: 12px;
}
.header-bar h2 { margin: 0; font-size: 19px; font-weight: 700; }
.header-sub    { font-size: 13px; color: #a7f3d0; margin-top: 2px; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def init_platform():
    db.init_db()
    if (config.MODELS_DIR / "risk_model.joblib").exists():
        load_model_bundle()
    return True


def safe_html(text: str) -> str:
    escaped = html.escape(str(text))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return escaped.replace("\n", "<br>")


init_platform()

# ── Session state ────────────────────────────────────────────────────────
for k, v in [
    ("user", None),
    ("customer_portal_seller", None),
    ("customer_guest_id", "GUEST_WEB"),
    ("customer_guest_name", "Walk-in Customer"),
    ("active_conversation_id", None),
    ("onboarding_clarification", None),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# Check URL query param ?chat=<seller_id_or_slug> for direct Customer Portal
qp_chat = st.query_params.get("chat")
if qp_chat:
    seller_match = db.get_seller(str(qp_chat))
    if seller_match and seller_match.get("is_published") and seller_match.get("is_onboarded"):
        st.session_state.customer_portal_seller = seller_match["seller_id"]


# ════════════════════════════════════════════════════════════════════════
# CUSTOMER PORTAL (Completely Isolated from Seller Dashboard)
# ════════════════════════════════════════════════════════════════════════
def render_customer_portal(seller_id: str):
    seller = db.get_seller(seller_id)
    profile = db.get_business_profile(seller_id)
    bot_cfg = db.get_bot_config(seller_id)

    if not seller or not profile or not bot_cfg:
        st.error("This business assistant is not available or not yet published.")
        if st.button("← Back to Home"):
            st.session_state.customer_portal_seller = None
            st.query_params.clear()
            st.rerun()
        return

    with st.sidebar:
        st.markdown(f"## {bot_cfg['avatar_emoji']} {seller['business_name']}")
        st.caption(f"{profile['primary_industry']} · {profile['business_category']}")
        st.markdown("---")

        user = st.session_state.user
        if user and user["role"] == "customer":
            st.success(f"Signed in: **{user['full_name']}**")
            cust_id = user.get("customer_id", st.session_state.customer_guest_id)
            cust_name = user["full_name"]
            if st.button("🚪 Sign Out", width="stretch"):
                st.session_state.user = None
                st.session_state.active_conversation_id = None
                st.rerun()
        else:
            st.markdown("### 👤 Your Name (for chat)")
            st.session_state.customer_guest_name = st.text_input(
                "Name", value=st.session_state.customer_guest_name, label_visibility="collapsed"
            )
            cust_id = f"GUEST_{abs(hash(st.session_state.customer_guest_name)) % 100000}"
            cust_name = st.session_state.customer_guest_name.strip() or "Customer"

            with st.expander("🔐 Customer Sign In / Register"):
                c_tab1, c_tab2 = st.tabs(["Login", "Register"])
                with c_tab1:
                    with st.form("cust_login_sidebar"):
                        ce = st.text_input("Email")
                        cp = st.text_input("Password", type="password")
                        if st.form_submit_button("Sign In", width="stretch"):
                            u = auth.authenticate(ce, cp)
                            if u and u["role"] == "customer":
                                st.session_state.user = u
                                st.session_state.active_conversation_id = None
                                st.rerun()
                            else:
                                st.error("Invalid customer credentials.")
                with c_tab2:
                    with st.form("cust_reg_sidebar"):
                        rn = st.text_input("Full Name")
                        re_ = st.text_input("Email")
                        rp = st.text_input("Password", type="password")
                        if st.form_submit_button("Create Account", width="stretch"):
                            try:
                                u = auth.register_customer_user(re_, rp, rn, seller_id)
                                st.session_state.user = u
                                st.session_state.active_conversation_id = None
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

        st.markdown("---")
        if st.button("🔄 New Conversation", width="stretch"):
            st.session_state.active_conversation_id = None
            st.rerun()
        if not (user and user["role"] == "seller"):
            if st.button("← Switch Business / Portal", width="stretch"):
                st.session_state.customer_portal_seller = None
                st.session_state.active_conversation_id = None
                st.query_params.clear()
                st.rerun()

    # Load or create conversation strictly for this customer + seller
    conv = db.get_or_create_conversation(seller_id, cust_id, cust_name)
    conv_id = conv["conversation_id"]
    msgs = db.get_conversation_messages(conv_id, seller_id)

    bname_safe = html.escape(seller["business_name"])
    botname_safe = html.escape(bot_cfg["bot_name"])
    avatar_safe = html.escape(bot_cfg.get("avatar_emoji", "🤖"))

    st.markdown(
        f"""
    <div class="header-bar">
      <span style="font-size:28px">{avatar_safe}</span>
      <div>
        <h2>{bname_safe} — {botname_safe}</h2>
        <div class="header-sub">{html.escape(profile['primary_industry'])} · Shareable link: <code>?chat={html.escape(seller['slug'])}</code></div>
      </div>
    </div>""",
        unsafe_allow_html=True,
    )

    bubbles_html = ""
    # Always show the configured welcome message at top of chat
    bubbles_html += (
        f'<div class="chat-bot">'
        f'<div class="avatar">{avatar_safe}</div>'
        f'<div class="bubble">'
        f'<div style="font-size:11px;color:#34d399;font-weight:700;margin-bottom:3px;">{botname_safe}</div>'
        f'{safe_html(bot_cfg["welcome_message"])}</div></div>'
    )

    for m in msgs:
        sc = safe_html(m["content"])
        if m["sender_role"] == "customer":
            bubbles_html += (
                f'<div class="chat-user"><div class="bubble">'
                f'<div style="font-size:11px;color:#6ee7b7;font-weight:700;margin-bottom:3px;">You</div>'
                f'{sc}</div></div>'
            )
        else:
            sender_lbl = botname_safe if m["sender_role"] == "bot" else f"Owner ({bname_safe})"
            bubbles_html += (
                f'<div class="chat-bot">'
                f'<div class="avatar">{avatar_safe}</div>'
                f'<div class="bubble">'
                f'<div style="font-size:11px;color:#34d399;font-weight:700;margin-bottom:3px;">{sender_lbl}</div>'
                f'{sc}</div></div>'
            )

    st.markdown(f'<div class="chat-wrapper">{bubbles_html}</div>', unsafe_allow_html=True)

    # Render interactive product cards from the latest bot turn (if any)
    latest_cards = []
    latest_followups = []
    for m in reversed(msgs):
        if m["sender_role"] == "bot":
            meta = json.loads(m.get("metadata_json") or "{}")
            latest_cards = meta.get("product_cards") or []
            latest_followups = meta.get("suggested_followups") or []
            break

    if latest_cards:
        st.markdown("#### 🛍️ Matching Products & Recommendations")
        card_cols = st.columns(min(len(latest_cards), 3))
        for idx, card in enumerate(latest_cards[:3]):
            with card_cols[idx]:
                with st.container(border=True):
                    if card.get("image_url"):
                        st.image(card["image_url"], width="stretch")
                    st.markdown(f"**{card['name']}**")
                    st.markdown(f"₹{int(card['price_inr']):,} / {card['unit']} · {'✅ In stock (' + str(card['stock_qty']) + ')' if card.get('in_stock') else '❌ Out of stock'}")
                    variant_bits = []
                    if card.get("colours"):
                        variant_bits.append(f"Colours: {card['colours']}")
                    if card.get("sizes"):
                        variant_bits.append(f"Sizes: {card['sizes']}")
                    if variant_bits:
                        st.caption(" | ".join(variant_bits))
                    if card.get("reason") and card.get("match_type") != "exact":
                        st.caption(f"💡 {card['reason']}")
                    elif card.get("description"):
                        st.caption(card["description"][:90])

                    b1, b2 = st.columns(2)
                    if b1.button("Select", key=f"sel_card_{conv_id}_{idx}_{card['product_id']}", width="stretch"):
                        assistant_engine.handle_customer_message(
                            seller_id, cust_id, cust_name, f"Tell me more about {card['name']}", conversation_id=conv_id
                        )
                        st.rerun()
                    if b2.button("Order 1", key=f"ord_card_{conv_id}_{idx}_{card['product_id']}", width="stretch", disabled=not card.get("in_stock")):
                        assistant_engine.handle_customer_message(
                            seller_id, cust_id, cust_name, f"I want to order 1 {card['name']}", conversation_id=conv_id
                        )
                        st.rerun()

    # Suggested follow-up chips (dynamic from last turn, else seller defaults)
    sugg = latest_followups or json.loads(bot_cfg.get("suggested_questions_json") or "[]")
    if sugg:
        st.caption("Suggested follow-ups:")
        cols = st.columns(min(len(sugg), 3))
        for idx, q in enumerate(sugg[:3]):
            if cols[idx].button(q, key=f"sugg_{idx}", width="stretch"):
                with st.spinner("Thinking…"):
                    assistant_engine.handle_customer_message(seller_id, cust_id, cust_name, q, conversation_id=conv_id)
                st.rerun()

    user_msg = st.chat_input(f"Message {bot_cfg['bot_name']}…")
    if user_msg and user_msg.strip():
        with st.spinner(f"{bot_cfg['bot_name']} is typing…"):
            assistant_engine.handle_customer_message(seller_id, cust_id, cust_name, user_msg.strip(), conversation_id=conv_id)
        st.rerun()


# If Customer Portal is active (and user isn't currently inside Seller Portal), render ONLY Customer Portal
if st.session_state.customer_portal_seller and (not st.session_state.user or st.session_state.user["role"] == "customer"):
    render_customer_portal(st.session_state.customer_portal_seller)
    st.stop()


# ════════════════════════════════════════════════════════════════════════
# AUTHENTICATION / LANDING PAGE
# ════════════════════════════════════════════════════════════════════════
if st.session_state.user is None:
    st.markdown("## 🤖 OrderDesk AI — Multi-Industry AI Business Assistant Platform")
    st.caption("Register any business → AI detects your industry & configures your assistant → Publish to customers.")

    t_seller, t_reg, t_cust, t_admin = st.tabs([
        "🏪 Seller Sign In",
        "✨ Register New Business",
        "💬 Customer Portal (Chat with a Business)",
        "🛡️ Admin",
    ])

    with t_seller:
        col_a, col_b = st.columns([1.1, 1])
        with col_a:
            with st.form("seller_login_form"):
                em = st.text_input("Seller Email / Username", value="distributor")
                pw = st.text_input("Password", type="password", value="orderdesk123")
                if st.form_submit_button("Sign In to Seller Dashboard", width="stretch"):
                    u = auth.authenticate(em, pw)
                    if u and u["role"] == "seller":
                        st.session_state.user = u
                        st.rerun()
                    else:
                        st.error("Invalid seller credentials.")
        with col_b:
            st.info(
                "**Demo Wholesale Distributor Account:**\n"
                "- Username: `distributor`\n"
                "- Password: `orderdesk123`\n\n"
                "Or switch to **✨ Register New Business** to onboard a clothing brand, "
                "manufacturing company, clinic, agency, or any other business!"
            )

    with t_reg:
        with st.form("seller_register_form"):
            r_bname = st.text_input("Business Name *", placeholder="e.g. Urban Threads Apparel")
            r_owner = st.text_input("Owner Full Name *", placeholder="e.g. Ananya Sharma")
            r_email = st.text_input("Business Email *", placeholder="e.g. ananya@urbanthreads.in")
            r_pw = st.text_input("Password * (min 4 chars)", type="password")
            if st.form_submit_button("🚀 Create Business Account", width="stretch"):
                try:
                    u = auth.register_seller(r_email, r_pw, r_owner, r_bname)
                    st.session_state.user = u
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with t_cust:
        st.markdown("### Choose a Business Assistant to Chat With")
        pub_sellers = db.list_sellers(published_only=True)
        if pub_sellers.empty:
            st.info("No published business assistants yet.")
        else:
            for _, s in pub_sellers.iterrows():
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(f"**{s['avatar_emoji'] or '🤖'} {s['business_name']}** — _{s['primary_industry'] or 'Business'}_")
                    st.caption(f"Bot: {s['bot_name']} · Direct link: `?chat={s['slug']}`")
                with c2:
                    if st.button("Open Chat →", key=f"open_chat_{s['seller_id']}", width="stretch"):
                        st.session_state.customer_portal_seller = s["seller_id"]
                        st.query_params["chat"] = s["slug"]
                        st.rerun()

    with t_admin:
        with st.form("admin_login_form"):
            ae = st.text_input("Admin Email", value="admin@orderdesk.ai")
            ap = st.text_input("Password", type="password", placeholder="admin123")
            if st.form_submit_button("Sign In as Admin", width="stretch"):
                u = auth.authenticate(ae, ap)
                if u and u["role"] == "admin":
                    st.session_state.user = u
                    st.rerun()
                else:
                    st.error("Invalid admin credentials.")
    st.stop()


# ════════════════════════════════════════════════════════════════════════
# ADMIN PORTAL
# ════════════════════════════════════════════════════════════════════════
user = st.session_state.user
if user["role"] == "admin":
    with st.sidebar:
        st.markdown("## 🛡️ Platform Admin")
        st.markdown(f"Signed in as **{user['email']}**")
        if st.button("🚪 Sign Out", width="stretch"):
            st.session_state.user = None
            st.rerun()

    st.markdown("## 🛡️ OrderDesk AI — Platform Administration")
    sellers_df = db.list_sellers(published_only=False)
    st.metric("Total Registered Businesses", len(sellers_df))
    st.dataframe(
        sellers_df[["seller_id", "business_name", "slug", "primary_industry", "bot_name", "is_onboarded", "is_published", "created_at"]],
        width="stretch",
        hide_index=True,
    )
    st.stop()


# ════════════════════════════════════════════════════════════════════════
# SELLER ONBOARDING WIZARD (First-time setup after registration)
# ════════════════════════════════════════════════════════════════════════
seller_id = user["seller_id"]
seller_rec = db.get_seller(seller_id)

if not seller_rec["is_onboarded"]:
    with st.sidebar:
        st.markdown(f"## 🏪 {seller_rec['business_name']}")
        st.caption("Account Setup")
        if st.button("🚪 Sign Out", width="stretch"):
            st.session_state.user = None
            st.rerun()

    st.markdown("## ✨ Welcome to OrderDesk AI!")
    st.info(
        "Let's build your own intelligent business assistant. First, tell us a little about your business "
        "so we can configure an AI assistant that understands your industry, products, services and customers."
    )

    with st.form("onboarding_wizard_form"):
        b_name = st.text_input("1. What is your business name?", value=seller_rec["business_name"])
        b_desc = st.text_area(
            "2. What does your business do? (Describe naturally)",
            placeholder="e.g. We are a streetwear clothing brand selling oversized hoodies and t-shirts online across India.",
        )
        b_ind = st.text_input(
            "3. Which industry do you operate in? (Optional — AI will auto-detect)",
            placeholder="e.g. Clothing & Fashion / Manufacturing / IT / Healthcare / Wholesale",
        )
        b_prods = st.text_area(
            "4. What products or services do you offer?",
            placeholder="e.g. Oversized cotton T-shirts (S to XXL), Fleece Hoodies, Joggers",
        )
        b_aud = st.text_input("5. Who are your target customers?", placeholder="e.g. Young adults, college students, D2C online shoppers")
        b_ops = st.text_input("6. What are your main business operations?", placeholder="e.g. Order enquiries, size guidance, shipping & exchanges")
        b_qs = st.text_input("7. What kind of questions do customers usually ask?", placeholder="e.g. Available sizes, colours, fabric GSM, return policy")
        b_tasks = st.text_input("8. What tasks should your AI assistant handle?", placeholder="e.g. Answer product/size availability, pricing, and policy FAQs")

        if st.session_state.onboarding_clarification:
            st.warning(f"❓ Clarification needed: {st.session_state.onboarding_clarification}")

        if st.form_submit_button("🤖 Analyse Business & Configure My AI Assistant", width="stretch"):
            answers = {
                "business_name": b_name,
                "description": b_desc,
                "industry_hint": b_ind,
                "products_summary": b_prods,
                "target_audience": b_aud,
                "operations_summary": b_ops,
                "common_questions": b_qs,
                "bot_tasks": b_tasks,
            }
            cls = onboarding.classify_business(answers)
            if cls.get("needs_clarification"):
                st.session_state.onboarding_clarification = cls["clarification_question"]
                st.rerun()
            else:
                st.session_state.onboarding_clarification = None
                prof_data, ind_data, bot_data, welcome_summary = onboarding.generate_bot_config(cls, answers)
                db.save_onboarding_profile_and_bot(seller_id, prof_data, ind_data, bot_data)
                st.success(welcome_summary)
                st.rerun()
    st.stop()


# ════════════════════════════════════════════════════════════════════════
# SELLER PORTAL — BUSINESS OWNER DASHBOARD
# ════════════════════════════════════════════════════════════════════════
profile = db.get_business_profile(seller_id)
bot_cfg = db.get_bot_config(seller_id)
is_distributor = profile.get("industry_id") == "wholesale_distributor"

with st.sidebar:
    st.markdown(f"## {bot_cfg['avatar_emoji']} {seller_rec['business_name']}")
    st.caption(f"{profile['primary_industry']} · ID: `{seller_id}`")
    st.markdown(f"Signed in as: **{user['full_name']}**")
    st.markdown("---")

    nav_options = [
        "📊 Overview Dashboard",
        "🤖 AI Bot Customisation",
        "📚 Business Knowledge (RAG)",
        "🛍️ Products & Services",
        "👥 Customers & Enquiries",
        "💬 Conversations & Analytics",
    ]
    if is_distributor:
        nav_options.append("🏗️ Distributor Credit & ML")

    section = st.radio("Navigation", nav_options, label_visibility="collapsed")
    st.markdown("---")
    st.caption(f"Customer Chat Link:\n`?chat={seller_rec['slug']}`")
    if st.button("👁️ Open Customer Chat View", width="stretch"):
        st.query_params["chat"] = seller_rec["slug"]
        st.session_state.customer_portal_seller = seller_id
        st.session_state.user = None
        st.rerun()
    if st.button("🚪 Sign Out", width="stretch"):
        st.session_state.user = None
        st.rerun()


# ── 1. Overview Dashboard ────────────────────────────────────────────────
if section == "📊 Overview Dashboard":
    st.markdown(f"## 📊 Overview — {seller_rec['business_name']}")
    st.caption(f"Industry: **{profile['primary_industry']}** ({profile['business_model']})")

    stats = db.get_seller_dashboard_stats(seller_id)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customer Conversations", stats["total_conversations"])
    c2.metric("Registered Customers", stats["total_customers"])
    c3.metric("Enquiries Logged", stats["total_enquiries"])
    c4.metric("Bot Answer Rate", f"{stats['bot_answer_rate']}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Orders Received", stats["total_orders"])
    c6.metric("Pending / Manual Review", stats["pending_orders"])
    c7.metric("Order Revenue", f"₹{stats['total_revenue']:,}")
    c8.metric("Open Conversations", stats["open_conversations"])

    ai_stats = ai_service.get_usage_stats()
    if ai_stats["gemini_configured"]:
        st.success(
            f"🤖 AI Engine: **Google Gemini ({ai_stats['model']})** · "
            f"Requests: {ai_stats['requests_succeeded']}/{ai_stats['requests_total']} · "
            f"Tokens: {ai_stats['prompt_tokens'] + ai_stats['output_tokens']:,} · "
            f"Cache hits: {ai_stats['cache_hits']}"
        )
    else:
        st.info("🤖 AI Engine: **Local Conversational Fallback** (Set `GEMINI_API_KEY` in `.env` for free-tier Gemini tool calling)")

    st.markdown("---")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### 💬 Recent Conversations")
        convs = db.get_seller_conversations(seller_id)
        if convs.empty:
            st.info("No customer conversations yet. Share your customer link `?chat=" + seller_rec["slug"] + "`!")
        else:
            st.dataframe(
                convs[["conversation_id", "customer_name", "status", "summary", "updated_at"]].head(10),
                width="stretch",
                hide_index=True,
            )
    with col_r:
        st.markdown("### ❓ Configured FAQs & Knowledge")
        faqs = json.loads(bot_cfg.get("faqs_json") or "[]")
        ks = rag_engine.get_knowledge_sources(seller_id)
        st.metric("Knowledge Sources", len(ks))
        if faqs:
            for f in faqs[:4]:
                st.markdown(f"- **{f.get('q', '')}**: {f.get('a', '')}")
        else:
            st.caption("No FAQs added yet. Add FAQs in AI Bot Customisation or Business Knowledge.")


# ── 2. AI Bot Customisation ──────────────────────────────────────────────
elif section == "🤖 AI Bot Customisation":
    st.markdown("## 🤖 AI Bot Customisation & Preview")
    col_form, col_prev = st.columns([1.2, 1])

    with col_form:
        with st.form("bot_custom_form"):
            b_name = st.text_input("Business Name", value=seller_rec["business_name"])
            bot_name = st.text_input("Bot Name", value=bot_cfg["bot_name"])
            avatar = st.text_input("Avatar Emoji", value=bot_cfg.get("avatar_emoji", "🤖"))
            logo_url = st.text_input("Logo Image URL (optional)", value=bot_cfg.get("logo_url", ""))
            welcome = st.text_area("Welcome Message", value=bot_cfg["welcome_message"], height=120)
            tone = st.selectbox(
                "Personality & Tone",
                ["Professional", "Friendly & Professional", "Formal", "Conversational"],
                index=["Professional", "Friendly & Professional", "Formal", "Conversational"].index(bot_cfg["tone"])
                if bot_cfg["tone"] in ["Professional", "Friendly & Professional", "Formal", "Conversational"]
                else 0,
            )
            langs = st.text_input("Supported Languages", value=bot_cfg["languages"])
            resp_len = st.selectbox(
                "Response Length",
                ["Concise", "Balanced", "Detailed"],
                index=["Concise", "Balanced", "Detailed"].index(bot_cfg["response_length"])
                if bot_cfg["response_length"] in ["Concise", "Balanced", "Detailed"]
                else 1,
            )
            sys_instr = st.text_area("Industry & Support Instructions", value=bot_cfg["system_instructions"], height=110)
            supp_instr = st.text_area("Escalation / Support Rules", value=bot_cfg.get("support_instructions", ""))
            sugg_raw = st.text_area(
                "Suggested Customer Questions (one per line)",
                value="\n".join(json.loads(bot_cfg.get("suggested_questions_json") or "[]")),
            )
            is_pub = st.checkbox("Publish Customer Chatbot Link", value=bool(seller_rec["is_published"]))

            if st.form_submit_button("💾 Save & Publish Bot Configuration", width="stretch"):
                db.update_bot_config(
                    seller_id,
                    {
                        "business_name": b_name,
                        "bot_name": bot_name,
                        "avatar_emoji": avatar or "🤖",
                        "logo_url": logo_url,
                        "welcome_message": welcome,
                        "tone": tone,
                        "languages": langs,
                        "response_length": resp_len,
                        "system_instructions": sys_instr,
                        "faqs": json.loads(bot_cfg.get("faqs_json") or "[]"),
                        "support_instructions": supp_instr,
                        "suggested_questions": [q.strip() for q in sugg_raw.splitlines() if q.strip()],
                        "is_published": is_pub,
                    },
                )
                st.success("Bot configuration saved!")
                st.rerun()

    with col_prev:
        st.markdown("### 👁️ Live Customer Preview")
        st.markdown(
            f"""
        <div class="header-bar">
          <span style="font-size:26px">{html.escape(bot_cfg.get('avatar_emoji', '🤖'))}</span>
          <div><h2>{html.escape(seller_rec['business_name'])} — {html.escape(bot_cfg['bot_name'])}</h2>
          <div class="header-sub">Tone: {html.escape(bot_cfg['tone'])} · {html.escape(bot_cfg['languages'])}</div></div>
        </div>
        <div class="chat-wrapper" style="min-height:220px;">
          <div class="chat-bot"><div class="avatar">{html.escape(bot_cfg.get('avatar_emoji', '🤖'))}</div>
          <div class="bubble">{safe_html(bot_cfg['welcome_message'])}</div></div>
        </div>""",
            unsafe_allow_html=True,
        )
        test_q = st.text_input("Test your bot before publishing", placeholder="Ask a customer question…")
        if st.button("▶️ Test Reply", width="stretch") and test_q.strip():
            res = assistant_engine.handle_customer_message(seller_id, "PREVIEW_TEST", "Preview Tester", test_q.strip())
            st.info(res["reply"])


# ── 3. Business Knowledge Management (RAG) ───────────────────────────────
elif section == "📚 Business Knowledge (RAG)":
    st.markdown("## 📚 Business Knowledge Management")
    st.info("Everything added here is indexed exclusively for your business (`" + seller_id + "`). Other sellers' bots can never access it.")

    col_up, col_man = st.columns(2)
    with col_up:
        st.markdown("### 📤 Upload Document (.pdf, .xlsx, .csv, .txt, .md, .json)")
        up_file = st.file_uploader("Upload business doc, policy, or catalogue", type=["pdf", "xlsx", "csv", "txt", "md", "json"])
        up_title = st.text_input("Document Title", placeholder="e.g. Return Policy & Size Chart 2026")
        if st.button("📥 Extract & Index Document", width="stretch") and up_file is not None:
            try:
                text = rag_engine.extract_text_from_upload(up_file.name, up_file.getvalue())
                sid = rag_engine.add_knowledge_source(
                    seller_id, up_title.strip() or up_file.name, "document", text, file_name=up_file.name
                )
                st.success(f"Indexed '{up_file.name}' (Source #{sid}).")
                st.rerun()
            except Exception as exc:
                st.error(f"Extraction error: {exc}")

    with col_man:
        st.markdown("### ✍️ Add Manual Knowledge / FAQ / Policy")
        with st.form("manual_knowledge_form", clear_on_submit=True):
            mk_title = st.text_input("Title *", placeholder="e.g. Shipping & Exchange Policy")
            mk_type = st.selectbox("Type", ["policy", "faq", "pricing", "operations", "company_info"])
            mk_text = st.text_area("Content *", height=140, placeholder="e.g. Free shipping above ₹999. 7-day size exchange available.")
            if st.form_submit_button("➕ Save to Knowledge Base", width="stretch"):
                if not mk_title.strip() or not mk_text.strip():
                    st.error("Title and content are required.")
                else:
                    rag_engine.add_knowledge_source(seller_id, mk_title, mk_type, mk_text)
                    st.success("Knowledge source indexed!")
                    st.rerun()

    st.markdown("---")
    st.markdown("### 📂 Your Indexed Knowledge Sources")
    ks_df = rag_engine.get_knowledge_sources(seller_id)
    if ks_df.empty:
        st.caption("No knowledge sources added yet.")
    else:
        st.dataframe(ks_df[["source_id", "title", "source_type", "file_name", "chunk_count", "updated_at"]], width="stretch", hide_index=True)
        with st.form("edit_delete_knowledge"):
            sel_sid = st.selectbox("Select Source ID to Update or Delete", ks_df["source_id"].tolist())
            row_k = ks_df[ks_df["source_id"] == sel_sid].iloc[0]
            new_kt = st.text_input("Title", value=row_k["title"])
            new_kc = st.text_area("Content", value=row_k["raw_text"], height=120)
            c_u, c_d = st.columns(2)
            if c_u.form_submit_button("💾 Update & Re-index", width="stretch"):
                rag_engine.update_knowledge_source(int(sel_sid), seller_id, new_kt, new_kc)
                st.success("Updated & re-indexed.")
                st.rerun()
            if c_d.form_submit_button("🗑️ Delete Source", width="stretch"):
                rag_engine.delete_knowledge_source(int(sel_sid), seller_id)
                st.success("Deleted.")
                st.rerun()


# ── 4. Products & Services (Dynamic by Industry) ─────────────────────────
elif section == "🛍️ Products & Services":
    st.markdown(f"## 🛍️ Products & Services ({profile['primary_industry']})")
    tab_p, tab_s = st.tabs(["📦 Products", "🛠️ Services"])

    with tab_p:
        cat_df = db.get_catalog(seller_id=seller_id)
        if not cat_df.empty:
            st.dataframe(
                cat_df[["product_id", "name", "category", "unit", "price_inr", "stock_qty", "variants_json", "specs_json"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No products added yet.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### ➕ Add Product")
            with st.form("add_prod_dynamic", clear_on_submit=True):
                pn = st.text_input("Product Name *")
                pc = st.text_input("Category", value=profile["business_category"])
                pa = st.text_input("Search Keywords / Aliases *", placeholder="e.g. hoodie, sweatshirt")
                pu = st.selectbox("Unit", ["piece", "bag", "kg", "ton", "meter", "sqft", "litre", "box", "set"])
                pp = st.number_input("Price (₹) *", min_value=1, value=500)
                ps = st.number_input("Stock Qty *", min_value=0, value=100)
                pd_desc = st.text_area("Description", height=70)

                variants, specs = {}, {}
                ind_id = profile["industry_id"]
                if ind_id == "clothing_fashion":
                    sz = st.text_input("Available Sizes (comma-separated)", placeholder="S, M, L, XL, XXL")
                    cl = st.text_input("Available Colours (comma-separated)", placeholder="Black, White, Navy")
                    fab = st.text_input("Fabric / Material", placeholder="100% Cotton 320 GSM")
                    variants = {"sizes": sz, "colours": cl}
                    specs = {"fabric": fab}
                elif ind_id in {"manufacturing", "textile_manufacturing"}:
                    moq = st.text_input("Minimum Order Qty (MOQ)", placeholder="500")
                    lt = st.text_input("Lead Time", placeholder="14 days")
                    sp = st.text_input("Technical Specifications", placeholder="PET Food-Grade 500ml")
                    specs = {"moq": moq, "lead_time": lt, "details": sp}
                else:
                    sp = st.text_input("Specifications / Variants (optional)")
                    if sp:
                        specs = {"details": sp}

                if st.form_submit_button("✅ Save Product", width="stretch"):
                    if not pn.strip() or not pa.strip():
                        st.error("Name and keywords/aliases are required.")
                    else:
                        db.add_product(pn, pa, pu, int(pp), int(ps), seller_id=seller_id, description=pd_desc, category=pc, variants=variants, specs=specs)
                        st.success(f"Added {pn}!")
                        st.rerun()

        with col_b:
            st.markdown("### 📝 Manage Existing Products")
            if not cat_df.empty:
                with st.form("upd_stock_form"):
                    psel = st.selectbox("Select Product", cat_df["name"].tolist())
                    pid_s = cat_df[cat_df["name"] == psel]["product_id"].iloc[0]
                    nstk = st.number_input("New Stock Qty", min_value=0, value=100)
                    if st.form_submit_button("💾 Update Stock", width="stretch"):
                        db.update_stock(pid_s, int(nstk), seller_id=seller_id)
                        st.success("Stock updated.")
                        st.rerun()
                with st.form("del_prod_form"):
                    dsel = st.selectbox("Remove Product", cat_df["name"].tolist(), key="del_p_dyn")
                    dpid = cat_df[cat_df["name"] == dsel]["product_id"].iloc[0]
                    if st.form_submit_button("❌ Delete Product", width="stretch"):
                        db.delete_product(dpid, seller_id=seller_id)
                        st.success("Removed.")
                        st.rerun()
            st.markdown("---")
            chk_clr = st.checkbox("Confirm: clear ALL products for this business")
            c1_, c2_ = st.columns(2)
            if c1_.button("🗑️ Clear Catalog", disabled=not chk_clr, width="stretch"):
                db.clear_catalog(seller_id=seller_id)
                st.rerun()
            if is_distributor and c2_.button("🔄 Restore Demo", width="stretch"):
                db.restore_default_catalog()
                st.rerun()

    with tab_s:
        svc_df = db.get_services(seller_id)
        if not svc_df.empty:
            st.dataframe(svc_df[["service_id", "name", "category", "price_inr", "duration_or_sla", "description"]], width="stretch", hide_index=True)
        with st.form("add_svc_form", clear_on_submit=True):
            sn = st.text_input("Service Name *")
            sc = st.text_input("Category", value="Service")
            sp_ = st.number_input("Price (₹, 0 for Custom Quote)", min_value=0, value=1000)
            sdur = st.text_input("Duration / SLA", placeholder="e.g. 5 business days")
            sdesc = st.text_area("Service Description")
            if st.form_submit_button("➕ Add Service", width="stretch") and sn.strip():
                db.add_service(seller_id, sn, sdesc, sc, int(sp_), sdur)
                st.success(f"Added service {sn}.")
                st.rerun()


# ── 5. Customers & Enquiries ─────────────────────────────────────────────
elif section == "👥 Customers & Enquiries":
    st.markdown("## 👥 Customers & Enquiries")
    t_c, t_e, t_o = st.tabs(["Registered Customers", "Enquiries & Quotations", "Orders"])
    with t_c:
        cdf = db.get_customers(seller_id=seller_id)
        st.dataframe(cdf.head(200), width="stretch", hide_index=True)
    with t_e:
        edf = db.get_seller_enquiries(seller_id)
        st.dataframe(edf, width="stretch", hide_index=True)
    with t_o:
        odf = db.get_confirmed_orders(seller_id=seller_id)
        st.dataframe(odf, width="stretch", hide_index=True)


# ── 6. Conversations & Analytics (Manual Takeover) ───────────────────────
elif section == "💬 Conversations & Analytics":
    st.markdown("## 💬 Conversations & Human Takeover")
    convs = db.get_seller_conversations(seller_id)
    col_f1, col_f2 = st.columns(2)
    search_q = col_f1.text_input("Search by customer or summary")
    status_f = col_f2.multiselect("Filter status", ["open", "escalated", "human_takeover", "resolved"], default=["open", "escalated", "human_takeover"])

    if not convs.empty:
        filtered = convs[convs["status"].isin(status_f)] if status_f else convs
        if search_q.strip():
            sq = search_q.strip().lower()
            filtered = filtered[
                filtered["customer_name"].str.lower().str.contains(sq, na=False)
                | filtered["summary"].str.lower().str.contains(sq, na=False)
            ]
        st.dataframe(filtered[["conversation_id", "customer_name", "status", "assigned_to", "summary", "updated_at"]], width="stretch", hide_index=True)

        if not filtered.empty:
            sel_cid = st.selectbox("Inspect / Take Over Conversation ID", filtered["conversation_id"].tolist())
            msgs = db.get_conversation_messages(int(sel_cid), seller_id)
            for m in msgs:
                who = "📩 Customer" if m["sender_role"] == "customer" else ("🤖 Bot" if m["sender_role"] == "bot" else "👤 You (Seller)")
                st.markdown(f"**{who}** (`{m['intent']}`): {m['content']}")

            c_tk, c_rs = st.columns(2)
            if c_tk.button("🙋 Take Over Manually", width="stretch"):
                db.update_conversation_status(int(sel_cid), seller_id, "human_takeover", assigned_to=user["full_name"])
                st.rerun()
            if c_rs.button("✅ Mark Resolved", width="stretch"):
                db.update_conversation_status(int(sel_cid), seller_id, "resolved")
                st.rerun()

            with st.form("seller_reply_form", clear_on_submit=True):
                rep = st.text_input("Send manual reply as business owner")
                if st.form_submit_button("Send Reply", width="stretch") and rep.strip():
                    db.add_message(int(sel_cid), seller_id, "seller", rep.strip(), intent="human_reply")
                    st.success("Reply sent to customer chat.")
                    st.rerun()
    else:
        st.info("No conversations recorded yet.")


# ── 7. Wholesale Distributor Credit & ML (Preserved OrderDesk Module) ────
elif section == "🏗️ Distributor Credit & ML" and is_distributor:
    st.markdown("## 🏗️ Wholesale Distributor — Credit Risk, Audit & Fairness")
    t_aud, t_met = st.tabs(["📜 Credit Decisions & Override", "📊 XGBoost Metrics, Fairness & Parser Eval"])

    with t_aud:
        audit_df = db.get_audit_log(limit=50, seller_id=seller_id)
        if audit_df.empty:
            st.info("No credit decisions logged yet.")
        else:
            st.dataframe(
                audit_df[["audit_id", "created_at", "customer_id", "decision", "risk_score", "override_decision", "override_reason", "operator"]],
                width="stretch",
                hide_index=True,
            )
            with st.form("dist_override_form"):
                aid = st.selectbox("Audit ID to Override", audit_df["audit_id"].tolist())
                ndec = st.selectbox("New Decision", ["APPROVE", "REDUCE_CREDIT", "ADVANCE_PAYMENT", "MANUAL_REVIEW"])
                oreas = st.text_input("Mandatory Override Reason")
                if st.form_submit_button("Save Override", width="stretch"):
                    try:
                        db.override_decision(int(aid), ndec, oreas, user["full_name"], seller_id=seller_id)
                        st.success("Override saved.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    with t_met:
        m = joblib.load(config.MODELS_DIR / "metrics.joblib") if (config.MODELS_DIR / "metrics.joblib").exists() else {}
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("ROC-AUC", str(m.get("auc", "N/A")))
        c2.metric("PR-AUC", str(m.get("pr_auc", "N/A")))
        c3.metric("Brier Score", str(m.get("brier", "N/A")))
        c4.metric("Accuracy", str(m.get("accuracy", "N/A")))
        c5.metric("F1 Score", str(m.get("f1", "N/A")))

        if m.get("comparison"):
            st.markdown("#### Model Comparison (Held-Out Temporal Test Set)")
            st.dataframe(pd.DataFrame(m["comparison"])[["model", "roc_auc", "pr_auc", "brier", "accuracy", "precision", "recall", "f1"]], width="stretch", hide_index=True)

        from fairness import run_fairness_audit
        audit = run_fairness_audit()
        st.markdown("#### Held-Out Gender Fairness")
        st.dataframe(audit["gender_table"], width="stretch", hide_index=True)
        st.markdown("#### Held-Out Area Fairness")
        st.dataframe(audit["area_table"], width="stretch", hide_index=True)
        for line in audit["interpretations"]:
            st.markdown(f"- {line}")

        if st.button("▶️ Run 100-Message Order Parser Evaluation"):
            from evaluate import evaluate
            ev = evaluate(verbose=False)
            ca, cb, cc = st.columns(3)
            ca.metric("Item Precision", f"{ev['item_precision']*100:.1f}%")
            cb.metric("Item Recall", f"{ev['item_recall']*100:.1f}%")
            cc.metric("Payment Accuracy", f"{ev['payment_accuracy']*100:.1f}%")
            st.dataframe(ev["details"], width="stretch", hide_index=True)
