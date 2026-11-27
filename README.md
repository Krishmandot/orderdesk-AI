# OrderDesk AI — Multi-Industry AI Business Assistant Platform

> **Universal multi-tenant AI business assistant platform** where any business can register, get automatically classified & configured for its industry, upload isolated business knowledge (RAG), customise & publish its own customer-facing AI assistant, and manage conversations, enquiries, orders, and analytics from a dedicated Seller Dashboard.
>
> Includes the preserved **Wholesale Building-Materials Distributor** module (Hinglish/Hindi/Punjabi order parsing + XGBoost credit risk + SHAP explanations + held-out fairness audit).

---

## Architecture

```
                         app.py (Streamlit SaaS)
          ┌─────────────────────────┴─────────────────────────┐
          ▼                                                   ▼
   Seller Portal (Auth)                             Customer Portal (?chat=<slug>)
   - Conversational Onboarding                      - Isolated per-seller chat UI
   - Overview Dashboard                             - Seller branding & avatar
   - AI Bot Customisation + Preview                 - Suggested questions
   - Knowledge Management (RAG)                     - Customer login / guest chat
   - Dynamic Products & Services                    - Zero access to seller data
   - Customers, Enquiries & Human Takeover
   - Wholesale Distributor Credit/ML Module
          │                                                   │
          └─────────────────────────┬─────────────────────────┘
                                    ▼
                        assistant_engine.py
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
     onboarding.py            rag_engine.py            workflows/
   - 20+ industry profiles   - PDF/XLSX/CSV/TXT       - wholesale_distributor.py
   - TF-IDF + Gemini opt.    - Per-seller chunks      - clothing.py
   - Clarification prompts   - Strict tenant filter   - manufacturing.py
                                                      - generic.py
                                    │
                                    ▼
                    db.py (Multi-Tenant SQLite: orderdesk.db)
       users · sellers · business_profiles · business_industries ·
       ai_bot_configurations · knowledge_sources · knowledge_chunks ·
       products · services · customers · conversations · messages ·
       orders · enquiries · bot_analytics · invoices · audit_log
```

---

## How to Run

```powershell
cd "c:\Users\Admin\Downloads\local project\orderdesk-ai"
pip install -r requirements.txt

# (Optional) Regenerate synthetic distributor data & retrain XGBoost model
python data_gen.py
python risk_model.py

# Launch the platform
python -m streamlit run app.py
```

### Demo Accounts
- **Demo Seller (Wholesale Distributor):** `distributor` / `orderdesk123`
- **Platform Admin:** `admin@orderdesk.ai` / `admin123`
- **New Business:** Click **✨ Register New Business** on the login screen to onboard any industry (e.g. Clothing Brand, Manufacturing, Healthcare, IT, Retail).
- **Direct Customer Chat Link:** Open `http://localhost:8501/?chat=bharat-building-materials` (or `?chat=<your-business-slug>`).

### Optional Free Google Gemini API Integration
1. Go to **Google AI Studio**: https://aistudio.google.com/apikey and create a free API key.
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=<your-key>` (never commit `.env`).
3. When `GEMINI_API_KEY` is set, `ai_service.py` uses **Google Gemini (`gemini-2.5-flash`)** with structured backend tool calling, exponential backoff retries, token tracking, and TTL caching.
4. If the key is missing, invalid, or the free-tier quota is hit (`429`), OrderDesk AI **gracefully falls back** to the built-in local conversational + semantic recommendation engine without crashing.

---

## Measured Results (Verified)

### 1. Temporal Credit Risk Model (`python risk_model.py`, Calibrated XGBoost)
- Train / Held-out Test: `747` / `250` customers (`30.8%` late rate)
- **ROC-AUC:** **0.980** (`95% CI: 0.951 – 1.000`) | **PR-AUC:** **0.958** | **Brier Score:** **0.0125**
- **Accuracy:** **0.988** (**98.8%**) at threshold `0.55` | **Precision:** **0.987** | **Recall:** **0.974** | **F1:** **0.980**

### 2. Strict 100-Message Order Parsing (`python evaluate.py`)
- **Item Precision:** **100.0%** (`132 / 132`) | **Recall:** **100.0%** (`132 / 132`) | **Payment Accuracy:** **100.0%** (`100 / 100`)

### 3. Held-Out Fairness Audit (`python fairness.py`, `n = 250`)
- **Gender:** DIR `0.97`, DPD `0.024`, FPR gap `0.008`, FNR gap `0.080`
- **Area:** DIR `0.83`, DPD `0.127`, FPR gap `0.043`, FNR gap `0.111`
