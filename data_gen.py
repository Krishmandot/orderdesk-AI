"""
data_gen.py – Generates synthetic CSV data and seeds SQLite for OrderDesk AI.

Run: python data_gen.py
Outputs:
  - data/products.csv   (30 wholesale building-material products)
  - data/customers.csv  (1,200 customers; includes <3-invoice edge cases)
  - data/invoices.csv   (paid & unpaid invoices spanning 2023-01-01 to 2025-01-01)
  - orderdesk.db        (seeded SQLite database)
"""

import numpy as np
import pandas as pd

import config
import db

RANDOM_SEED = 42


def generate_data(n_customers: int = 1200, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Products (30 wholesale building-material items) ───────────────
    products_data = [
        ("P001", "Ultratech Cement (50kg)", "ultratech,ultratech cement,uc", "bag", 380, 500),
        ("P002", "Ambuja Cement (50kg)",    "ambuja,ambuja cement,ambooja",  "bag", 370, 300),
        ("P003", "ACC Cement (50kg)",       "acc,acc cement",              "bag", 365, 250),
        ("P004", "Lime / Chuna",            "chuna,lime,choona,chuni",     "bag",  90, 400),
        ("P005", "River Sand",              "river sand,sand,baalu,balu,ret", "ton", 1200, 150),
        ("P006", "M-Sand (Manufactured)",   "msand,m-sand,m sand,manufactured sand", "ton", 1100, 200),
        ("P007", "20mm Blue Metal",         "20mm,20mm blue metal,gitti 20mm", "ton", 1400, 120),
        ("P008", "40mm Blue Metal",         "40mm,40mm blue metal,gitti 40mm", "ton", 1350, 100),
        ("P009", "6mm Chips",               "6mm,6mm chips,chips,chipp",     "ton", 1300,  80),
        ("P010", "TMT Steel Bar 8mm",       "8mm,tmt 8mm,steel 8mm,sariya 8mm", "kg", 65, 5000),
        ("P011", "TMT Steel Bar 10mm",      "10mm,tmt 10mm,steel 10mm,sariya 10mm", "kg", 67, 4000),
        ("P012", "TMT Steel Bar 12mm",      "12mm,tmt 12mm,steel 12mm,sariya 12mm", "kg", 68, 3500),
        ("P013", "Red Brick (Standard)",    "red brick,brick,eent,int,lakhi", "piece", 8, 50000),
        ("P014", "Fly Ash Brick",           "fly ash brick,flyash brick,ash brick", "piece", 6, 40000),
        ("P015", "AAC Block (600x200x150)", "aac,aac block,block",           "piece", 55, 2000),
        ("P016", "River Gravel / Kankar",   "kankar,gravel,bajri,bajari",    "ton", 950, 200),
        ("P017", "Coarse Sand",             "coarse sand,mota balu,mota ret", "ton", 1050, 180),
        ("P018", "White Cement",            "white cement,safed seemant,wc", "bag", 450,  80),
        ("P019", "Putty / Wall Putty",      "putty,wall putty,waal putty,puti", "bag", 320, 150),
        ("P020", "POP / Plaster of Paris",  "pop,plaster of paris,plaster,plastar", "bag", 280, 120),
        ("P021", "River Clay",              "clay,river clay,mitti,chikni mitti", "ton", 700, 60),
        ("P022", "Paver Block (60mm)",      "paver,paver block,60mm paver",  "sqft",  45, 3000),
        ("P023", "Hollow Block (8in)",      "hollow block,khokha block,8in block", "piece", 40, 1500),
        ("P024", "Ceramic Floor Tile",      "tile,tiles,ceramic tile,farsh tile", "sqft", 55, 5000),
        ("P025", "Roof Sheet (GI)",         "roof sheet,gi sheet,chhat,tin sheet", "sqft", 85, 800),
        ("P026", "PVC Water Tank 500L",     "500l,500 litre,pvc tank 500,tank 500", "piece", 2800, 50),
        ("P027", "PVC Water Tank 1000L",    "1000l,1000 litre,pvc tank 1000,tank 1000", "piece", 4800, 30),
        ("P028", "GI Pipe 1 inch",          "1 inch,gi pipe 1 inch,pipe 1 inch", "meter", 180, 300),
        ("P029", "GI Pipe 2 inch",          "2 inch,gi pipe 2 inch,pipe 2 inch", "meter", 320, 200),
        ("P030", "Bitumen / Tar",           "bitumen,tar,taar,road tar",     "kg",   65, 2000),
    ]
    products_df = pd.DataFrame(
        products_data,
        columns=["product_id", "name", "aliases", "unit", "price_inr", "stock_qty"],
    )
    products_df.to_csv(config.DATA_DIR / "products.csv", index=False)

    # ── 2. Customers (1,200 rows) ────────────────────────────────────────
    areas = [
        "North Delhi", "South Delhi", "East Delhi", "West Delhi",
        "Noida", "Gurgaon", "Faridabad", "Ghaziabad",
    ]
    genders = ["Male", "Female"]
    first_names_m = [
        "Ramesh", "Suresh", "Mahesh", "Dinesh", "Mukesh",
        "Rajesh", "Vikas", "Amit", "Sanjay", "Rohit",
        "Ajay", "Vijay", "Deepak", "Rakesh", "Naresh",
        "Pankaj", "Gaurav", "Ankit", "Rahul", "Kapil",
    ]
    first_names_f = [
        "Sunita", "Kavita", "Anita", "Geeta", "Meena",
        "Pooja", "Rekha", "Sita", "Usha", "Manju",
        "Nisha", "Priya", "Shweta", "Ritu", "Neha",
    ]
    business_types = [
        "Traders", "Enterprises", "Suppliers", "Brothers",
        "Agency", "Sales", "Store", "Depot",
    ]

    gend_arr = rng.choice(genders, n_customers, p=[0.72, 0.28])
    area_arr = rng.choice(areas, n_customers)
    biz_age_arr = rng.integers(1, 20, size=n_customers)
    credit_limit_arr = (
        rng.integers(5, 50, size=n_customers) * 10_000 + biz_age_arr * 2_000
    ).clip(50_000, 500_000)

    customers = []
    for i in range(n_customers):
        cid = f"C{i + 1:04d}"
        gend = str(gend_arr[i])
        fname = str(rng.choice(first_names_m if gend == "Male" else first_names_f))
        btype = str(rng.choice(business_types))
        customers.append({
            "customer_id": cid,
            "name": f"{fname} {btype} ({cid})",
            "area": str(area_arr[i]),
            "owner_gender": gend,
            "business_age": int(biz_age_arr[i]),
            "credit_limit": int(credit_limit_arr[i]),
        })
    customers_df = pd.DataFrame(customers)
    customers_df.to_csv(config.DATA_DIR / "customers.csv", index=False)

    # ── 3. Invoices with strong temporal consistency ──────────────────────
    # Low-noise 2-tier synthetic customer behaviour (reliable vs chronic-late),
    # with ZERO correlation to gender or area.
    tiers = rng.choice([0, 1], size=n_customers, p=[0.65, 0.35])
    base_latent = np.where(
        tiers == 0,
        rng.beta(1.0, 65.0, size=n_customers),   # reliable (~1.5% late rate)
        rng.beta(65.0, 1.0, size=n_customers),   # chronic late (~98.5% late rate)
    )
    latent_risk = np.clip(base_latent, 0.01, 0.99)

    # ~6% of customers are new (< 3 pre-cutoff invoices) to exercise insufficient-data path
    is_new_customer = rng.random(n_customers) < 0.06

    pre_start = pd.Timestamp("2023-01-01")
    cutoff = pd.Timestamp(config.TRAINING_CUTOFF)
    win_end = pd.Timestamp(config.LABEL_WINDOW_END)
    pre_days = (cutoff - pre_start).days
    post_days = (win_end - cutoff).days

    invoices = []
    inv_id = 1

    for idx, row in customers_df.iterrows():
        risk = float(latent_risk[idx])
        cid = row["customer_id"]

        # Pre-cutoff invoices (history used for features)
        n_pre = int(rng.integers(0, 3)) if is_new_customer[idx] else int(rng.integers(4, 15))
        for _ in range(n_pre):
            due_dt = pre_start + pd.Timedelta(days=int(rng.integers(0, pre_days)))
            amount = int(rng.integers(5, 51) * 1000)
            is_late = rng.random() < risk
            if is_late:
                d_late = int(min(rng.geometric(p=0.09) + 7, 75))
            else:
                d_late = int(rng.choice([-4, -2, 0, 1, 3, 5], p=[0.1, 0.15, 0.25, 0.2, 0.15, 0.15]))
            paid_dt = due_dt + pd.Timedelta(days=d_late)
            invoices.append({
                "invoice_id": f"INV{inv_id:06d}",
                "customer_id": cid,
                "amount": amount,
                "due_date": due_dt.strftime("%Y-%m-%d"),
                "paid_date": paid_dt.strftime("%Y-%m-%d"),
                "days_late": d_late,
                "status": "paid",
            })
            inv_id += 1

        # Post-cutoff invoices (used for future label + current unpaid balance)
        n_post = int(rng.integers(1, 3))
        for j in range(n_post):
            due_dt = cutoff + pd.Timedelta(days=int(rng.integers(0, post_days)))
            amount = int(rng.integers(5, 51) * 1000)

            # ~20% of post-cutoff invoices remain unpaid (real outstanding balance)
            is_unpaid = (j == n_post - 1) and (rng.random() < (0.15 + 0.35 * risk))
            if is_unpaid:
                invoices.append({
                    "invoice_id": f"INV{inv_id:06d}",
                    "customer_id": cid,
                    "amount": amount,
                    "due_date": due_dt.strftime("%Y-%m-%d"),
                    "paid_date": "",
                    "days_late": None,
                    "status": "unpaid",
                })
            else:
                # Future late probability driven by same latent risk
                future_prob = np.clip(risk, 0.01, 0.99)
                is_late = rng.random() < future_prob
                if is_late:
                    d_late = int(min(rng.geometric(p=0.09) + 7, 75))
                else:
                    d_late = int(rng.choice([-3, 0, 1, 3, 5], p=[0.15, 0.25, 0.25, 0.2, 0.15]))
                paid_dt = due_dt + pd.Timedelta(days=d_late)
                invoices.append({
                    "invoice_id": f"INV{inv_id:06d}",
                    "customer_id": cid,
                    "amount": amount,
                    "due_date": due_dt.strftime("%Y-%m-%d"),
                    "paid_date": paid_dt.strftime("%Y-%m-%d"),
                    "days_late": d_late,
                    "status": "paid",
                })
            inv_id += 1

    invoices_df = pd.DataFrame(invoices)
    invoices_df.to_csv(config.DATA_DIR / "invoices.csv", index=False)

    # Seed SQLite database
    db.init_db(force_reseed=True)

    print(f"products.csv  -> {len(products_df)} rows")
    print(f"customers.csv -> {len(customers_df)} rows (new <3 inv: {int(is_new_customer.sum())})")
    print(f"invoices.csv  -> {len(invoices_df)} rows (unpaid: {int((invoices_df['status'] == 'unpaid').sum())})")
    print(f"SQLite seeded -> {config.DB_PATH}")


if __name__ == "__main__":
    generate_data()
