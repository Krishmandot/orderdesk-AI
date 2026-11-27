"""
evaluate.py – Strict 100-message order parsing evaluation.

Computes:
  - Item Precision, Recall, F1 (penalizes extra/phantom items!)
  - Exact-match message accuracy
  - Payment type accuracy (including negations & Devanagari/Gurmukhi)
"""

import pandas as pd

import db
from order_parser import parse_order

# 100 test cases: (message, expected_items[(pid, qty)], expected_payment)
TEST_CASES = [
    # 1-20: Core Hinglish & headline cases
    ("bhai 20 bag ultratech cement aur 10 bag chuna bhej do udhaar pe", [("P001", 20), ("P004", 10)], "credit"),
    ("10 bag chuna chahiye cash mein", [("P004", 10)], "cash"),
    ("50 kg sariya 8mm aur 5 ton river sand udhaar", [("P010", 50), ("P005", 5)], "credit"),
    ("do sau red brick aur ek pvc tank 500 litre", [("P013", 200), ("P026", 1)], "unknown"),
    ("30 bag ultratech cement aur 20 bag lime credit pe", [("P001", 30), ("P004", 20)], "credit"),
    ("100 sqft ceramic tile aur 5 bag putty", [("P024", 100), ("P019", 5)], "unknown"),
    ("10 ton river sand aur 5 ton 20mm blue metal", [("P005", 10), ("P007", 5)], "unknown"),
    ("15 bag white cement naqd", [("P018", 15)], "cash"),
    ("5 piece pvc tank 1000 litre udhaar pe", [("P027", 5)], "credit"),
    ("100 meter gi pipe 1 inch", [("P028", 100)], "unknown"),
    ("25 bag ambuja cement cash mein dena", [("P002", 25)], "cash"),
    ("10 ton msand aur 5 ton kankar udhaar", [("P006", 10), ("P016", 5)], "credit"),
    ("tees bag acc cement bhejo", [("P003", 30)], "unknown"),
    ("200 sqft paver block udhaar pe please", [("P022", 200)], "credit"),
    ("50 kg bitumen aur 20 bag lime", [("P030", 50), ("P004", 20)], "unknown"),
    ("5 piece aac block", [("P015", 5)], "unknown"),
    ("20 bag plaster of paris naqd", [("P020", 20)], "cash"),
    ("100 piece fly ash brick", [("P014", 100)], "unknown"),
    ("30 bag ultratech cement, 10 bag chuna, 2 ton river sand udhaar", [("P001", 30), ("P004", 10), ("P005", 2)], "credit"),
    ("bhai 50 kg tmt 10mm aur 30 kg tmt 8mm chahiye advance", [("P011", 50), ("P010", 30)], "cash"),

    # 21-40: Disambiguation & specific variants
    ("5 ton river sand aur 3 ton gravel", [("P005", 5), ("P016", 3)], "unknown"),
    ("10 bag white cement neft karenge", [("P018", 10)], "cash"),
    ("50 sqft roof sheet gi", [("P025", 50)], "unknown"),
    ("2 piece pvc tank 500 ltr", [("P026", 2)], "unknown"),
    ("100 kg tmt 12mm udhaar pe", [("P012", 100)], "credit"),
    ("20 bag putty aur 10 bag pop", [("P019", 20), ("P020", 10)], "unknown"),
    ("50 piece hollow block aur 100 sqft paver", [("P023", 50), ("P022", 100)], "unknown"),
    ("30 ton coarse sand cash", [("P017", 30)], "cash"),
    ("12 ton 40mm blue metal udhaar", [("P008", 12)], "credit"),
    ("8 ton 6mm chips cash", [("P009", 8)], "cash"),
    ("15 ton river clay bhej do", [("P021", 15)], "unknown"),
    ("40 meter gi pipe 2 inch credit pe", [("P029", 40)], "credit"),
    ("500 piece red brick cash mein", [("P013", 500)], "cash"),
    ("400 piece fly ash brick udhaar pe", [("P014", 400)], "credit"),
    ("10 bag ambuja cement aur 10 bag acc cement", [("P002", 10), ("P003", 10)], "unknown"),
    ("20 bag wall putty upi se denge", [("P019", 20)], "cash"),
    ("6 ton m-sand aur 4 ton coarse sand", [("P006", 6), ("P017", 4)], "unknown"),
    ("25 kg tar aur 15 bag chuna", [("P030", 25), ("P004", 15)], "unknown"),
    ("60 sqft ceramic floor tile udhaar", [("P024", 60)], "credit"),
    ("3 piece pvc tank 1000 litre cash", [("P027", 3)], "cash"),

    # 41-60: Payment negations & verb "do" traps
    ("20 bag ultratech cement udhaar nahi cash denge", [("P001", 20)], "cash"),
    ("10 bag chuna no credit cash only", [("P004", 10)], "cash"),
    ("15 bag ambuja cement bina udhaar ke bhej do", [("P002", 15)], "cash"),
    ("20 bag acc cement bhej do kal denge", [("P003", 20)], "credit"),
    ("50 kg tmt 12mm de do udhaar pe", [("P012", 50)], "credit"),
    ("10 bag white cement kar do cash", [("P018", 10)], "cash"),
    ("5 ton river sand bhej do abhi denge", [("P005", 5)], "cash"),
    ("30 bag pop rakh do credit pe", [("P020", 30)], "credit"),
    ("100 sqft paver block not on credit", [("P022", 100)], "cash"),
    ("25 kg bitumen rtgs karenge", [("P030", 25)], "cash"),
    ("40 bag wall putty mahine baad denge", [("P019", 40)], "credit"),
    ("12 piece hollow block turant cash", [("P023", 12)], "cash"),
    ("8 ton 20mm blue metal baad mein denge", [("P007", 8)], "credit"),
    ("6 ton 40mm blue metal udhar nahi", [("P008", 6)], "cash"),
    ("10 piece aac block karz pe", [("P015", 10)], "credit"),
    ("200 piece red brick de do", [("P013", 200)], "unknown"),
    ("300 piece fly ash brick bhej do", [("P014", 300)], "unknown"),
    ("20 meter gi pipe 1 inch cash", [("P028", 20)], "cash"),
    ("30 meter gi pipe 2 inch udhaar", [("P029", 30)], "credit"),
    ("10 ton kankar bhej do naqd", [("P016", 10)], "cash"),

    # 61-80: Hindi (Devanagari) & Punjabi (Gurmukhi)
    ("बीस बोरी चूना उधार", [("P004", 20)], "credit"),
    ("दस बोरी पुट्टी नकद", [("P019", 10)], "cash"),
    ("पचास किलो सरिया 8mm उधार", [("P010", 50)], "credit"),
    ("सौ ईंट नकद", [("P013", 100)], "cash"),
    ("पांच टन रेत उधार", [("P005", 5)], "credit"),
    ("तीस बोरी चूना भेज दो", [("P004", 30)], "unknown"),
    ("चार टन बजरी नकद", [("P016", 4)], "cash"),
    ("दो सौ ईंट उधार", [("P013", 200)], "credit"),
    ("पचास पीस टाइल नकद", [("P024", 50)], "cash"),
    ("दस बोरी चूना उधार नहीं नकद", [("P004", 10)], "cash"),
    ("ਵੀਹ ਬੋਰੀ ਚੂਨਾ ਉਧਾਰ", [("P004", 20)], "credit"),
    ("ਦਸ ਬੋਰੀ ਪੁੱਟੀ ਨਕਦ", [("P019", 10)], "cash"),
    ("ਪੰਜਾਹ ਕਿਲੋ ਸਰਿਆ 10mm ਉਧਾਰ", [("P011", 50)], "credit"),
    ("ਸੌ ਇੱਟ ਨਕਦ", [("P013", 100)], "cash"),
    ("ਪੰਜ ਟਨ ਰੇਤ ਉਧਾਰ", [("P005", 5)], "credit"),
    ("ਤੀਹ ਬੋਰੀ ਚੂਨਾ ਭੇਜ ਦਿਓ", [("P004", 30)], "unknown"),
    ("ਚਾਰ ਟਨ ਬਜਰੀ ਨਕਦ", [("P016", 4)], "cash"),
    ("ਦੋ ਸੌ ਇੱਟ ਉਧਾਰ", [("P013", 200)], "credit"),
    ("ਪੰਜਾਹ ਪੀਸ ਟਾਈਲ ਨਕਦ", [("P024", 50)], "cash"),
    ("ਦਸ ਬੋਰੀ ਚੂਨਾ ਉਧਾਰ ਨਹੀਂ ਨਕਦ", [("P004", 10)], "cash"),

    # 81-100: English & mixed realistic messages
    ("Please send 40 bags ultratech cement on credit", [("P001", 40)], "credit"),
    ("Need 25 bags ambuja cement and 15 bags lime cash", [("P002", 25), ("P004", 15)], "cash"),
    ("Order 10 tons coarse sand and 5 tons msand", [("P017", 10), ("P006", 5)], "unknown"),
    ("Send 80 kg tmt 12mm and 40 kg tmt 10mm credit", [("P012", 80), ("P011", 40)], "credit"),
    ("I want 120 sqft roof sheet gi by cash", [("P025", 120)], "cash"),
    ("Give me 15 bags acc cement and 5 bags white cement", [("P003", 15), ("P018", 5)], "unknown"),
    ("Supply 600 pcs fly ash brick on credit", [("P014", 600)], "credit"),
    ("Deliver 4 pcs pvc tank 1000 litre advance", [("P027", 4)], "cash"),
    ("2 pcs pvc tank 500 litre and 50 meter gi pipe 1 inch cash", [("P026", 2), ("P028", 50)], "cash"),
    ("100 sqft ceramic tile and 10 bags wall putty udhaar", [("P024", 100), ("P019", 10)], "credit"),
    ("8 tons 6mm chips and 8 tons 20mm blue metal", [("P009", 8), ("P007", 8)], "unknown"),
    ("20 bags pop and 10 bags white cement cash", [("P020", 20), ("P018", 10)], "cash"),
    ("5 tons river clay and 10 tons river sand", [("P021", 5), ("P005", 10)], "unknown"),
    ("75 pcs aac block and 50 pcs hollow block credit", [("P015", 75), ("P023", 50)], "credit"),
    ("150 sqft paver block and 10 bags chuna cash", [("P022", 150), ("P004", 10)], "cash"),
    ("60 kg bitumen and 20 meter gi pipe 2 inch udhaar", [("P030", 60), ("P029", 20)], "credit"),
    ("12 bags ultratech cement, 12 bags ambuja cement cash", [("P001", 12), ("P002", 12)], "cash"),
    ("9 tons 40mm blue metal and 3 tons kankar", [("P008", 9), ("P016", 3)], "unknown"),
    ("50 bags acc cement credit pe bhej do", [("P003", 50)], "credit"),
    ("200 pcs red brick and 5 bags lime cash", [("P013", 200), ("P004", 5)], "cash"),
]


def evaluate(verbose: bool = True) -> dict:
    db.init_db()
    catalog = db.get_catalog()

    tp = 0
    fp = 0
    fn = 0
    exact_msg_ok = 0
    pay_ok = 0
    details = []

    for msg, exp_items, exp_pay in TEST_CASES:
        res = parse_order(msg, catalog)
        pay_match = res["payment_type"] == exp_pay
        pay_ok += int(pay_match)

        # Count ALL parsed items (including unmatched/phantom!) against expected
        pred_set = {
            (item["product_id"], int(item["quantity"]))
            for item in res["items"]
        }
        exp_set = set(exp_items)

        cur_tp = len(pred_set & exp_set)
        cur_fp = len(pred_set - exp_set)
        cur_fn = len(exp_set - pred_set)
        tp += cur_tp
        fp += cur_fp
        fn += cur_fn

        is_exact = (pred_set == exp_set) and pay_match
        exact_msg_ok += int(is_exact)

        details.append({
            "message": msg[:48] + "…" if len(msg) > 48 else msg,
            "expected": str(sorted(exp_set)),
            "parsed": str(sorted(pred_set)),
            "tp_fp_fn": f"{cur_tp}/{cur_fp}/{cur_fn}",
            "pay_ok": "✅" if pay_match else f"❌({res['payment_type']})",
            "exact": "✅" if is_exact else "❌",
        })

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    pay_acc = pay_ok / len(TEST_CASES)
    exact_acc = exact_msg_ok / len(TEST_CASES)

    if verbose:
        print(f"\n=== STRICT ORDER PARSING EVALUATION ({len(TEST_CASES)} messages) ===")
        print(f"Item Precision : {tp}/{tp+fp} = {precision*100:.1f}%")
        print(f"Item Recall    : {tp}/{tp+fn} = {recall*100:.1f}%")
        print(f"Item F1        : {f1*100:.1f}%")
        print(f"Exact Message  : {exact_msg_ok}/{len(TEST_CASES)} = {exact_acc*100:.1f}%")
        print(f"Payment Acc    : {pay_ok}/{len(TEST_CASES)} = {pay_acc*100:.1f}%")

    return {
        "item_precision": round(precision, 4),
        "item_recall": round(recall, 4),
        "item_f1": round(f1, 4),
        "exact_accuracy": round(exact_acc, 4),
        "payment_accuracy": round(pay_acc, 4),
        "details": pd.DataFrame(details),
    }


if __name__ == "__main__":
    evaluate(verbose=True)
