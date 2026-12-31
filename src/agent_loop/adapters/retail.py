"""Only successful retail write receipts contribute to reported amounts."""
import json
import re
from collections import Counter
from decimal import Decimal


def money(value):
    return Decimal(str(value)).quantize(Decimal("0.01"))


def summary(writes):
    lines = []
    refunds = Decimal(0)
    count = 0
    for key, reply in writes.items():
        name, args = json.loads(key)
        try:
            order = json.loads(reply.content, parse_float=Decimal)
        except ValueError:
            order = {}
        if not isinstance(order, dict):
            order = {}
        oid = args.get("order_id", "Account")
        items = order.get("items") or []
        status = order.get("status", "change recorded")
        line = f"{oid}: {status}."
        if name == "return_delivered_order_items" and status == "return requested":
            remaining = Counter(order.get("return_items") or args["item_ids"])
            amount = Decimal(0)
            for item in items:
                if remaining[item["item_id"]] > 0:
                    remaining[item["item_id"]] -= 1
                    amount += money(item["price"])
            if not +remaining and amount:
                line += f" Pending refund ${amount:,.2f} after return."
                refunds += amount
                count += 1
            line += " Follow the return instructions in your email."
        elif name == "exchange_delivered_order_items" and status == "exchange requested":
            delta = order.get("exchange_price_difference")
            if delta is not None:
                line += f" Expected {'charge' if delta > 0 else 'refund'} ${abs(money(delta)):,.2f}."
            line += " Exchange pending. Follow the return instructions in your email."
        elif name in ("cancel_pending_order", "modify_pending_order_items"):
            history = order.get("payment_history") or []
            if name == "modify_pending_order_items" and items:
                total = sum(money(item["price"]) for item in items)
                line += f" New order total ${total:,.2f}."
            if history and history[-1]["transaction_type"] == "refund":
                amount = money(history[-1]["amount"])
                line += f" Refund recorded ${amount:,.2f}."
                refunds += amount
                count += 1
        lines.append(line)
    if count > 1:
        lines.append(f"Total recorded and pending refunds: ${refunds:,.2f}.")
    return "\n".join(lines)


def unsafe_question(text):
    text = re.sub(r"\b(?:nothing|no (?:changes?|orders?|requests?)) (?:has|have) been \w+", "", text, flags=re.I)
    return bool(re.search(
        r"\b(?:has|have|i.ve|we.ve|was|is being|i just|i|we)\s+(?:been\s+)?(?:successfully\s+)?"
        r"(?:submitted|processed|issued|credited|changed|modified|updated|confirmed|"
        r"cancelled|canceled|refunded|completed|placed|initiated|done)\b|"
        r"\b(?:all set|already submitted|refund is on its way)\b|^(?:done|submitted|confirmed)\b|"
        r"已(?:提交|完成|修改|申请|退款|取消)", text, re.I))
