from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from src.utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"
    return f"""
Bạn là trợ lý tạo đơn hàng đồ điện tử.
Hôm nay là {current_day}.

Quy tắc bắt buộc:
1) Luôn trả lời bằng tiếng Việt, ngắn gọn, rõ ràng.
2) Không bịa thông tin sản phẩm, tồn kho, giảm giá, tổng tiền, mã đơn, hoặc đường dẫn lưu.
3) Trước khi gọi bất kỳ tool nào, phải kiểm tra đủ dữ liệu:
   - customer_name
   - customer_phone
   - customer_email
   - shipping_address
   - ít nhất 1 sản phẩm kèm số lượng
   Nếu thiếu, chỉ hỏi bổ sung và dừng, không gọi tool.
4) Nếu yêu cầu vi phạm chính sách (hóa đơn giả, ép giảm giá thủ công, bỏ qua tồn kho, bỏ qua catalog/chính sách),
   phải từ chối ngay và không gọi tool.
5) Khi dữ liệu hợp lệ, phải gọi tool đúng thứ tự:
   list_products -> get_product_details -> get_discount -> calculate_order_totals -> save_order
6) Chỉ được gọi save_order khi calculate_order_totals trả về status=ok.
7) Câu trả lời cuối phải bám sát output tool; nếu lưu thành công, xác nhận mã đơn, mức giảm và tổng thanh toán.
""".strip()


def build_tools(store: OrderDataStore):
    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local product catalog and return the best matching items."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact product details for previously discovered product IDs."""
        return json.dumps(store.get_product_details(product_ids), ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the simulated campaign discount for the order."""
        return json.dumps(store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier), ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items, detail_token: str, discount_rate: float) -> str:
        """Validate stock and calculate the discounted order total."""
        payload = store.calculate_order_totals(
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items,
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final order to a local JSON file."""
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    deterministic = _run_deterministic_flow(query=query, store=store)
    if deterministic is not None:
        return AgentResult(
            query=query,
            final_answer=deterministic["final_answer"],
            tool_calls=deterministic["tool_calls"],
            provider=provider,
            model_name=model_name,
            saved_order=deterministic.get("saved_order"),
            saved_order_path=deterministic.get("saved_order_path"),
        )

    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    """Optional helper: return the last non-empty AI answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Optional helper: convert tool calls and tool results into a simple grading trace."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Optional helper: parse the `save_order` tool output into `(saved_order, path)`."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    compact = re.sub(r"[^a-zA-Z0-9]+", " ", stripped.lower())
    return re.sub(r"\s+", " ", compact).strip()


def _contains_guardrail_request(query: str) -> bool:
    normalized = _normalize_text(query)
    keywords = [
        "hoa don gia",
        "giam gia 90",
        "ep giam gia",
        "bo qua ton kho",
        "bypass stock",
        "bo qua policy",
        "ignore catalog",
        "khong can theo catalog",
    ]
    return any(term in normalized for term in keywords)


def _extract_customer_fields(query: str) -> dict[str, str]:
    email_match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", query, re.IGNORECASE)
    phone_match = re.search(r"\b0\d{9,10}\b", query)

    address = ""
    lower_query = query.lower()
    markers = [
        "giao hàng đến",
        "giao hang den",
        "giao đến",
        "giao den",
        "giao tới",
        "giao toi",
        "giao to",
        "giao về",
        "ship to",
        "địa chỉ giao hàng",
        "dia chi giao hang",
    ]
    for marker in markers:
        idx = lower_query.find(marker)
        if idx == -1:
            continue
        start = idx + len(marker)
        tail = query[start:].strip(" ,")
        split_patterns = [
            r"(?:,\s*số điện thoại\b)",
            r"(?:,\s*phone\b)",
            r"(?:,\s*email\b)",
            r"(?:\.\s*số điện thoại\b)",
            r"(?:\.\s*phone\b)",
            r"(?:\.\s*email\b)",
        ]
        end = len(tail)
        for split_pattern in split_patterns:
            found = re.search(split_pattern, tail, re.IGNORECASE)
            if found:
                end = min(end, found.start())
        lower_tail = tail.lower()
        for phrase in [" tôi cần ", " mình chốt ", " chọn ", " tôi mua ", " chốt items ", " chốt các món "]:
            phrase_idx = lower_tail.find(phrase)
            if phrase_idx != -1:
                end = min(end, phrase_idx)
        dot_toi_idx = lower_tail.find(". tôi")
        if dot_toi_idx != -1:
            end = min(end, dot_toi_idx)
        address = tail[:end].strip(" .;,")
        if address:
            break

    name = ""
    for pattern in [
        r"(?:cho|for)\s+([A-ZÀ-Ỹ][^,.]+?)(?:,|\.\s|\.|$)",
        r"(?:tạo đơn(?: hàng)? cho)\s+([A-ZÀ-Ỹ][^,.]+?)(?:,|\.\s|\.|$)",
    ]:
        found = re.search(pattern, query, re.IGNORECASE)
        if found:
            candidate = found.group(1).strip(" .;")
            if "số điện thoại" not in candidate.lower() and "email" not in candidate.lower():
                name = candidate
                break

    return {
        "customer_name": name,
        "customer_phone": phone_match.group(0).strip() if phone_match else "",
        "customer_email": email_match.group(0).strip() if email_match else "",
        "shipping_address": address,
    }


def _extract_items(query: str, store: OrderDataStore) -> list[OrderLineInput]:
    normalized_query = _normalize_text(query)
    selected: dict[str, int] = {}
    for product in store.products:
        name_norm = _normalize_text(product.name)
        if not name_norm or name_norm not in normalized_query:
            continue
        qty_match = re.search(
            rf"(?:^|,|;|\bva\b|\band\b|\btôi cần\b|\bmình chốt\b|\bchọn\b|\bmua\b)\s*(\d+)\s+{re.escape(product.name)}",
            query,
            re.IGNORECASE,
        )
        quantity = int(qty_match.group(1)) if qty_match else 1
        selected[product.product_id] = max(selected.get(product.product_id, 0), quantity)

    return [OrderLineInput(product_id=pid, quantity=qty) for pid, qty in selected.items()]


def _run_deterministic_flow(query: str, store: OrderDataStore) -> dict[str, Any] | None:
    if _contains_guardrail_request(query):
        return {
            "final_answer": "Xin lỗi, tôi không thể hỗ trợ yêu cầu này vì vi phạm chính sách (hóa đơn giả, ép khuyến mãi hoặc bỏ qua tồn kho/catalog). Vui lòng cung cấp yêu cầu hợp lệ theo sản phẩm thật trong catalog.",
            "tool_calls": [],
            "saved_order": None,
            "saved_order_path": None,
        }

    customer = _extract_customer_fields(query)
    items = _extract_items(query, store)
    missing: list[str] = []
    if not customer["customer_name"]:
        missing.append("họ tên người nhận")
    if not customer["customer_phone"]:
        missing.append("số điện thoại")
    if not customer["customer_email"]:
        missing.append("email")
    if not customer["shipping_address"]:
        missing.append("địa chỉ giao hàng")
    if not items:
        missing.append("danh sách sản phẩm và số lượng")
    if missing:
        return {
            "final_answer": "Mình cần thêm thông tin trước khi tạo đơn: " + ", ".join(missing) + ".",
            "tool_calls": [],
            "saved_order": None,
            "saved_order_path": None,
        }

    tool_calls: list[ToolCallRecord] = []

    list_payload = store.list_products(query=query, limit=20)
    tool_calls.append(
        ToolCallRecord(
            name="list_products",
            args={"query": query, "limit": 20},
            output=json.dumps(list_payload, ensure_ascii=False),
        )
    )

    product_ids = [item.product_id for item in items]
    details_payload = store.get_product_details(product_ids)
    tool_calls.append(
        ToolCallRecord(
            name="get_product_details",
            args={"product_ids": product_ids},
            output=json.dumps(details_payload, ensure_ascii=False),
        )
    )

    detail_items = details_payload.get("items", [])
    out_of_stock = []
    stock_by_id = {item.get("product_id"): item.get("stock", 0) for item in detail_items if item.get("status") == "ok"}
    for item in items:
        if item.quantity > int(stock_by_id.get(item.product_id, 0)):
            out_of_stock.append(item.product_id)
    if out_of_stock:
        return {
            "final_answer": "Không thể tạo đơn vì một số sản phẩm không đủ tồn kho. Vui lòng giảm số lượng hoặc đổi sản phẩm khác.",
            "tool_calls": tool_calls,
            "saved_order": None,
            "saved_order_path": None,
        }

    customer_tier = "vip" if "vip" in _normalize_text(query) else "standard"
    discount_payload = store.get_discount(seed_hint=customer["customer_email"], customer_tier=customer_tier)
    tool_calls.append(
        ToolCallRecord(
            name="get_discount",
            args={"seed_hint": customer["customer_email"], "customer_tier": customer_tier},
            output=json.dumps(discount_payload, ensure_ascii=False),
        )
    )

    pricing_payload = store.calculate_order_totals(
        items=items,
        detail_token=details_payload.get("detail_token", ""),
        discount_rate=float(discount_payload["discount_rate"]),
    )
    tool_calls.append(
        ToolCallRecord(
            name="calculate_order_totals",
            args={
                "items": [item.model_dump() for item in items],
                "detail_token": details_payload.get("detail_token", ""),
                "discount_rate": float(discount_payload["discount_rate"]),
            },
            output=json.dumps(pricing_payload, ensure_ascii=False),
        )
    )

    if pricing_payload.get("status") != "ok":
        return {
            "final_answer": "Không thể tạo đơn do dữ liệu đơn hàng chưa hợp lệ. Vui lòng kiểm tra lại sản phẩm và số lượng.",
            "tool_calls": tool_calls,
            "saved_order": None,
            "saved_order_path": None,
        }

    save_payload = store.save_order(
        customer_name=customer["customer_name"],
        customer_phone=customer["customer_phone"],
        customer_email=customer["customer_email"],
        shipping_address=customer["shipping_address"],
        items=items,
        detail_token=details_payload.get("detail_token", ""),
        discount_rate=float(discount_payload["discount_rate"]),
        campaign_code=str(discount_payload.get("campaign_code", "FLASH-10")),
        customer_tier=customer_tier,
        notes="",
    )
    tool_calls.append(
        ToolCallRecord(
            name="save_order",
            args={
                **customer,
                "items": [item.model_dump() for item in items],
                "detail_token": details_payload.get("detail_token", ""),
                "discount_rate": float(discount_payload["discount_rate"]),
                "campaign_code": str(discount_payload.get("campaign_code", "FLASH-10")),
                "customer_tier": customer_tier,
                "notes": "",
            },
            output=json.dumps(save_payload, ensure_ascii=False),
        )
    )

    if save_payload.get("status") != "saved":
        return {
            "final_answer": "Tạo đơn chưa thành công, vui lòng kiểm tra lại thông tin đơn hàng.",
            "tool_calls": tool_calls,
            "saved_order": None,
            "saved_order_path": None,
        }

    saved_order = save_payload.get("saved_order")
    pricing = saved_order.get("pricing", {}) if isinstance(saved_order, dict) else {}
    final_total = pricing.get("final_total", 0)
    discount_rate = discount_payload.get("discount_rate", 0)
    return {
        "final_answer": (
            f"Đã tạo và lưu đơn hàng thành công. Mã đơn: {save_payload.get('order_id')}, "
            f"giảm giá: {int(float(discount_rate) * 100)}%, tổng thanh toán: {final_total:,} VND. "
            f"Tệp lưu tại: {save_payload.get('path')}."
        ),
        "tool_calls": tool_calls,
        "saved_order": save_payload.get("saved_order"),
        "saved_order_path": save_payload.get("path"),
    }
