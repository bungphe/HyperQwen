#!/usr/bin/env python3
"""
Mã nguồn ví dụ: Bên thứ 3 (KLAIM / Hermes Mini / Hệ thống ngoài) 
định nghĩa Skill của riêng họ và gửi đến Qwen3.8-27B (RTX 3090) để mô hình tự động gọi.
"""

import urllib.request
import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

API_URL = "http://localhost:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"

# ==============================================================================
# 1. BÊN THỨ 3 ĐỊNH NGHĨA CÁC SKILLS/TOOLS CỦA RIÊNG HỌ (OpenAI Function Schema)
# ==============================================================================
KLAIM_EXTERNAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_insurance_policy",
            "description": "Tra cứu thông tin chi tiết hợp đồng bảo hiểm từ cơ sở dữ liệu KLAIM Core.",
            "parameters": {
                "type": "object",
                "properties": {
                    "policy_number": {
                        "type": "string",
                        "description": "Mã số hợp đồng hoặc số GCNBH, ví dụ: 'HD-BV-2026-8899'"
                    }
                },
                "required": ["policy_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_claim_history",
            "description": "Lấy lịch sử các lần yêu cầu bồi thường và số tiền đã chi trả của khách hàng.",
            "parameters": {
                "type": "object",
                "properties": {
                    "insured_id": {
                        "type": "string",
                        "description": "Mã định danh người được bảo hiểm, ví dụ: 'NDBH_09876'"
                    },
                    "year": {
                        "type": "integer",
                        "description": "Năm cần tra cứu (ví dụ: 2026)"
                    }
                },
                "required": ["insured_id"]
            }
        }
    }
]

# ==============================================================================
# 2. HÀM XỬ LÝ NỘI BỘ CỦA BÊN THỨ 3 (Mock KLAIM Database/Service)
# ==============================================================================
def mock_klaim_db_execute(tool_name: str, arguments: dict) -> str:
    """Giả lập hàm thực thi phía backend của KLAIM khi AI yêu cầu"""
    if tool_name == "lookup_insurance_policy":
        policy_no = arguments.get("policy_number")
        return json.dumps({
            "status": "SUCCESS",
            "policy_number": policy_no,
            "product_name": "Bảo Việt An Gia (Gói Vàng)",
            "effective_date": "2026-01-01",
            "expiry_date": "2026-12-31",
            "insured_id": "NDBH_09876",
            "insured_name": "Nguyễn Văn A",
            "inpatient_limit_vnd": 300000000,
            "outpatient_limit_vnd": 10000000,
            "dental_limit_vnd": 5000000
        }, ensure_ascii=False)
    
    elif tool_name == "check_claim_history":
        insured_id = arguments.get("insured_id")
        return json.dumps({
            "status": "SUCCESS",
            "insured_id": insured_id,
            "total_claims_count": 2,
            "claims": [
                {"claim_id": "CLM-01", "date": "2026-03-15", "amount_paid_vnd": 2500000, "reason": "Khám ngoại trú viêm họng"},
                {"claim_id": "CLM-02", "date": "2026-05-20", "amount_paid_vnd": 1800000, "reason": "Nha khoa trám răng"}
            ],
            "remaining_outpatient_vnd": 7500000,
            "remaining_dental_vnd": 3200000
        }, ensure_ascii=False)
    
    return json.dumps({"error": f"Tool {tool_name} không tồn tại"})

# ==============================================================================
# 3. QUY TRÌNH GIAO TIẾP 2 CHIỀU (Round-trip Tool Calling)
# ==============================================================================
def call_qwen_with_tools(messages, tools):
    """Gửi request tới Qwen3.8-27B kèm danh sách Tools"""
    payload = {
        "model": "qwen3.8-27b",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.2,
        "max_tokens": 1024
    }
    
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
    )
    
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))

def main():
    print("=" * 75)
    print("🚀 DEMO: BÊN THỨ 3 (KLAIM BACKEND) GỌI QWEN3.8-27B ĐỂ SỬ DỤNG SKILLS")
    print("=" * 75)

    user_query = "Tôi muốn kiểm tra quyền lợi còn lại và lịch sử bồi thường của hợp đồng 'HD-BV-2026-8899'."
    print(f"\n👤 Cán bộ bồi thường hỏi: \"{user_query}\"\n")

    conversation = [
        {
            "role": "system", 
            "content": "Bạn là trợ lý nghiệp vụ KLAIM, hỗ trợ tra cứu và tóm tắt hồ sơ bồi thường cho cán bộ bảo hiểm. Hãy sử dụng các công cụ được cung cấp khi cần thông tin."
        },
        {"role": "user", "content": user_query}
    ]

    iteration = 0
    max_iterations = 5

    while iteration < max_iterations:
        iteration += 1
        print(f"\n📡 [Lượt {iteration}]: Gửi hội thoại và Tools tới Qwen3.8...")
        response_data = call_qwen_with_tools(conversation, KLAIM_EXTERNAL_TOOLS)
        choice = response_data["choices"][0]["message"]
        tool_calls = choice.get("tool_calls", [])

        if not tool_calls:
            # Không cần gọi tool nữa -> đã có câu trả lời cuối cùng
            final_content = choice.get("content", "")
            print("\n" + "=" * 75)
            print("🤖 QWEN3.8-27B TỔNG HỢP KẾT QUẢ CHO CÁN BỘ BẢO HIỂM:")
            print("=" * 75)
            print(final_content)
            print("=" * 75)
            return

        print(f"\n🧠 Qwen3.8 phân tích và yêu cầu gọi {len(tool_calls)} Skill(s):")
        conversation.append(choice)

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args_raw = tc["function"]["arguments"]
            fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
            print(f"   ⚙️ [Gọi Tool]: '{fn_name}' với tham số: {fn_args}")

            # Phía KLAIM Backend thực thi
            tool_result = mock_klaim_db_execute(fn_name, fn_args)
            print(f"   📥 [Kết quả DB]: {tool_result[:120]}...")

            conversation.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": fn_name,
                "content": tool_result
            })

if __name__ == "__main__":
    main()
