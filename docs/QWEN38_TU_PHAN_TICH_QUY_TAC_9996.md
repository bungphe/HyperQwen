## 🧠 Quá trình suy luận (Reasoning)

We need answer in Vietnamese. User asks: "Dưới đây là toàn văn các Chương Quy tắc Bảo hiểm Sức khỏe Doanh nghiệp Ưu Việt (Quyết định số 9996/QĐ-BHBV): ... Hãy đọc toàn bộ văn bản trên và viết trực tiếp một Báo cáo Phân tích Chuyên sâu toàn diện (gồm: Cấu trúc sản phẩm, Quyền lợi cốt lõi, Điểm loại trừ, Thời gian chờ theo quy mô doanh nghiệp, Lưu ý giám định bồi thường)."

We need produce a comprehensive analysis report in Markdown, direct, structured, concise but thorough. Need read provided text. Need likely include: product structure, core benefits, exclusions, waiting periods by enterprise size, claims/underwriting notes. Need be careful with OCR errors? We can correct obvious typos? The report should be based on text. Need maybe mention that source is OCR and some terms may have typos, but analysis uses intended meaning. Need include details: Quy tắc 9996, Bảo hiểm Bảo Việt, effective date? It says issued 25/09/2025. Product: Bảo hiểm Sức khỏe Doanh nghiệp Ưu Việt. Structure: Chapter 1 definitions, Chapter 2 scope: Part I accident insurance (mandatory I, II? Actually says Quyền lợi I và II là quyền lợi bắt buộc tham gia under accident? Let's inspect: PHẦN I. BẢO HIỂM TAI NẠN: includes I. Tử vong, thương tật vĩnh viễn do tai nạn; II. Chi phí y tế do tai nạn; III. Trợ cấp mất giảm thu nhập/trợ cấp lương...; IV. Vận chuyển cấp cứu khẩn cấp bằng đường hàng không do tai nạn (only if at least one of I, II, III). It says "Quyền lợi I và II là quyền lợi bắt buộc tham gia." likely for accident part. For health part: "Quyền lợi II là quyền lợi bắt buộc tham gia nếu chọn tham gia một trong các quyền lợi bảo hiểm bổ sung từ 1 đến 4." Health part: I. Bảo hiểm sinh mạng; II. Điều trị nội trú do bệnh, thai sản; III. Quyền lợi bảo hiểm bổ sung (1 outpatient, 2 dental comprehensive, 3 income loss, 4 air ambulance). Need clarify.

Need include definitions important: doctor, hospital, outpatient, inpatient, day treatment, emergency, accident, pregnancy complications, pre-existing, special diseases, waiting period, etc.

Need analyze product structure: two main parts: accident and health. Accident: death/PTP, medical expenses, income loss, air ambulance. Health: life, inpatient disease/pregnancy, optional outpatient/dental/income/air ambulance. Also corporate group features: employees and dependents, auto add/remove, salary changes, promotion, waiting periods by size (<50 vs >=50), claims procedures, guarantee, etc.

Need "Lưu ý giám định bồi thường": key points: eligibility, waiting period, pre-existing/special diseases, 37 excluded first 365 days, dental restrictions, cosmetic, mental, STD, congenital, experimental, home care, telemedicine, unlicensed clinics, non-compliant documents, accident causation, alcohol/drug, traffic law, intentional, war/terror, sports, pregnancy, childbirth, day treatment vs inpatient, diagnostic-only not inpatient, pre-admission 30 days, post-discharge 30 days, home nurse 30 days, ambulance road only, air ambulance optional, cost reasonableness, original invoices, no retail receipts, package C-section special for certain hospitals, income loss requires HR confirmation no salary, wage at event time, monthly reporting before 15th, premium payment, contract termination, data privacy, dispute.

Need maybe include tables.

Need ensure not overstate. Need maybe mention "Quy tắc 9996" and "Bảo hiểm Bảo Việt". Need maybe note OCR errors: "chỉ phí" = chi phí, "bào hiểm" = bảo hiểm, "bắc sĩ" = bác sĩ, etc. But user wants direct report, not meta. Could include "Ghi chú nguồn" small.

Need produce final in Vietnamese, Markdown.

Let's plan structure:

Title: BÁO CÁO PHÂN TÍCH CHUYÊN SÂU — QUY TẮC 9996: BẢO HIỂM SỨC KHỎE DOANH NGHIỆP ƯU VIỆT

1. Tổng quan sản phẩm
- Issuer, decision, nature: group health insurance for enterprises, employees and dependents, territory Vietnam, 1 year or less, VND, etc.
- Main risk coverage: accident + health (life, inpatient, optional outpatient/dental/income/air ambulance).
- Key principles: actual, customary, reasonable costs; max sum insured; sub-limits; waiting periods; exclusions.

2. Cấu trúc sản phẩm
- Chapter structure.
- Beneficiary structure: Bên mua (enterprise), NĐBH (employees, dependents), beneficiaries.
- Eligibility: employees with labor contract; dependents: spouse, parents under 66 (to 70 if renewal?), children 1-18 or 24 if long-term study unmarried; age 12 months to <66, possible 15 days to <1 and >65 case-by-case; conditions no mental illness, no cancer first year, no PTP >=80% first year, no inpatient special disease first year, legal residence not leave >180 days.
- Registration: initial at start; mid-term additions limited; dependents only if employee insured and same/lower program; monthly reporting before 15th; auto add/remove; high salary/STBH threshold: salary <140m/month or death/PTP STBH <4.2bn; above requires written confirmation.
- Contract terms: 1 year or less; short-term premium options; changes only at renewal except promotion; termination refund 80/100/70 depending; premium default and reinstatement.

3. Quyền lợi cốt lõi
A. Bảo hiểm tai nạn (mandatory I & II? Need state: Quyền lợi I và II bắt buộc; III optional? IV conditional)
- I Death/PTP due accident: table rates; 50% for stiff fingers/feet except thumb/index/big toe; multiple injuries same body part not exceed part; death within 104 weeks after PTP paid -> difference; total <=100% STBH; aggravated by pre-existing/untimely treatment -> pay as normal healthy; pregnancy -> normal non-pregnant; fetal/pregnancy complications excluded; multiple benefits highest.
- II Medical expenses accident: actual reasonable inpatient/outpatient, drugs, medical supplies, emergency transport road (excl air and rescue company) within limit.
- III Income loss/allowance during treatment accident: daily amount, based on actual rest days with doctor and HR, only if employer not pay salary; formula max limit/days insured * actual days or monthly salary/30*days; includes weekends/holidays; salary at event time; no OT/bonus.
- IV Air ambulance accident: optional if