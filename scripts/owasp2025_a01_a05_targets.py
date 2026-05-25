"""
OWASP Top 10:2025 — tập CWE cho A01–A05 (ngữ cảnh Java).

`OWASP2025_A01` … `OWASP2025_A05` giữ **đầy đủ** map lý thuyết từ OWASP.
`TARGET_CWES_OWASP2025_JAVA` là **tập con thực tế**: hiện giữ các CWE có
**`merged_vuln_samples` ≥ 300** trong `reports/owasp2025_merged_cwe_samples.csv`
(sau bước merge; xem `scripts/report_merged_cwe_samples.py`). Đổi tiền xử lý / dữ liệu
→ chạy lại báo cáo merged và cập nhật tập này nếu cần.

Dùng chung cho filter_all_cwes, build_juliet_labels, build_sard_labels.
"""

from __future__ import annotations

# ── A01:2025 Broken Access Control ─────────────────────────────────
OWASP2025_A01: frozenset[str] = frozenset({
    "22", "23", "36", "59", "61", "65",
    "200", "201", "219", "276", "281", "282", "283", "284", "285",
    "352", "359", "377", "379", "402", "424", "425", "441", "497",
    "538", "540", "548", "552", "566", "601", "615", "639", "668",
    "732", "749", "862", "863", "918", "922", "1275",
})

# ── A02:2025 Security Misconfiguration (Java; không ASP.NET) ─────
OWASP2025_A02: frozenset[str] = frozenset({
    "5", "15", "16", "260", "315", "489", "526", "547", "611", "614",
    "776", "942", "1004",
})

# ── A03:2025 Software Supply Chain Failures ───────────────────────
OWASP2025_A03: frozenset[str] = frozenset({
    "447", "1035", "1104", "1329", "1357", "1395",
})

# ── A04:2025 Cryptographic Failures ────────────────────────────────
OWASP2025_A04: frozenset[str] = frozenset({
    "261", "296", "319", "320", "321", "322", "323", "324", "325", "326",
    "327", "328", "329", "330", "331", "332", "334", "335", "336", "337",
    "338", "340", "342", "347", "523", "757", "759", "760", "780", "916",
    "1240", "1241",
})

# ── A05:2025 Injection (+ 81, 134 giữ tương thích Juliet/SARD cũ) ─
OWASP2025_A05: frozenset[str] = frozenset({
    "20", "74", "76", "77", "78", "79", "80", "81", "83", "86", "88", "89",
    "90", "91", "93", "94", "95", "96", "97", "98", "99",
    "103", "104", "112", "113", "114", "115", "116", "129", "134", "159",
    "470", "493", "500", "564", "610", "643", "644", "917",
})

# 11 CWE — lọc theo merged_vuln_samples >= 300 (báo cáo sau bước 5).
TARGET_CWES_OWASP2025_JAVA: frozenset[str] = frozenset({
    "15", "23", "36", "78", "80", "89", "113", "129", "134", "470", "643",
})


def _build_cwe_to_owasp() -> dict[str, str]:
    m: dict[str, str] = {}
    for c in OWASP2025_A01:
        m[c] = "A01_2025"
    for c in OWASP2025_A02:
        m[c] = "A02_2025"
    for c in OWASP2025_A03:
        m[c] = "A03_2025"
    for c in OWASP2025_A04:
        m[c] = "A04_2025"
    for c in OWASP2025_A05:
        m[c] = "A05_2025"
    return m


CWE_TO_OWASP_2025: dict[str, str] = _build_cwe_to_owasp()

# Giữ tên class cũ (14 lớp) cho các CWE đã dùng trong pipeline ban đầu
LEGACY_CWE_TO_CLASS: dict[str, str] = {
    "89": "sql_injection", "564": "sql_injection",
    "79": "xss", "80": "xss", "81": "xss", "83": "xss",
    "78": "command_injection", "88": "command_injection",
    "90": "ldap_injection",
    "643": "xpath_injection",
    "113": "http_splitting",
    "134": "format_string",
    "601": "open_redirect",
    "327": "weak_crypto", "328": "weak_crypto", "325": "weak_crypto",
    "329": "weak_crypto", "338": "weak_crypto", "336": "weak_crypto",
    "759": "weak_crypto", "760": "weak_crypto",
    "259": "hardcoded_cred", "256": "hardcoded_cred", "321": "hardcoded_cred",
    "319": "cleartext_transmission", "523": "cleartext_transmission",
    "15": "external_config",
    "506": "malicious_code", "510": "malicious_code", "511": "malicious_code",
}


def vuln_class_for_cwe(cwe: str) -> str:
    """Một CWE → một chuỗi class (legacy nếu có, không thì cwe_<id>)."""
    s = str(cwe).strip()
    if not s.isdigit():
        return f"cwe_{s}"
    norm = str(int(s))
    return LEGACY_CWE_TO_CLASS.get(norm, f"cwe_{norm}")


def build_class_to_id() -> dict[str, int]:
    """safe=0; các vuln_class từ TARGET, sắp xếp ổn định."""
    vuln = sorted({vuln_class_for_cwe(c) for c in TARGET_CWES_OWASP2025_JAVA})
    out: dict[str, int] = {"safe": 0}
    for i, vc in enumerate(vuln, start=1):
        out[vc] = i
    return out


# ── Preset 14 lớp (đồ án cũ, không dùng OWASP 2025 đầy đủ) ─────────
TARGET_CWES_LEGACY_14: frozenset[str] = frozenset({
    "89", "564", "79", "80", "81", "83", "78", "90", "643", "113",
    "134", "601", "88",
    "327", "328", "325", "329", "338", "336", "759", "760",
    "259", "256", "321", "319", "523",
    "15",
    "506", "510", "511",
})

CWE_TO_OWASP_LEGACY: dict[str, str] = {
    "89": "A05_2025", "564": "A05_2025",
    "79": "A05_2025", "80": "A05_2025", "81": "A05_2025", "83": "A05_2025",
    "78": "A05_2025", "90": "A05_2025", "643": "A05_2025", "113": "A05_2025",
    "134": "A05_2025", "601": "A05_2025", "88": "A05_2025",
    "327": "A04_2025", "328": "A04_2025", "325": "A04_2025", "329": "A04_2025",
    "338": "A04_2025", "336": "A04_2025", "759": "A04_2025", "760": "A04_2025",
    "259": "A04_2025", "256": "A04_2025", "321": "A04_2025",
    "319": "A04_2025", "523": "A04_2025",
    "15": "A02_2025",
    "506": "A08_2025", "510": "A08_2025", "511": "A08_2025",
}


def legacy_vuln_class_for_cwe(cwe: str) -> str:
    c = cwe
    if c in LEGACY_CWE_TO_CLASS:
        return LEGACY_CWE_TO_CLASS[c]
    if c.isdigit():
        cn = str(int(c))
        if cn in LEGACY_CWE_TO_CLASS:
            return LEGACY_CWE_TO_CLASS[cn]
    return "unknown"


def build_class_to_id_legacy() -> dict[str, int]:
    return {
        "safe": 0,
        "sql_injection": 1, "xss": 2, "command_injection": 3,
        "ldap_injection": 4, "xpath_injection": 5, "http_splitting": 6,
        "format_string": 7, "open_redirect": 8,
        "weak_crypto": 9, "hardcoded_cred": 10, "cleartext_transmission": 11,
        "external_config": 12, "malicious_code": 13,
    }
