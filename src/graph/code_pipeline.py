"""
Chuẩn bị mã nguồn Java cho Joern (materialize compilation unit).

Không còn tree-sitter / slice trong Python — CPG lấy từ Joern, xem `scripts/joern/README.md`.
"""

from __future__ import annotations


def materialize_java_unit(sample_id: str, code: str, *, package_line: str = "") -> str:
    """
    Một file .java cho Joern từ snippet / method (không phải cả file nguồn).

    Bọc trong `public class _Joern_<sample_id>` vì snippet thường không phải compilation unit hợp lệ.
    """
    safe = "".join(c if c.isalnum() or c == "_" else "_" for c in sample_id)[:120]
    cls = f"_Joern_{safe}"
    pkg = f"{package_line}\n" if package_line else ""
    return f"""{pkg}public class {cls} {{
{code}
}}
"""


def looks_like_java_compilation_unit(code: str) -> bool:
    """True nếu mã đã là file .java hợp lệ (không bọc thêm class ngoài)."""
    s = (code or "").strip()
    if not s:
        return False
    head = s[:800]
    if head.startswith("package ") or head.startswith("import "):
        return True
    if "public class " in head or "\npublic class " in s:
        return True
    if head.startswith("class ") or "\nclass " in s[:400]:
        return True
    return False


def materialize_java_file_unit(file_text: str) -> str:
    """
    Cả file Java từ datasource (unit=file): giữ nguyên package / import / class.

    Không bọc thêm lớp ngoài — tránh `package`/`public class` nằm trong thân class (Java không hợp lệ).
    Tên file đích vẫn là `_Joern_<sample_id>.java` (map qua joern_manifest.csv → .dot / CPG JSON).
    """
    text = file_text.strip()
    if not text:
        return ""
    return text + "\n"
