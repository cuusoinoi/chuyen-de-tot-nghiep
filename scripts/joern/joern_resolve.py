"""Tìm lệnh Joern thực thi được trên Windows (ưu tiên joern.bat)."""

from __future__ import annotations

import ctypes
import shutil
import sys
from pathlib import Path

_WIN_EXTS = {".bat", ".cmd", ".exe", ".com"}


def path_for_joern_jvm(path: Path) -> str:
    """
    Đường dẫn an toàn cho -J-Djoern.*= trên Windows (tránh 'main class de' khi path có space).

    Ưu tiên 8.3 short path; không được thì bọc ngoặc kép quanh giá trị.
    """
    p = path.resolve()
    s = str(p)
    if sys.platform == "win32" and " " in s:
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, len(buf))
        if n > 0:
            short = buf.value
            if short and " " not in short:
                return short
        return f'"{s}"'
    return s


def joern_jvm_arg(prop: str, path: Path) -> str:
    """Ví dụ: -J-Djoern.java.dir=D:\\CHUYEN~1\\... hoặc -J-Djoern.java.dir=\"D:\\... de ...\" """
    val = path_for_joern_jvm(path)
    if val.startswith('"'):
        return f"-J-D{prop}={val}"
    return f"-J-D{prop}={val}"


def resolve_joern_executable(joern_exe: str = "joern") -> str | None:
    """
    Trả về đường dẫn file có thể gọi bằng subprocess.

    Trên Windows, `joern` trong PATH thường là shell script (không phải PE)
    → WinError 193. Ưu tiên joern.bat / joern.cmd cùng thư mục hoặc trên PATH.
    """
    candidates: list[Path] = []

    p = Path(joern_exe)
    if p.is_file():
        candidates.append(p.resolve())

    for name in (joern_exe, "joern", "joern.bat", "joern.cmd"):
        w = shutil.which(name)
        if w:
            candidates.append(Path(w).resolve())

    if sys.platform == "win32":
        # Nếu PATH trỏ tới .../joern (không đuôi), thử joern.bat cạnh đó
        extra: list[Path] = []
        for c in candidates:
            if c.suffix.lower() not in _WIN_EXTS and c.parent.is_dir():
                for ext in (".bat", ".cmd", ".exe"):
                    sib = c.parent / f"joern{ext}"
                    if sib.is_file():
                        extra.append(sib.resolve())
        candidates = extra + candidates

        for c in candidates:
            if c.suffix.lower() in _WIN_EXTS:
                return str(c)
        return None

    return str(candidates[0]) if candidates else None
