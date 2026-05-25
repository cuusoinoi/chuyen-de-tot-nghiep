"""
Greedy Longest-Match-First (GLMF) tiền xử lý mã nguồn kiểu Java trước khi đưa vào CodeBERT (RoBERTaTokenizer).

Hussain et al. nêu GLMF cho tokenization; CodeBERT trên Hugging Face vẫn dùng **BPE** (RobertaTokenizer).
Pipeline đồ án: **GLMF tách token cấp từ vựng mã** → nối bằng khoảng trắng → RoBERTaTokenizer (subword) —
đây là **xấp xỉ** có kiểm soát; **không** thay hoàn toàn vocabulary BPE của Microsoft. Nếu cần khớp 100% paper,
phải huấn luyện lại embedding — ghi rõ trong luận văn.

Tham khảo khái niệm GLMF: lặp từ trái sang phải, mỗi bước chọn **chuỗi dài nhất** trong từ điển khớp được.
"""

from __future__ import annotations

import re
from functools import lru_cache

# Từ khóa + literal (Java); ưu tiên ghép dài khi sort
_JAVA_KEYWORDS = frozenset({
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class",
    "const", "continue", "default", "do", "double", "else", "enum", "extends", "final",
    "finally", "float", "for", "goto", "if", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "package", "private", "protected", "public",
    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this",
    "throw", "throws", "transient", "try", "void", "volatile", "while", "true", "false", "null",
    "var", "record", "sealed", "permits", "non-sealed", "yield", "module", "open", "opens",
    "provides", "requires", "to", "transitive", "uses", "with",
})

# Toán tử / dấu đa ký tự trước (GLMF: dài trước)
_MULTI_CHAR = [
    ">>>", "<<=", ">>>=", ">>=", "...", "::",
    "==", "!=", "<=", ">=", "&&", "||", "++", "--",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "<<", ">>", "->",
]

_SINGLE_PUNCT = set("[](){}.,;:@=+-*%/&|^!?~<>")

_IDENTIFIER_RE = re.compile(r"[a-zA-Z_$][a-zA-Z0-9_$]*")
_NUMBER_RE = re.compile(r"[0-9][0-9_xX.a-fA-FlLdDfF]*")


@lru_cache(maxsize=1)
def _glmf_sorted_vocab() -> tuple[str, ...]:
    toks = set(_JAVA_KEYWORDS)
    toks.update(_MULTI_CHAR)
    toks.update(ch for ch in _SINGLE_PUNCT if ch)
    # Sắp xếp giảm dần theo độ dài để greedy longest-first
    return tuple(sorted(toks, key=lambda t: (-len(t), t)))


def glmf_tokenize_java(source: str) -> list[str]:
    """
    Tách `source` thành danh sách token theo GLMF (từ điển từ khóa + toán tử Java phổ biến).
    Chuỗi trong ngoặc kép đơn/đôi: giữ nguyên một token (đơn giản hóa escape).
    """
    if not source:
        return []

    vocab = _glmf_sorted_vocab()
    n = len(source)
    i = 0
    out: list[str] = []

    while i < n:
        c = source[i]
        if c.isspace():
            i += 1
            continue

        # String / char literal
        if c in "\"'":
            quote = c
            j = i + 1
            while j < n:
                if source[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if source[j] == quote:
                    j += 1
                    break
                j += 1
            out.append(source[i:j])
            i = j
            continue

        # Line comment
        if source.startswith("//", i):
            j = source.find("\n", i)
            if j < 0:
                out.append(source[i:])
                break
            out.append(source[i:j])
            i = j
            continue

        if source.startswith("/*", i):
            j = source.find("*/", i + 2)
            if j < 0:
                out.append(source[i:])
                break
            j += 2
            out.append(source[i:j])
            i = j
            continue

        matched = False
        for tok in vocab:
            if source.startswith(tok, i):
                out.append(tok)
                i += len(tok)
                matched = True
                break

        if matched:
            continue

        m = _IDENTIFIER_RE.match(source, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue

        m = _NUMBER_RE.match(source, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue

        out.append(c)
        i += 1

    return out


def code_for_subword_tokenizer(text: str, tokenization: str) -> str:
    """
    `raw`: giữ nguyên (chỉ RobertaTokenizer).
    `glmf`: GLMF → nối token bằng space trước khi gọi tokenizer.
    """
    t = (tokenization or "raw").lower().strip()
    if t in ("raw", "hf", "none", "bpe"):
        return text
    if t == "glmf":
        toks = glmf_tokenize_java(text)
        return " ".join(toks) if toks else text
    raise ValueError(f"Unknown tokenization mode: {tokenization!r}")


def save_tokenization_config(path, tokenization: str, extra: dict | None = None) -> None:
    import json

    data = {
        "tokenization": tokenization,
        "description": (
            "glmf = Greedy Longest-Match-First preprocessing + RoBERTa BPE; "
            "raw = chỉ RoBERTaTokenizer trên mã gốc."
        ),
    }
    if extra:
        data.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
