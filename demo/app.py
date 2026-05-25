"""
Demo local — một mã Java → kết quả 3 nhánh: CodeBERT, Graph (GCN-RFEMLP), Fusion.

Chạy:
  pip install -r requirements-demo.txt
  python demo/app.py --model-dir runs/final_model --port 7860
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
import pandas as pd
import torch

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
_SAMPLES = Path(__file__).resolve().parent / "samples"
_CPG_CACHE = _REPO / "data" / "interim" / "cpg" / "demo"

if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from predict import load_cpg_json, load_models, predict  # noqa: E402


@dataclass
class AppState:
    model_dir: Path
    joern_exe: str = "joern"
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    _codebert_bundle: dict | None = field(default=None, repr=False)
    _fusion_bundle: dict | None = field(default=None, repr=False)

    def set_model_dir(self, path: str | Path) -> None:
        self.model_dir = Path(path).resolve()
        self._codebert_bundle = None
        self._fusion_bundle = None

    def _pick_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def refresh_device(self) -> None:
        self.device = self._pick_device()

    def get_bundle(self, mode: str) -> dict:
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Không thấy {self.model_dir / 'config.json'}. "
                "Chạy export_final_model (Bước 13) rồi trỏ --model-dir."
            )
        self.refresh_device()
        if mode == "codebert":
            if self._codebert_bundle is None:
                self._codebert_bundle = load_models(self.model_dir, self.device, mode="codebert")
            return self._codebert_bundle
        if self._fusion_bundle is None:
            self._fusion_bundle = load_models(self.model_dir, self.device, mode="fusion")
        return self._fusion_bundle


def _sample_id_for_code(code: str) -> str:
    h = hashlib.sha256(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"demo_{h}"


def _log_line(log: list[str], msg: str) -> None:
    log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")


def _run_cpg_from_snippet(
    code: str,
    sample_id: str,
    joern_exe: str,
    *,
    force_rebuild: bool = False,
    log: list[str] | None = None,
) -> Path:
    out_json = _CPG_CACHE / f"{sample_id}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_json.is_file() and not force_rebuild:
        if log is not None:
            _log_line(log, f"CPG: dùng cache `{out_json.name}` (bỏ qua Joern).")
        return out_json
    if log is not None:
        if force_rebuild and out_json.is_file():
            _log_line(log, f"CPG: build lại — ghi đè `{out_json.name}`.")
        else:
            _log_line(log, f"CPG: chạy Joern → `{out_json.name}` …")

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".java",
        delete=False,
        encoding="utf-8",
    ) as tf:
        tf.write(code)
        tmp_java = Path(tf.name)

    cmd = [
        sys.executable,
        str(_REPO / "scripts" / "joern" / "cpg_from_snippet.py"),
        "--code_file",
        str(tmp_java),
        "--sample_id",
        sample_id,
        "--out",
        str(out_json),
        "--joern-exe",
        joern_exe,
    ]
    try:
        env = os.environ.copy()
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    finally:
        tmp_java.unlink(missing_ok=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        if log is not None:
            _log_line(log, "CPG: Joern thất bại.")
        raise RuntimeError(
            "Joern headless thất bại. Kiểm tra `joern --version`, JAVA_OPTS.\n\n"
            + err[-4000:]
        )
    if not out_json.is_file():
        if log is not None:
            _log_line(log, "CPG: không tạo được JSON sau Joern.")
        raise RuntimeError("cpg_from_snippet không tạo được file JSON.")
    if log is not None:
        _log_line(log, f"CPG: xong → `{out_json}`")
    return out_json


def _read_java_input(code: str, java_file) -> str:
    if java_file is not None:
        path = Path(java_file) if isinstance(java_file, str) else Path(getattr(java_file, "name", java_file))
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore")
    return (code or "").strip()


def _resolve_cpg(
    state: AppState,
    code: str,
    cpg_upload,
    run_joern: bool,
    *,
    force_rebuild: bool = False,
    log: list[str] | None = None,
) -> tuple[dict | None, str]:
    if cpg_upload is not None:
        path = Path(cpg_upload) if isinstance(cpg_upload, str) else Path(cpg_upload)
        if log is not None:
            _log_line(log, f"CPG: đọc file upload `{path.name}` (bỏ Joern/cache).")
        cpg = load_cpg_json(path)
        if cpg is None:
            raise ValueError(f"Không đọc được CPG JSON: {path}")
        if log is not None:
            _log_line(log, f"CPG: {len(cpg.get('nodes') or [])} nodes, {len(cpg.get('edges') or [])} edges.")
        return cpg, f"CPG upload: `{path.name}`"

    if run_joern:
        sid = _sample_id_for_code(code)
        if log is not None:
            _log_line(log, f"CPG: sample_id={sid}, joern={state.joern_exe!r}")
        path = _run_cpg_from_snippet(
            code, sid, state.joern_exe, force_rebuild=force_rebuild, log=log
        )
        cpg = load_cpg_json(path)
        if cpg is None:
            raise ValueError(f"Joern tạo file nhưng không parse được: {path}")
        if log is not None:
            _log_line(log, f"CPG: load JSON — {len(cpg.get('nodes') or [])} nodes.")
        try:
            rel = path.relative_to(_REPO)
        except ValueError:
            rel = path
        return cpg, f"CPG Joern: `{rel}`"

    if log is not None:
        _log_line(log, "CPG: không có (tắt Joern, không upload).")
    return None, ""


def format_branch_md(result: dict, branch_label: str, extra: str = "") -> str:
    lines = [
        f"#### {branch_label}",
        f"- **Nhãn:** `{result['prediction']}`",
        f"- **Xác suất:** {result['top_probability']} ({result['confidence']})",
    ]
    if result.get("owasp"):
        lines.append(f"- OWASP: {result['owasp']}")
    if result.get("cwe"):
        lines.append(f"- CWE: {', '.join(result['cwe'])}")
    if extra:
        lines.append(f"- {extra}")
    dbg = result.get("debug")
    if dbg:
        for k, v in dbg.items():
            lines.append(f"- {k}: `{v}`")
    return "\n".join(lines)


def result_to_row(result: dict, branch: str, status: str = "OK") -> dict:
    return {
        "Nhánh": branch,
        "Trạng thái": status,
        "Nhãn dự đoán": result.get("prediction", "-"),
        "Xác suất top": result.get("top_probability", "-"),
        "Độ tin cậy": result.get("confidence", "-"),
    }


def probs_to_dataframe(result: dict) -> pd.DataFrame:
    probs = result.get("probabilities") or {}
    rows = [{"class": k, "probability": v} for k, v in probs.items()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("probability", ascending=False).reset_index(drop=True)


def analyze_all_branches(
    state: AppState,
    code: str,
    java_file,
    cpg_upload,
    run_joern: bool,
    force_rebuild_cpg: bool = False,
) -> tuple[str, pd.DataFrame, str, pd.DataFrame, str, pd.DataFrame, str, pd.DataFrame, str]:
    empty = ("Nhập hoặc upload file `.java`.", pd.DataFrame()) * 4 + ("",)

    code = _read_java_input(code, java_file)
    if not code:
        return empty

    log: list[str] = []
    _log_line(log, "=== Bắt đầu phân tích 3 nhánh ===")
    _log_line(log, f"Device: {state.device}")
    _log_line(log, f"Mã nguồn: {len(code)} ký tự")

    sections: list[str] = []
    summary_rows: list[dict] = []
    cb_md, cb_df = "—", pd.DataFrame()
    graph_md, graph_df = "—", pd.DataFrame()
    fusion_md, fusion_df = "—", pd.DataFrame()

    # ── 1) CodeBERT (không cần CPG) ──
    try:
        _log_line(log, "--- Nhánh 1: CodeBERT ---")
        _log_line(log, "CodeBERT: load model (RoBERTa seq-classifier) …")
        bundle_cb = state.get_bundle("codebert")
        _log_line(log, "CodeBERT: tokenize (GLMF) + forward → softmax 12 lớp …")
        r_cb = predict(code, bundle_cb, state.device, mode="codebert")
        _log_line(log, f"CodeBERT: xong → {r_cb['prediction']} ({r_cb['top_probability']})")
        cb_md = format_branch_md(r_cb, "CodeBERT (chuỗi)")
        cb_df = probs_to_dataframe(r_cb)
        summary_rows.append(result_to_row(r_cb, "CodeBERT"))
        sections.append(cb_md)
    except Exception as e:
        _log_line(log, f"CodeBERT: LỖI — {e}")
        err = f"**CodeBERT — lỗi:** {e}"
        cb_md = err
        summary_rows.append(
            {"Nhánh": "CodeBERT", "Trạng thái": "Lỗi", "Nhãn dự đoán": "-", "Xác suất top": "-", "Độ tin cậy": "-"}
        )
        sections.append(err)

    # ── CPG cho Graph + Fusion ──
    cpg_note = ""
    cpg = None
    try:
        _log_line(log, "--- CPG (dùng chung Graph + Fusion) ---")
        cpg, cpg_note = _resolve_cpg(
            state,
            code,
            cpg_upload,
            run_joern,
            force_rebuild=force_rebuild_cpg,
            log=log,
        )
    except Exception as e:
        _log_line(log, f"CPG: LỖI — {e}")
        msg = (
            f"**Graph / Fusion — không chạy được** (cần CPG):\n\n{e}\n\n"
            "**Cách khác (không Joern):** tắt checkbox Joern, upload file CPG JSON "
            "(vd copy từ `data/interim/cpg/` trên máy — cùng `sample_id` đã train).\n\n"
            "Sau khi sửa script Joern: restart `demo/app.py` và bật lại Joern."
        )
        graph_md = fusion_md = msg
        summary_rows.append(
            {
                "Nhánh": "Graph (GCN-RFEMLP)",
                "Trạng thái": "Thiếu CPG",
                "Nhãn dự đoán": "-",
                "Xác suất top": "-",
                "Độ tin cậy": "-",
            }
        )
        summary_rows.append(
            {
                "Nhánh": "Fusion",
                "Trạng thái": "Thiếu CPG",
                "Nhãn dự đoán": "-",
                "Xác suất top": "-",
                "Độ tin cậy": "-",
            }
        )
        sections.extend([graph_md, fusion_md])
        header = (
            f"### Kết quả 3 nhánh\n\n"
            f"| Device | `{state.device}` |\n"
            f"| CPG | Không có |\n\n"
            + "\n\n".join(sections)
        )
        return (
            header,
            pd.DataFrame(summary_rows),
            cb_md,
            cb_df,
            graph_md,
            graph_df,
            fusion_md,
            fusion_df,
            "\n".join(log),
        )

    if cpg is None:
        graph_md = fusion_md = (
            "Graph và Fusion cần CPG — bật **Tạo CPG (Joern)** hoặc upload JSON."
        )
        for name in ("Graph (GCN-RFEMLP)", "Fusion"):
            summary_rows.append(
                {
                    "Nhánh": name,
                    "Trạng thái": "Thiếu CPG",
                    "Nhãn dự đoán": "-",
                    "Xác suất top": "-",
                    "Độ tin cậy": "-",
                }
            )
        sections.extend([graph_md, fusion_md])
    else:
        _log_line(log, "--- Nhánh 2: Graph (GCN → RFEMLP) ---")
        bundle_f = state.get_bundle("fusion")

        try:
            _log_line(log, "Graph: load GCN + RFEMLP + RFE/scaler …")
            _log_line(log, "Graph: CPG → PyG (learned node types) → GCN → RFE → RFEMLP …")
            r_g = predict(code, bundle_f, state.device, mode="graph", debug=True, cpg=cpg)
            _log_line(log, f"Graph: xong → {r_g['prediction']} ({r_g['top_probability']})")
            graph_md = format_branch_md(r_g, "Graph — GCN → RFEMLP", extra=cpg_note)
            graph_df = probs_to_dataframe(r_g)
            summary_rows.append(result_to_row(r_g, "Graph (GCN-RFEMLP)"))
            sections.append(graph_md)
        except Exception as e:
            _log_line(log, f"Graph: LỖI — {e}")
            graph_md = f"**Graph — lỗi:** {e}\n\n```\n{traceback.format_exc()}\n```"
            summary_rows.append(
                {
                    "Nhánh": "Graph (GCN-RFEMLP)",
                    "Trạng thái": "Lỗi",
                    "Nhãn dự đoán": "-",
                    "Xác suất top": "-",
                    "Độ tin cậy": "-",
                }
            )
            sections.append(graph_md)

        try:
            _log_line(log, "--- Nhánh 3: Fusion ---")
            _log_line(log, "Fusion: CodeBERT [CLS] 768-d + graph branch 128-d …")
            _log_line(log, "Fusion: concat → z-score (nếu có) → Fusion MLP → softmax …")
            r_f = predict(code, bundle_f, state.device, mode="fusion", debug=True, cpg=cpg)
            _log_line(log, f"Fusion: xong → {r_f['prediction']} ({r_f['top_probability']})")
            fusion_md = format_branch_md(r_f, "Fusion — CodeBERT + Graph + MLP", extra=cpg_note)
            fusion_df = probs_to_dataframe(r_f)
            summary_rows.append(result_to_row(r_f, "Fusion"))
            sections.append(fusion_md)
        except Exception as e:
            _log_line(log, f"Fusion: LỖI — {e}")
            fusion_md = f"**Fusion — lỗi:** {e}\n\n```\n{traceback.format_exc()}\n```"
            summary_rows.append(
                {
                    "Nhánh": "Fusion",
                    "Trạng thái": "Lỗi",
                    "Nhãn dự đoán": "-",
                    "Xác suất top": "-",
                    "Độ tin cậy": "-",
                }
            )
            sections.append(fusion_md)

    header = (
        f"### Kết quả 3 nhánh (cùng một đoạn mã)\n\n"
        f"- **Device:** `{state.device}`\n"
        f"- **CPG:** {cpg_note or '—'}\n\n"
        + "\n\n".join(sections)
    )
    _log_line(log, "=== Hoàn tất ===")
    return (
        header,
        pd.DataFrame(summary_rows),
        cb_md,
        cb_df,
        graph_md,
        graph_df,
        fusion_md,
        fusion_df,
        "\n".join(log),
    )


def load_sample(name: str) -> str:
    p = _SAMPLES / name
    if p.is_file():
        return p.read_text(encoding="utf-8", errors="ignore")
    return ""


def build_ui(state: AppState) -> gr.Blocks:
    with gr.Blocks(title="Phát hiện lỗ hổng Java — Demo 3 nhánh") as demo:
        gr.Markdown(
            """
# Demo — một mã Java → **CodeBERT** · **Graph** · **Fusion**

Dán mã hoặc upload file `.java`, bấm **Phân tích** — chạy cả 3 nhánh (Graph + Fusion dùng chung CPG từ Joern hoặc file JSON upload).

Model: `runs/final_model/` (sau `export_final_model`).
            """
        )

        with gr.Row():
            model_dir_in = gr.Textbox(
                label="Thư mục model",
                value=str(state.model_dir),
                scale=3,
            )
            joern_exe_in = gr.Textbox(label="Lệnh Joern", value=state.joern_exe, scale=1)
            device_lbl = gr.Textbox(
                label="Device",
                value=str(state.device),
                interactive=False,
                scale=1,
            )

        def on_config_change(model_dir: str, joern_exe: str):
            state.set_model_dir(model_dir)
            state.joern_exe = (joern_exe or "joern").strip()
            state.refresh_device()
            ok = (state.model_dir / "config.json").is_file()
            status = "OK" if ok else "Thiếu config.json"
            return str(state.device), status

        config_status = gr.Textbox(label="Trạng thái model", interactive=False)
        for evt in (model_dir_in.change, joern_exe_in.change, demo.load):
            evt(
                on_config_change,
                inputs=[model_dir_in, joern_exe_in],
                outputs=[device_lbl, config_status],
            )

        with gr.Row():
            code_in = gr.Textbox(
                label="Mã Java (dán vào đây)",
                lines=14,
                max_lines=40,
                value=load_sample("sqli.java"),
                scale=2,
            )
            with gr.Column(scale=1):
                java_file_in = gr.File(label="Hoặc upload file .java", file_types=[".java"])
                run_joern_in = gr.Checkbox(
                    label="Tạo CPG (Joern) cho Graph + Fusion",
                    value=True,
                )
                force_rebuild_in = gr.Checkbox(
                    label="Build lại CPG (bỏ qua cache demo)",
                    value=False,
                )
                cpg_file_in = gr.File(
                    label="Hoặc upload CPG JSON (ưu tiên hơn Joern)",
                    file_types=[".json"],
                )
                with gr.Row():
                    btn_sqli = gr.Button("Mẫu SQLi")
                    btn_xss = gr.Button("Mẫu XSS")
                    btn_safe = gr.Button("Mẫu an toàn")
                run_btn = gr.Button("Phân tích 3 nhánh", variant="primary", size="lg")

        exec_log = gr.Textbox(
            label="Log thực thi (3 nhánh + CPG)",
            lines=14,
            max_lines=30,
            interactive=False,
        )

        summary_md = gr.Markdown()
        summary_tbl = gr.Dataframe(
            label="So sánh nhanh",
            interactive=False,
            wrap=True,
        )

        with gr.Tabs():
            with gr.Tab("CodeBERT"):
                out_cb_md = gr.Markdown()
                out_cb_plot = gr.BarPlot(x="class", y="probability", title="CodeBERT", height=320)
            with gr.Tab("Graph (GCN-RFEMLP)"):
                out_graph_md = gr.Markdown()
                out_graph_plot = gr.BarPlot(x="class", y="probability", title="Graph", height=320)
            with gr.Tab("Fusion"):
                out_fusion_md = gr.Markdown()
                out_fusion_plot = gr.BarPlot(x="class", y="probability", title="Fusion", height=320)

        btn_sqli.click(lambda: load_sample("sqli.java"), outputs=code_in)
        btn_xss.click(lambda: load_sample("xss.java"), outputs=code_in)
        btn_safe.click(lambda: load_sample("safe.java"), outputs=code_in)
        run_btn.click(
            lambda code, jf, cpg, rj, fr: analyze_all_branches(
                state, code, jf, cpg, rj, force_rebuild_cpg=fr
            ),
            inputs=[code_in, java_file_in, cpg_file_in, run_joern_in, force_rebuild_in],
            outputs=[
                summary_md,
                summary_tbl,
                out_cb_md,
                out_cb_plot,
                out_graph_md,
                out_graph_plot,
                out_fusion_md,
                out_fusion_plot,
                exec_log,
            ],
        )

        gr.Markdown(
            "---\n*Kết quả hỗ trợ nghiên cứu. So sánh offline: `reports/compare_models.md`.*"
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio demo — 3 nhánh")
    parser.add_argument("--model-dir", type=Path, default=_REPO / "runs" / "final_model")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--joern-exe", default="joern")
    args = parser.parse_args()

    state = AppState(model_dir=args.model_dir.resolve(), joern_exe=args.joern_exe)
    state.refresh_device()

    if not (state.model_dir / "config.json").is_file():
        print(f"WARN: Chưa có model tại {state.model_dir}")

    build_ui(state).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
