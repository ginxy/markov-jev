"""Generate Figure 1 (Architecture Pipeline) and Figure 4 (Live Markov-JEV Studio Screenshot)."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from markov_jev.gui import create_studio_server


def generate_architecture_diagram(out_path: Path) -> None:
    """Render a crisp publication-grade schematic of the Markov-JEV coupled loop."""
    fig, ax = plt.subplots(figsize=(12.4, 5.2), dpi=240)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.55)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = "#162231",
    ) -> None:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.28,
            title,
            ha="center",
            va="top",
            fontsize=9.4,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            y + h / 2 - 0.16,
            body,
            ha="center",
            va="center",
            fontsize=8.1,
            color="#2c3e50",
            linespacing=1.32,
            zorder=3,
        )

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        color: str = "#34495e",
        rad: float = 0.0,
        lx_off: float = 0.0,
        ly_off: float = 0.14,
        style: str = "-",
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.65,head_width=0.35",
                color=color,
                lw=1.65,
                linestyle=style,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=4,
        )
        if label:
            mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9),
                zorder=5,
            )

    # Top-left: Bootstrap T_0
    box(
        0.25,
        3.55,
        2.65,
        1.25,
        "0. Bootstrap Undefined $\\mathcal{T}_0$",
        "EmbeddingKernel / Trace /\nProceduralFactor Builders\n$\\mathcal{T}_0 = (S_0, W_0, P_0, \\phi)$",
        fc="#eef4fb",
        ec="#2b6cb0",
        title_color="#1a365d",
    )

    # Main middle row: Core Coupled Loop
    box(
        0.25,
        1.55,
        2.65,
        1.45,
        "1. Evolving Space $\\mathcal{T}_t$",
        "States $S_t$, Embeddings $\\phi(s)$\nRow-Stochastic Kernel $P_t(s'\\mid s)$\nSample Proposal $s'_{\\mathrm{prop}} \\sim P_t(\\cdot\\mid s_t)$\nNeighborhood $\\mathcal{N}_t(s_t)$",
        fc="#e8f1fb",
        ec="#1d4ed8",
        title_color="#1e3a8a",
    )

    box(
        3.55,
        1.55,
        2.85,
        1.45,
        "2. Pluggable JEV Kernel $D$",
        "Local-GPU RLCD Neural Energy\nor Single-Pass SLM Logits\nOutputs: Gate $\\alpha_t$, Likelihood $L_D$,\nSufficiency Confidence $\\kappa_t$",
        fc="#fef5e7",
        ec="#d97706",
        title_color="#92400e",
    )

    # Context input above JEV Kernel
    box(
        3.95,
        3.70,
        2.05,
        1.05,
        "Live Context $c_t$",
        "Vector $\\psi(c_t)$ &/or Text\n(Shifting Regimes)",
        fc="#f8fafc",
        ec="#64748b",
        title_color="#334155",
    )

    box(
        7.00,
        3.35,
        2.45,
        1.40,
        "3. Frontier Expander $\\mathcal{G}_{\\mathrm{expand}}$",
        "Triggered when $\\kappa_t < \\tau$\nMint novel $s_{\\mathrm{new}}$ into $S_{t+1}$\nWire exact mass $\\gamma_{\\mathrm{in}}$ into $P_{t+1}$\nZero-shot re-evaluation by $D$",
        fc="#e9f9f2",
        ec="#0f9d6c",
        title_color="#065f46",
    )

    box(
        7.00,
        1.55,
        2.55,
        1.45,
        "4. Stochastic Gate / Fusion",
        "Proposal Gate: accept $s'_{\\mathrm{prop}}$ w.p. $\\alpha_t$\nElse override via tilted posterior:\n$\\pi_t(s') \\propto P_t(s'\\mid s_t)^{\\beta} L_D(s'\\mid s_t, c_t)^{\\lambda}$\nEmit next state $s_{t+1}$",
        fc="#f0fdf4",
        ec="#15803d",
        title_color="#14532d",
    )

    box(
        10.05,
        1.55,
        2.10,
        1.45,
        "5. Next State $s_{t+1}$",
        "Trajectory Telemetry\nEntropy $H(S)$, Reward\n& Audit Record",
        fc="#f1f5f9",
        ec="#475569",
        title_color="#1e293b",
    )

    # Bottom feedback bar: Plasticity U
    box(
        3.75,
        0.18,
        5.55,
        0.92,
        "6. Online Transition Plasticity $\\mathcal{U}$ (Optional Dirichlet / Posterior EMA)",
        "Reinforce chosen transition $W_{t+1}(s_t, s_{t+1})$, penalize rejected proposal $s'_{\\mathrm{prop}}$, re-normalize $P_{t+1}$",
        fc="#f3e8ff",
        ec="#7e22ce",
        title_color="#581c87",
    )

    # Arrows
    arrow(1.57, 3.55, 1.57, 3.04, "init", color="#2b6cb0", lx_off=0.25, ly_off=0.0)
    arrow(2.94, 2.28, 3.52, 2.28, "$s'_{\\mathrm{prop}}, \\mathcal{N}_t, P_t$", color="#1d4ed8", ly_off=0.22)
    arrow(4.98, 3.70, 4.98, 3.04, "$c_t$", color="#475569", lx_off=0.22, ly_off=0.0)
    arrow(6.44, 2.28, 6.96, 2.28, "$\\kappa_t \\geq \\tau$", color="#15803d", ly_off=0.20)
    arrow(6.15, 3.02, 7.00, 3.85, "$\\kappa_t < \\tau$", color="#0f9d6c", rad=-0.15, lx_off=-0.12, ly_off=0.20)
    # Clean orthogonal dashed feedback route above Live Context box (zero overlap)
    fb_x = [8.22, 8.22, 3.22, 3.22]
    fb_y = [4.78, 5.06, 5.06, 2.72]
    ax.plot(fb_x, fb_y, color="#0f9d6c", lw=1.65, linestyle="--", zorder=4)
    ax.annotate(
        "",
        xy=(2.93, 2.72),
        xytext=(3.22, 2.72),
        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.35", color="#0f9d6c", lw=1.65),
        zorder=4,
    )
    ax.text(
        5.72,
        5.08,
        "graft $S_{t+1}, P_{t+1}$",
        ha="center",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color="#0f9d6c",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        zorder=5,
    )
    arrow(9.58, 2.28, 10.02, 2.28, "$s_{t+1}$", color="#15803d", ly_off=0.20)
    arrow(8.28, 1.52, 7.60, 1.12, "accept / override", color="#7e22ce", lx_off=0.68, ly_off=0.02)
    arrow(3.72, 0.64, 1.57, 1.52, "update $W_{t+1} \\rightarrow P_{t+1}$", color="#7e22ce", rad=-0.18, lx_off=-0.22, ly_off=-0.26)

    ax.text(
        6.2,
        5.42,
        "Markov-JEV Architecture: Coupled Stochastic Proposals, Calibrated Decision Gating, Frontier Expansion & Plasticity",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def capture_gui_screenshot(out_path: Path) -> None:
    """Spin up Markov-JEV Studio on an ephemeral port, step to Phase III expansion, and capture screenshot."""
    chrome_candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in chrome_candidates if p.exists()), None)
    if browser is None:
        raise RuntimeError("Neither Chrome nor Edge found for headless screenshot capture")

    server, session = create_studio_server(host="127.0.0.1", port=0, scenario="incident")
    port = server.server_address[1]
    # Advance to step 18: past Phase I, Phase II overrides, and Phase III t=16 frontier expansion (5 -> 7 states)
    session.step(count=18)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    abs_out = out_path.resolve()
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--window-size=1520,1150",
            "--force-device-scale-factor=2",
            "--virtual-time-budget=3000",
            f"--screenshot={abs_out}",
            f"http://127.0.0.1:{port}/",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0 or not abs_out.exists():
            raise RuntimeError(f"Headless screenshot failed (rc={res.returncode}): {res.stderr}")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def main() -> None:
    out_dir = Path("outputs")
    arch_path = out_dir / "architecture_pipeline.png"
    gui_path = out_dir / "studio_gui_screenshot.png"
    generate_architecture_diagram(arch_path)
    print(f"Saved architecture diagram : {arch_path}")
    capture_gui_screenshot(gui_path)
    print(f"Saved GUI screenshot       : {gui_path}")


if __name__ == "__main__":
    main()
