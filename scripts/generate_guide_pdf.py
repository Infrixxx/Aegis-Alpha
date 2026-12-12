"""Generate a beginner-friendly PDF user guide for Aegis Alpha.

Builds docs/Aegis_Alpha_User_Guide.pdf using ReportLab with clean typography,
a visual workflow diagram, comparison tables, copy-paste commands, and a
plain-English glossary (zero emojis).
"""

from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PDF = PROJECT_ROOT / "docs" / "Aegis_Alpha_User_Guide.pdf"


def _make_pipeline_diagram() -> Drawing:
    """Create a clean vector diagram of the 5-stage Aegis Alpha workflow."""
    width, height = 470, 115
    d = Drawing(width, height)

    boxes = [
        ("1. Collect Data", "15m Prices + Fear Index", colors.HexColor("#1E3A5F")),
        ("2. Build Clues", "40 Indicators + Regimes", colors.HexColor("#254E7A")),
        ("3. Score Models", "Baselines + XGB + LSTM", colors.HexColor("#2C6395")),
        ("4. Simulate", "Next-Open + Fees + SL/TP", colors.HexColor("#3278AE")),
        ("5. Trade & Alert", "Dry-Run / Testnet + Bot", colors.HexColor("#1E6B52")),
    ]

    box_w = 82
    box_h = 64
    gap = 14
    y = 25

    for idx, (title, sub, fill) in enumerate(boxes):
        x = 4 + idx * (box_w + gap)
        d.add(
            Rect(
                x,
                y,
                box_w,
                box_h,
                rx=6,
                ry=6,
                fillColor=fill,
                strokeColor=colors.HexColor("#0F243D"),
                strokeWidth=1,
            )
        )
        d.add(
            String(
                x + box_w / 2,
                y + 39,
                title,
                textAnchor="middle",
                fontName="Helvetica-Bold",
                fontSize=8.5,
                fillColor=colors.white,
            )
        )
        # Split subtitle onto two lines cleanly
        parts = sub.split(" + ")
        line1 = parts[0]
        line2 = ("+ " + " + ".join(parts[1:])) if len(parts) > 1 else ""
        d.add(
            String(
                x + box_w / 2,
                y + 23,
                line1,
                textAnchor="middle",
                fontName="Helvetica",
                fontSize=7,
                fillColor=colors.HexColor("#E6EFF7"),
            )
        )
        if line2:
            d.add(
                String(
                    x + box_w / 2,
                    y + 12,
                    line2,
                    textAnchor="middle",
                    fontName="Helvetica",
                    fontSize=7,
                    fillColor=colors.HexColor("#E6EFF7"),
                )
            )

        # Draw arrow to next box
        if idx < len(boxes) - 1:
            ax1 = x + box_w + 1
            ax2 = x + box_w + gap - 2
            ay = y + box_h / 2
            d.add(Line(ax1, ay, ax2 - 4, ay, strokeColor=colors.HexColor("#4A5568"), strokeWidth=1.4))
            d.add(
                Polygon(
                    [ax2 - 4, ay + 3.5, ax2, ay, ax2 - 4, ay - 3.5],
                    fillColor=colors.HexColor("#4A5568"),
                    strokeColor=colors.HexColor("#4A5568"),
                )
            )

    return d


def _styled_table(data: list[list[str]], col_widths: list[float], header_bg: str = "#1E3A5F") -> Table:
    """Build a cleanly padded, word-wrapped ReportLab table."""
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1A202C"),
    )
    header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.white,
    )

    wrapped = []
    for r_idx, row in enumerate(data):
        st = header_style if r_idx == 0 else cell_style
        wrapped.append([Paragraph(str(cell), st) for cell in row])

    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    return tbl


def _callout_box(title: str, body: str, bg_hex: str = "#EDF2F7", border_hex: str = "#2B6CB0") -> Table:
    """Create a highlighted callout panel."""
    styles = getSampleStyleSheet()
    p_style = ParagraphStyle(
        "CalloutText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1A202C"),
    )
    content = Paragraph(f"<b>{title}</b><br/>{body}", p_style)
    tbl = Table([[content]], colWidths=[500])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg_hex)),
                ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(border_hex)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _code_block(lines: list[str]) -> Table:
    """Render a clean monospaced command block."""
    styles = getSampleStyleSheet()
    code_style = ParagraphStyle(
        "CodeBlock",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8.2,
        leading=11.5,
        textColor=colors.HexColor("#F7FAFC"),
    )
    text = "<br/>".join(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for line in lines)
    tbl = Table([[Paragraph(text, code_style)]], colWidths=[500])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def build_pdf(output_path: Path = OUTPUT_PDF) -> Path:
    """Generate the complete beginner-friendly Aegis Alpha PDF guide."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Aegis Alpha - Complete Beginner Guide and Architecture Reference",
        author="Aegis Alpha Project",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AegisTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1E3A5F"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AegisSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.2,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "AegisH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16.5,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=10,
        spaceAfter=5,
    )
    h2_style = ParagraphStyle(
        "AegisH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.8,
        leading=14,
        textColor=colors.HexColor("#2C5282"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "AegisBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.3,
        leading=13,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "AegisBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=3,
    )

    story = []

    # --- COVER / PAGE 1 ---
    story.append(Paragraph("Aegis Alpha: Plain-English User Guide", title_style))
    story.append(
        Paragraph(
            "What this software does, why the engineering upgrades were made, and exactly how to "
            "run it step by step -- written for readers with zero background in coding or trading.",
            subtitle_style,
        )
    )
    story.append(
        _callout_box(
            "Important Safety Disclaimer (Please Read First)",
            "Aegis Alpha is an educational and research tool created for the DataTalks.Club Stock "
            "Markets Analytics Zoomcamp. It is NOT financial advice. By default, it runs in "
            "<b>DRY_RUN (Pretend Money)</b> mode and never spends real money. Real-money trading "
            "is locked behind multiple safety switches so you cannot trigger it by accident.",
            bg_hex="#FFF5F5",
            border_hex="#C53030",
        )
    )
    story.append(Spacer(1, 12))

    story.append(Paragraph("1. What Does Aegis Alpha Do? (The Big Picture)", h1_style))
    story.append(
        Paragraph(
            "Imagine checking the weather before leaving the house. You do not just look at one "
            "number; you check the temperature, wind speed, rain radar, and whether a storm is "
            "already raging. Only when several signs agree do you decide to head out.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "Aegis Alpha does the same thing for five major cryptocurrencies (Bitcoin, Ethereum, "
            "Solana, Binance Coin, and Cardano). Every 15 minutes, it collects recent price and "
            "trading-volume snapshots, combines them with a daily mood score called the <b>Crypto "
            "Fear &amp; Greed Index</b>, and asks trained machine-learning models a simple question:",
            body_style,
        )
    )
    story.append(
        _callout_box(
            "The Core Question Aegis Alpha Asks",
            "\"If we buy this coin at the very next 15-minute candle open, is there a strong "
            "chance it will rise by at least +0.50% over the next 4 hours -- enough to beat "
            "exchange trading fees?\"",
            bg_hex="#EBF8FF",
            border_hex="#2B6CB0",
        )
    )
    story.append(Spacer(1, 10))
    story.append(Paragraph("How the 5-Stage Pipeline Flows", h2_style))
    story.append(_make_pipeline_diagram())
    story.append(Spacer(1, 8))

    story.append(Paragraph("The Four Safety Gates Before Any Trade", h2_style))
    story.append(
        Paragraph(
            "Even if a model thinks a coin might go up, Aegis Alpha refuses to issue a BUY "
            "signal unless ALL FOUR safety rules agree at the same time:",
            body_style,
        )
    )
    for item in [
        "<b>1. High Confidence (Probability &gt; 65%):</b> Weak or uncertain guesses are ignored.",
        "<b>2. Contrarian Mood Filter (Fear &amp; Greed &lt; 45):</b> Avoids buying when the crowd is already overly greedy and chasing hype.",
        "<b>3. Calm Weather Filter (Volatility != Extreme):</b> Refuses to enter during chaotic crash spikes where stop-losses get whipped.",
        "<b>4. Not Overheated (RSI-14 &lt; 70):</b> Avoids buying immediately after a coin has already jumped too fast.",
    ]:
        story.append(Paragraph("- " + item, bullet_style))

    # --- PAGE 2: RECENT IMPROVEMENTS ---
    story.append(PageBreak())
    story.append(Paragraph("2. Key Engineering Upgrades (Why They Matter)", h1_style))
    story.append(
        Paragraph(
            "A detailed code review compared Aegis Alpha against a high-rigor benchmark repository. "
            "The table below explains every improvement applied to make the software safer, more "
            "realistic, scientifically honest, and easier to run.",
            body_style,
        )
    )
    upgrades_table = [
        ["Area", "What Was Wrong Before", "What We Fixed & Why It Helps You"],
        [
            "Fresh Live Signals\n(main.py, features.py)",
            "Training labels need 4 hours of future prices, so dropping rows without labels accidentally deleted the newest 4 hours of data during live runs.",
            "Features now keep the newest unlabelled bars (`drop_na_target=False`). Live predictions always use the latest closed 15-minute candle.",
        ],
        [
            "Broker Memory & Exits\n(src/broker.py)",
            "The broker forgot what it already bought and never sent SELL orders for stop-loss, take-profit, or 4-hour timeouts.",
            "Positions are saved atomically after every order in `open_positions.json`. Every run checks 2% Stop-Loss, 4% Take-Profit, and 4h timeout exits first and blocks duplicate buys.",
        ],
        [
            "Live-Trading Safety Lock\n(src/broker.py, main.py)",
            "Changing one setting could allow real-money orders.",
            "Real-money trading now requires BOTH `ALLOW_LIVE_TRADING=true` in `.env` AND `--i-understand-live` on the command line.",
        ],
        [
            "Secret Redaction & Docker\n(.dockerignore, notifier.py)",
            "Telegram errors could print the bot URL (containing the secret token) to logs; Docker copied `.env` and databases into the image.",
            "Added `.dockerignore` and `redact_secrets()` so tokens and API keys are always masked as `***` in logs.",
        ],
        [
            "Alert Hygiene\n(main.py, notifier.py)",
            "15-minute cron runs sent ~96 identical backtest summaries per day and had no failure or stale-data alerts.",
            "Added lightweight `--mode update` for cron: sends trade alerts only on real orders, limits summaries to 1/day, warns on stale candles, and sends rate-limited failure alerts.",
        ],
        [
            "Realistic Simulation\n(src/simulator.py, features.py)",
            "Simulations filled at the same bar close that produced the signal, with zero price slippage and no exposure comparison.",
            "Simulations and training targets now use the NEXT bar open (`open[t+1]`) plus configurable slippage (`2 bps` default), reporting exposure %, 5-coin basket, cash baseline, and control strategies.",
        ],
        [
            "Scientific Discipline\n(src/train.py, test_protocol.md)",
            "Models lacked linear/naive baselines, lacked a 4h split embargo, and did not refit on 2025 validation data or lock the 2026 test set.",
            "Added 16-bar embargo, `SymbolBaseRate`, `VolatilityOnly`, and `LogisticRegression` baselines, Platt calibration, `Train+Val` refit, block-bootstrap confidence intervals, and `--confirm-frozen`.",
        ],
        [
            "Automated Tests & Preflight\n(tests/, check_sources.py)",
            "Zero automated tests existed to catch look-ahead bugs or API blocks.",
            "Added 19 `pytest` unit/integration tests (including future-leakage invariance), GitHub CI, and `python -m src.check_sources` preflight diagnostics.",
        ],
    ]
    story.append(_styled_table(upgrades_table, [110, 175, 215]))

    # --- SECTION 3: STEP-BY-STEP HOW TO USE IT ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("3. Step-by-Step Guide: How to Run Everything", h1_style))
    story.append(
        Paragraph(
            "You do not need any paid accounts, Binance keys, or Telegram setup to test Aegis Alpha. "
            "Follow these steps in order in your terminal (Ubuntu/Pop!_OS bash or Windows PowerShell).",
            body_style,
        )
    )

    story.append(Paragraph("Step 1: Download the Code and Install Tools", h2_style))
    story.append(
        Paragraph(
            "Open a terminal, create an isolated Python folder called a virtual environment "
            "(`.venv`), and install the required libraries:",
            body_style,
        )
    )
    story.append(
        _code_block(
            [
                "git clone https://github.com/Infrixxx/Aegis-Alpha.git",
                "cd Aegis-Alpha",
                "python3.12 -m venv .venv",
                "source .venv/bin/activate      # Windows: .venv\\Scripts\\Activate.ps1",
                "pip install --upgrade pip",
                "pip install -r requirements.txt",
                "cp .env.example .env           # Windows: copy .env.example .env",
            ]
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<i>Optional:</i> If you also want the PyTorch deep-learning LSTM model or PDF "
            "generator, run: <font name='Courier'>pip install -r requirements-optional.txt</font>. "
            "Otherwise add <font name='Courier'>--skip-lstm</font> to run fast on any standard laptop CPU.",
            body_style,
        )
    )

    story.append(Paragraph("Step 2: Run the Automated Safety Tests", h2_style))
    story.append(
        Paragraph(
            "Before downloading any real data, verify that all 19 built-in checks pass on your computer:",
            body_style,
        )
    )
    story.append(_code_block(["pytest -v"]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Step 3: Run the Preflight Check", h2_style))
    story.append(
        Paragraph(
            "This checks whether Binance and the Fear &amp; Greed website are reachable from your "
            "internet connection and checks whether your local database exists yet:",
            body_style,
        )
    )
    story.append(_code_block(["python -m src.check_sources"]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Step 4: Choose Your Mode (Offline vs. Online vs. Update)", h2_style))
    modes_table = [
        ["Command", "Who Should Use It", "What It Does"],
        [
            "python main.py --mode offline --train --skip-lstm",
            "Peer reviewers & beginners testing quickly",
            "Uses a pre-saved local database or `data/offline_snapshot.parquet` (or `--offline-url`) to train models and print simulation results in seconds.",
        ],
        [
            "python main.py --mode online --train --export-offline-snapshot",
            "First-time full setup",
            "Downloads full 15m history since 2020 into `data/market_data.db`, trains all models, evaluates validation, and saves `offline_snapshot.parquet`.",
        ],
        [
            "python main.py --mode offline --period test --confirm-frozen",
            "Final out-of-sample check",
            "Unlocks the frozen 2026 test evaluation after reviewing `reports/test_protocol.md`.",
        ],
        [
            "python main.py --mode update",
            "Automated 15-minute schedule (Cron)",
            "Fetches only new candles, checks freshness, scores the latest closed bar, manages pretend DRY_RUN positions, and alerts only on real events.",
        ],
    ]
    story.append(_styled_table(modes_table, [175, 115, 210]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Step 5: Optional Docker Run (Zero Python Setup Needed)", h2_style))
    story.append(
        _code_block(
            [
                "docker build -t aegis-alpha:latest .",
                "docker run --rm --env-file .env -v \"$(pwd)/data:/app/data\" -v \"$(pwd)/models:/app/models\" aegis-alpha:latest python main.py --mode offline --train --skip-lstm",
            ]
        )
    )

    # --- SECTION 4: INTERPRETING OUTPUTS & GLOSSARY ---
    story.append(Spacer(1, 10))
    story.append(Paragraph("4. How to Read the Output Results", h1_style))
    story.append(
        Paragraph(
            "When you run Aegis Alpha, it prints a comparison table and saves full details inside "
            "the <font name='Courier'>reports/</font> folder. Here is what each metric means in plain English:",
            body_style,
        )
    )
    metrics_table = [
        ["Metric Name", "Plain-English Meaning", "What Good Looks Like"],
        [
            "Total Return (%) & Final Equity",
            "Starting with $10,000, how much money was left at the end after paying fees and slippage.",
            "Higher than BTC Buy-and-Hold and the 5-Coin Basket on a risk-adjusted basis.",
        ],
        [
            "Sharpe Ratio",
            "How much reward you earned per unit of bumpy volatility (smoothness of returns).",
            "Above 1.0 is solid; negative means returns did not beat holding cash.",
        ],
        [
            "Max Drawdown (%)",
            "The worst peak-to-bottom drop experienced during the entire test.",
            "Smaller drop (closer to 0%) means less painful losses during crashes.",
        ],
        [
            "Avg Exposure (%)",
            "Percentage of time your money was actually invested in coins rather than sitting safely in cash.",
            "Buy-and-Hold is 100% exposed. A selective strategy may be exposed 10%-30% of the time.",
        ],
        [
            "Base Rate & Lift",
            "Base Rate is how often coins rose +0.5% by pure chance. Lift = (Strategy Precision / Base Rate).",
            "Lift > 1.0 means the model beats random guessing; Lift <= 1.0 means no edge.",
        ],
        [
            "Controls (`ctrl_*`)",
            "Comparison runs removing each gate (`ctrl_no_fg`, `ctrl_no_gates_050`) or picking random bars (`ctrl_random_matched`).",
            "The full 4-gate rule should beat both unfiltered signals and random entries.",
        ],
        [
            "Bootstrap 95% CI",
            "Day-by-day statistical confidence range for AUC and Sharpe (accounts for correlated coins).",
            "If the Sharpe 95% CI spans both negative and positive values, results are uncertain.",
        ],
    ]
    story.append(_styled_table(metrics_table, [125, 215, 160]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("5. Beginner Glossary", h1_style))
    glossary_table = [
        ["Term", "Simple Explanation"],
        ["OHLCV Candle", "A summary of one 15-minute window: Open, High, Low, Close price, and trading Volume."],
        ["SQLite WAL", "A single-file database (`data/market_data.db`) set to Write-Ahead Logging so readers and writers do not lock each other out."],
        ["Look-Ahead Bias", "Accidentally peeking at future data when training a model. Aegis Alpha blocks this with causal math, a 16-bar split embargo, and an automated test."],
        ["Stop-Loss / Take-Profit", "Automatic exit rules: sell if a trade drops -2% to cap losses (Stop-Loss), or sell if it rises +4% to lock in gains (Take-Profit)."],
        ["Slippage (bps)", "Tiny price difference between the expected open price and actual fill price (1 bp = 0.01%). Default is 2 bps (0.02%) per side."],
        ["Dry-Run vs. Testnet", "Dry-Run logs fake orders locally with zero network calls. Spot Testnet sends pretend orders to Binance's practice server using fake test funds."],
    ]
    story.append(_styled_table(glossary_table, [135, 365]))

    story.append(Spacer(1, 10))
    story.append(
        _callout_box(
            "Where to Look Next",
            "- Full feature list (40 indicators + 57 dummy columns): <b>docs/features.md</b><br/>"
            "- Frozen testing rules: <b>reports/test_protocol.md</b><br/>"
            "- Interactive notebooks: <b>notebooks/01_eda.ipynb</b> and <b>notebooks/02_workflow_runner.ipynb</b>",
            bg_hex="#F0FFF4",
            border_hex="#2F855A",
        )
    )

    doc.build(story)
    return output_path


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated beginner user guide PDF: {out} ({out.stat().st_size:,} bytes)")
