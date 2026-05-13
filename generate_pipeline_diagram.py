"""
Corrected RLHF Pipeline Overview Diagram
=========================================
All verified against source code:
  - H3 scale: -2/-1/0/+1/+2
  - D1: z-score · Spearman r · chi^2 · Mean Euclidean distance
  - D2c: r(correct, auto-quality proxy) < 0.30
  - R1: Stage 3 Composite (alignment · consistency · agreement-with-majority)
  - T1: R-score as sample weight
  - Q1: dimension weights shown (0.40/0.35/0.25)
  - R4: range [0.24, 0.75]
  - Convergence Analysis (Stage 8) feeds R2

Run:  python generate_pipeline_diagram.py
Output: pipeline_diagram_corrected.png
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

# ── Canvas ────────────────────────────────────────────────────────────────────
FW, FH = 26, 14
fig, ax = plt.subplots(figsize=(FW, 10))
ax.set_xlim(0, FW)
ax.set_ylim(4.5, FH)   # crop empty bottom; content lives in y=[5.4, 13.9]
ax.axis("off")
fig.patch.set_facecolor("white")

# ── Palette ───────────────────────────────────────────────────────────────────
BG1 = "#C8DCF0";  HD1 = "#1F4E79"   # S1 – blue
BG2 = "#FEECD0";  HD2 = "#7F3A00"   # S2 – orange
BG3 = "#EAD8F5";  HD3 = "#4B2880"   # S3 – purple
BG4 = "#D0EED8";  HD4 = "#1A5C28"   # S4 – green

C_BLUE   = "#2E75B6"   # H dashed box border/text
C_ORANGE = "#BF5415"   # D1, D3 box fill
C_OLIT   = "#FCDAB8"   # D2a-d lighter fill
C_STEEL  = "#3B5FAB"   # R boxes, Convergence
C_PURPLE = "#6B28A0"   # Q1
C_GREEN  = "#48792A"   # T boxes
ARC      = "#303030"   # arrow / label color

# ── Section x-boundaries [left, right] ───────────────────────────────────────
SX = [0.0, 5.0, 16.2, 20.0, 26.0]
#      S1         S2          S3          S4
S1C = (SX[0]+SX[1])/2   # 2.50
S2C = (SX[1]+SX[2])/2   # 10.60
S3C = (SX[2]+SX[3])/2   # 18.10
S4C = (SX[3]+SX[4])/2   # 23.00

# ── Section backgrounds ───────────────────────────────────────────────────────
for (x0, x1), bg in zip(zip(SX, SX[1:]), [BG1, BG2, BG3, BG4]):
    ax.add_patch(Rectangle((x0, 0), x1-x0, FH,
                            fc=bg, ec="#999999", lw=0.6, zorder=0))

# ── Section header labels ─────────────────────────────────────────────────────
for cx, label, hc in [
    (S1C, "① Human Evaluation",                              HD1),
    (S2C, "② Bias Detection & Correction — Novel Contribution", HD2),
    (S3C, "③ Quality Estimation",                            HD3),
    (S4C, "④ Reward Training",                               HD4),
]:
    ax.text(cx, 13.55, label, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white", zorder=10,
            bbox=dict(boxstyle="round,pad=0.38", fc=hc, ec="none"))

# ── Helpers ───────────────────────────────────────────────────────────────────
def rbox(cx, cy, w, h, text, fc, ec=None, tc="white", fs=7.5, fw="bold",
         lw=1.5, ls="-", zorder=2):
    if ec is None:
        ec = fc
    x0, y0 = cx - w/2, cy - h/2
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                 boxstyle="round,pad=0.07",
                                 fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder))
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fs, fontweight=fw, color=tc,
            multialignment="center", linespacing=1.35,
            zorder=zorder+1, clip_on=False)


def arr(x1, y1, x2, y2, label="", lc=ARC, lw=1.2, fs=6.4,
        italic=True, ha="center", conn="arc3,rad=0.0", lpos="mid"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=lc, lw=lw,
                               connectionstyle=conn), zorder=8)
    if label:
        if lpos == "mid":
            lx, ly = (x1+x2)/2, (y1+y2)/2
        else:
            lx, ly = lpos
        ax.text(lx, ly, label, ha=ha, va="center",
                fontsize=fs, style="italic" if italic else "normal", color=lc,
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.8), zorder=9)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — HUMAN EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
CX1 = S1C          # 2.50
BW  = 4.4          # box width
H_EC = "#5A8FBF"   # dashed border color

# H1
rbox(CX1, 12.2, BW, 1.0,
     "H1\nCode–Response Pairs\n267 unique pairs · 2 candidates",
     fc="white", ec=H_EC, tc=C_BLUE, fs=7.5, lw=1.3, ls="--")
arr(CX1, 11.7, CX1, 11.28, "presents pairs")

# H2
rbox(CX1, 10.88, BW, 0.78,
     "H2\n50 Human Raters\nRate each pair independently",
     fc="white", ec=H_EC, tc=C_BLUE, fs=7.5, lw=1.3, ls="--")
arr(CX1, 10.49, CX1, 10.12, "raters score each pair")

# H3
rbox(CX1, 9.68, BW, 0.82,
     "H3\n3-Dimension Rating\nCorrectness · Usefulness · Consistency\nscale  −2 / −1 / 0 / +1 / +2",
     fc="white", ec=H_EC, tc=C_BLUE, fs=7.0, lw=1.3, ls="--")
arr(CX1, 9.27, CX1, 8.93, "stored as")

# H4
rbox(CX1, 8.55, BW, 0.75,
     "H4\nRaw Annotation Data\nn = 305  ·  k = 50  ·  d = 3",
     fc="white", ec=H_EC, tc=C_BLUE, fs=7.5, lw=1.3, ls="--")

# Convergence Analysis (Stage 8 → R2)
rbox(CX1, 6.15, BW, 1.55,
     "Convergence Analysis\n(Stage 8 feeds R2)\n\nn = 305 · k = 50 · d = 3\n50 raters · 267 pairs",
     fc=C_STEEL, tc="white", fs=7.0)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — BIAS DETECTION & CORRECTION
# ══════════════════════════════════════════════════════════════════════════════
D1_CX = S2C           # 10.60
D1_W  = 10.8          # spans most of S2 (width 11.2)
D1_CY = 12.2
D1_H  = 0.95

# Dashed frame: "Bias-Aware Evaluation Framework"
ax.add_patch(FancyBboxPatch((5.1, 6.9), 10.9, 5.85,
                             boxstyle="round,pad=0.1", fc="none",
                             ec=C_STEEL, lw=1.8, ls="--", zorder=1))
ax.text(5.35, 12.62, "Bias-Aware Evaluation Framework",
        ha="left", va="center", fontsize=7.5, color=C_STEEL,
        style="italic", fontweight="bold", zorder=4)

# D1
rbox(D1_CX, D1_CY, D1_W, D1_H,
     "D1  Bias Detection\n"
     "z-score  ·  Spearman r  ·  χ²  ·  Mean Euclidean distance",
     fc=C_ORANGE, tc="white", fs=8.5, zorder=3)

# D2 sub-boxes — 4 columns inside S2
D2_Y  = 10.35
D2_H  = 1.30
D2_W  = 2.45
# S2 from 5.0 to 16.2 → width 11.2; 4 equal cols of 2.8 each
# centers: 5.0+1.4=6.4, +2.8=9.2, +2.8=12.0, +2.8=14.8
D2_XS = [6.35, 9.05, 11.75, 14.45]

D2_TEXTS = [
    "D2a\nLeniency / Strictness\nδ = μᵢ − μ̄\n6 / 50 raters",
    "D2b\nHalo Effect\nDim. inconsistency\n8 / 50 raters",
    "D2c\nCCD\nr(correct,\nauto-quality proxy)\n< 0.30\n4 / 50 raters",
    "D2d\nPositional Preference\nL/R asymmetry\n1 / 50 rater",
]
# Arrows D1 → D2 (straight down at each D2 x-center)
for dx in D2_XS:
    arr(dx, D1_CY - D1_H/2, dx, D2_Y + D2_H/2, lw=0.9)

for dx, txt in zip(D2_XS, D2_TEXTS):
    rbox(dx, D2_Y, D2_W, D2_H, txt,
         fc=C_OLIT, ec=C_ORANGE, tc="#4A2000", fs=6.9, lw=1.5, zorder=3)

# D3: Per-Rater Bias Correction
D3_CY = 8.65
D3_H  = 0.92
D3_W  = D1_W

# Arrows D2 → D3 (straight down at each D2 x-center, terminating on D3 top)
for dx in D2_XS:
    arr(dx, D2_Y - D2_H/2, dx, D3_CY + D3_H/2, lw=0.9)

# Label: "raw ratings (upper track)" from H4 to D1
arr(CX1 + BW/2, 8.55,
    D1_CX - D1_W/2, D1_CY,
    label="raw ratings\n(upper track)",
    conn="arc3,rad=-0.25",
    lpos=(4.35, 10.8))

rbox(D1_CX, D3_CY, D3_W, D3_H,
     "D3  Per-Rater Bias Correction\n"
     "m′ = m − δ  ·  consistency blended 30% toward correctness"
     "  ·  L/R asymmetry symmetrised 50%",
     fc=C_ORANGE, tc="white", fs=7.8, zorder=3)

# "corrected scores m'" — D3 right → Q1
arr(D1_CX + D3_W/2, D3_CY,
    20.1, D3_CY,
    label="corrected scores m′",
    lpos=(18.4, D3_CY + 0.28))

# ── Reliability boxes (R1–R4) ─────────────────────────────────────────────────
R_Y  = 6.15
R_H  = 1.55
R_W  = 2.55
# Align with D2 box centers
R_XS = D2_XS   # [6.35, 9.05, 11.75, 14.45]

R_TEXTS = [
    "R1\nStage 3 Composite\nalignment · consistency\nagreement-with-majority\nweight: 56.25 %",
    "R2\nConvergence Speed\nEvals to stability\nweight: 18.75 %",
    "R3\nJackknife Stability\nn* ≈ 14 – 18\nweight: 25.00 %",
    "R4\nR-score\nreliability [0.24, 0.75]\nbias penalty\n(max −20 %)",
]
for rx, rtxt in zip(R_XS, R_TEXTS):
    rbox(rx, R_Y, R_W, R_H, rtxt, fc=C_STEEL, tc="white", fs=7.0, zorder=3)

# Arrows R1 → R2 → R3 → R4
for i in range(3):
    arr(R_XS[i] + R_W/2, R_Y, R_XS[i+1] - R_W/2, R_Y)

# Label "raw ratings (lower track)" from H4 → R1
arr(CX1 + BW/2, 8.18,
    R_XS[0] - R_W/2, R_Y + 0.3,
    label="raw ratings\n(lower track)",
    conn="arc3,rad=0.2",
    lpos=(4.25, 7.2))

# Convergence → R2
arr(CX1 + BW/2, 6.15, R_XS[1] - R_W/2, R_Y, lw=1.0)

# R4 → Q1 ("rater weights R") — goes right into Q1 left side
arr(R_XS[3] + R_W/2, R_Y + 0.35,
    20.0, 6.8,
    label="rater weights R",
    lpos=(17.6, 6.35))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — QUALITY ESTIMATION
# ══════════════════════════════════════════════════════════════════════════════
Q1_CX = S3C          # 18.10
Q1_CY = 9.85
Q1_W  = 3.55
Q1_H  = 6.10

rbox(Q1_CX, Q1_CY, Q1_W, Q1_H,
     "Q1\nProbabilistic Quality Estimation\n\n"
     "Markov chain:\n{GOOD, MARGINAL, BAD}\n\n"
     "belief ← norm(\n  (belief @ T) ⊙ obs)\n\n"
     "Q-score =\n"
     "  0.70 × (correct×0.40\n"
     "  + useful×0.35\n"
     "  + consistent×0.25)\n"
     "  + 0.30 × Markov score\n\n"
     "Range: [0.002, 0.996]",
     fc=C_PURPLE, tc="white", fs=7.2, zorder=3)

# Q-score per pair → T1
arr(Q1_CX + Q1_W/2, Q1_CY + 1.8,
    S4C - 2.55, 12.2,
    label="Q-score per pair",
    conn="arc3,rad=-0.25",
    lpos=(21.2, 12.62))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — REWARD TRAINING
# ══════════════════════════════════════════════════════════════════════════════
TX = S4C    # 23.00
TW = 5.0

# T1
rbox(TX, 12.2, TW, 1.25,
     "T1\nReward Model\n"
     "CodeBERT encoder  ·  3 weighted classifiers\n"
     "R-score as sample weight",
     fc=C_GREEN, tc="white", fs=7.5, zorder=3)

arr(TX, 11.575, TX, 10.88, "reward function r(x,y)")

# T2
rbox(TX, 10.35, TW, 1.45,
     "T2\nRL Policy Optimisation\n"
     "PPO  ·  DPO  ·  SLiC  ·  GRPO\n"
     "Recommended: PPO\n"
     "accuracy 75.6 %  ·  β = +0.22\n"
     "(verbosity bias coefficient)",
     fc=C_GREEN, tc="white", fs=7.5, zorder=3)

arr(TX, 9.625, TX, 8.95, "optimised policy π")

# T3
rbox(TX, 8.45, TW, 1.0,
     "T3\nImproved Code Generation\n"
     "Reward signal corrected for rater bias\n"
     "10 / 267 verdicts changed",
     fc=C_GREEN, tc="white", fs=7.5, zorder=3)


# ── Save ──────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0)
plt.savefig("pipeline_diagram_corrected.png", dpi=160,
            bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close()
print("Saved: pipeline_diagram_corrected.png")
