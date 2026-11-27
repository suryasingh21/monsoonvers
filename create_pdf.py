#!/usr/bin/env python3
"""
Create a 2-page PDF for MonsoonVerse hackathon submission.
"""
from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 5, 'MonsoonVerse - Yugaantar DevForge Hackathon Track 2', align='C')
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def section_title(self, title):
        self.set_font('Helvetica', 'B', 12)
        self.set_text_color(0, 70, 130)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(0, 70, 130)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def body_text(self, text):
        self.set_font('Helvetica', '', 9)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 4.5, text)
        self.ln(1)

    def bullet(self, text, indent=10):
        self.set_font('Helvetica', '', 9)
        self.set_text_color(30, 30, 30)
        x = self.get_x()
        self.set_x(x + indent)
        self.cell(4, 4.5, '-')
        self.multi_cell(0, 4.5, text)
        self.ln(0.5)

pdf = PDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)
pdf.add_page()

# ===== PAGE 1 =====
# Title
pdf.set_font('Helvetica', 'B', 22)
pdf.set_text_color(0, 50, 100)
pdf.cell(0, 12, 'MonsoonVerse', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.set_font('Helvetica', '', 12)
pdf.set_text_color(80, 80, 80)
pdf.cell(0, 7, 'AI-Powered South Asian Monsoon & Extreme Weather Forecasting', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.ln(2)
pdf.set_font('Helvetica', 'I', 10)
pdf.set_text_color(100, 100, 100)
pdf.cell(0, 6, 'Yugaantar DevForge Hackathon - Track 2 Submission', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.ln(4)

# Executive Summary
pdf.section_title('Executive Summary')
pdf.body_text(
    'MonsoonVerse is an end-to-end deep learning forecasting system designed specifically for South Asian '
    'monsoon dynamics and extreme weather events. Built on WeatherBench 2 (WB2) reanalysis data (2000-2023) '
    'combined with ARCO ERA5 climate streams, MonsoonVerse implements a custom U-Net architecture to predict '
    '6 critical atmospheric variables across a high-resolution 32x36 regional grid over South Asia '
    '(Lat 6.5N-37.5N, Lon 65.5E-100.5E) at daily resolution up to 14 days ahead.'
)

# Architecture
pdf.section_title('Core Architecture')
pdf.bullet('Custom U-Net Forecaster (~7.8M parameters): 3-day history (T-2, T-1, T) across 6 channels + static fields (land-sea mask, orography) -> autoregressive rollouts T+1 through T+14')
pdf.bullet('6-Channel Atmospheric State: t2m (2m temp, K), tp (precipitation, mm/day), u10/v10 (10m wind, m/s), msl (pressure, Pa), tcwv (water vapor, kg/m2)')
pdf.bullet('Physical Consistency: Enforces non-negative precipitation (tp >= 0) and finite numerical bounds across all autoregressive steps')
pdf.bullet('Multiverse Scenario Engine: Interactive perturbation scenarios - Warm Ocean Anomaly (+3K t2m, +15% tcwv over Bay of Bengal), Monsoon Stall (-40% wind over Arabian Sea), Null/Baseline')

# Training
pdf.section_title('Training & Data')
pdf.bullet('Dataset: 8,512 samples (WB2 2000-2023 + ARCO ERA5 2023+), 80/10/10 train/val/test split')
pdf.bullet('Training: CPU-only, batch_size=8, Adam lr=1e-3, 20 epochs, early stopping (patience=5)')
pdf.bullet('Best Model: Epoch 19, val_loss=0.132335 (checkpoints/best_model.pt)')
pdf.bullet('Normalization: Channel-wise z-score from 2005-2021 training data; static fields from preprocessed_data.npz')

# API & Dashboard
pdf.section_title('API & Interactive Dashboard')
pdf.bullet('FastAPI backend adhering to MonsoonVerse API Contract: POST /health, POST /simulate')
pdf.bullet('Input: init_states[3,6,32,36], doy_sincos[2], steps (1-14), perturbation[6,32,36]|null')
pdf.bullet('Output: rollout[steps,6,32,36] with sub-50ms inference latency on CPU')
pdf.bullet('Interactive Web Dashboard (GET /): 5 tabs - Overview, Heatmaps (6-channel custom colormaps), Time Series, Statistics, Difference Maps (scenario anomalies)')
pdf.bullet('Scenario Comparison Grid: Runs all 4 perturbation types side-by-side with visual diff maps')

# ===== PAGE 2 =====
pdf.add_page()

# Performance Table
pdf.section_title('Verified Model Performance (Test Set: N=852 samples)')
pdf.body_text(
    'Evaluated autoregressively over 10-day rollouts against Persistence and Climatology baselines:'
)

# Table header
pdf.set_font('Helvetica', 'B', 8)
pdf.set_fill_color(0, 70, 130)
pdf.set_text_color(255, 255, 255)
col_widths = [22, 22, 22, 22, 28, 28]
headers = ['Channel', 'Model RMSE', 'Persist RMSE', 'Clim RMSE', 'Skill vs Persist', 'Skill vs Clim']
for i, h in enumerate(headers):
    pdf.cell(col_widths[i], 6, h, border=1, fill=True, align='C')
pdf.ln()

# Table data
pdf.set_font('Helvetica', '', 8)
pdf.set_text_color(30, 30, 30)
data = [
    ['t2m (K)', '2.7450', '1.9352', '1.8083', '-0.4185', '-0.5180'],
    ['tp (mm/day)', '5.6624', '7.3358', '5.4234', '+0.2281', '-0.0441'],
    ['u10 (m/s)', '1.6610', '1.9205', '1.5262', '+0.1351', '-0.0883'],
    ['v10 (m/s)', '1.4841', '1.7853', '1.3890', '+0.1687', '-0.0685'],
    ['msl (Pa)', '305.11', '333.13', '270.41', '+0.0841', '-0.1283'],
    ['tcwv (kg/m2)', '6.9556', '7.1653', '6.1876', '+0.0293', '-0.1241'],
]
for row in data:
    fill = False
    for i, cell in enumerate(row):
        align = 'L' if i == 0 else 'C'
        pdf.cell(col_widths[i], 5.5, cell, border=1, align=align, fill=fill)
    pdf.ln()

pdf.ln(3)
pdf.set_font('Helvetica', 'B', 9)
pdf.set_text_color(0, 70, 130)
pdf.cell(0, 5, 'Key Finding: Model beats persistence by +22.8% on precipitation (tp) forecasting.', new_x="LMARGIN", new_y="NEXT")
pdf.set_font('Helvetica', '', 9)
pdf.set_text_color(30, 30, 30)
pdf.body_text(
    'Positive skill over persistence across rainfall (tp), winds (u10, v10), pressure (msl), and '
    'column water vapor (tcwv). Temperature (t2m) shows lower skill vs persistence - expected for '
    'short-range autoregressive models where persistence is a strong baseline.'
)

# Per-step Skill
pdf.section_title('Autoregressive Skill Degradation (10-day horizon)')
pdf.body_text(
    'Per-step skill vs persistence shows rainfall skill peaks at day 2 (+24.7%) and remains positive '
    'through day 10. Wind skill improves through day 3-4 (+22%), then gradually decays. Temperature '
    'skill remains negative (persistence stronger for short-term temp). Full per-step matrix in '
    'results/evaluation_results.json.'
)

# Quickstart
pdf.section_title('Quickstart')
pdf.set_font('Helvetica', '', 9)
pdf.set_text_color(30, 30, 30)
pdf.bullet('Install: pip install torch numpy fastapi uvicorn')
pdf.bullet('Run API: python3 serve.py --port 8000')
pdf.bullet('Open Dashboard: http://localhost:8000')
pdf.bullet('Run Evaluation: python3 evaluate.py')

# Files & Reproducibility
pdf.section_title('Key Files & Reproducibility')
pdf.bullet('serve.py - Full API server + dashboard (entry point)')
pdf.bullet('train.py - Training loop with checkpointing & early stopping')
pdf.bullet('evaluate.py - Test set evaluation (MAE, RMSE, skill scores, 10-day AR rollout)')
pdf.bullet('checkpoints/best_model.pt - Trained weights (epoch 19, val_loss=0.1323)')
pdf.bullet('extended_preprocessed_data.npz - 8,512 samples, 3x6x32x36 normalized')
pdf.bullet('results/evaluation_results.json - Complete metrics including per-step skill')
pdf.bullet('README.md - Full documentation with architecture, API contract, performance tables')

# Submission Note
pdf.ln(2)
pdf.set_font('Helvetica', 'B', 9)
pdf.set_text_color(0, 70, 130)
pdf.cell(0, 5, 'Submission Package', new_x="LMARGIN", new_y="NEXT")
pdf.set_font('Helvetica', '', 9)
pdf.set_text_color(30, 30, 30)
pdf.body_text(
    'This repository contains the complete MonsoonVerse prototype: trained model, API server, '
    'interactive dashboard, evaluation pipeline, and documentation. All code runs on CPU-only '
    'infrastructure. The dashboard provides live scenario exploration with 6-channel heatmaps, '
    'time-series degradation charts, statistics tables, and spatial difference maps for perturbation '
    'analysis - fulfilling all Track 2 requirements for multiverse climate scenario forecasting.'
)

# Save
output_path = '/Users/suryagautam/Downloads/MonsoonVerse/MonsoonVerse_Hackathon_Submission.pdf'
pdf.output(output_path)
print(f'PDF created: {output_path}')
print(f'Pages: {pdf.pages_count}')