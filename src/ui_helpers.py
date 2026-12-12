"""UI helper functions for theming, chat export, and support ticket views."""

from datetime import datetime, timezone
from typing import Any

# Dark and Light color palettes aligned with .streamlit/config.toml
DARK_PALETTE: dict[str, str] = {
    "bg": "#0B1020",
    "sidebar_bg": "#080D18",
    "card_bg": "#111A2E",
    "surface_bg": "#1B2740",
    "input_bg": "#1B2740",
    "border": "#1F2D4A",
    "input_border": "#2A3B5E",
    "accent": "#6366F1",
    "accent_secondary": "#8B5CF6",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "text": "#F8FAFC",
    "muted_text": "#94A3B8",
    "hero_sub": "#CBD5E1",
    "app_gradient": (
        "radial-gradient(circle at 88% 8%, rgba(139, 92, 246, 0.16) 0%, "
        "rgba(11, 16, 32, 0) 44%), linear-gradient(180deg, #0B1020 0%, #0E1428 100%)"
    ),
    "hero_gradient": "linear-gradient(135deg, #111A2E 0%, #27246B 55%, #5B21B6 100%)",
    "hero_border": "rgba(139, 92, 246, 0.38)",
    "card_shadow": "0 8px 24px rgba(0, 0, 0, 0.28)",
    "glow_shadow": "0 0 0 1px rgba(99, 102, 241, 0.4), 0 8px 22px rgba(99, 102, 241, 0.2)",
    "info_bg": "rgba(99, 102, 241, 0.14)",
    "info_border": "rgba(99, 102, 241, 0.35)",
    "info_text": "#E0E7FF",
    "status_bg": "rgba(34, 197, 94, 0.12)",
    "status_border": "rgba(34, 197, 94, 0.35)",
    "success_text": "#BBF7D0",
    "warn_bg": "rgba(245, 158, 11, 0.12)",
    "warn_border": "rgba(245, 158, 11, 0.35)",
    "warn_text": "#FDE68A",
    "error_bg": "rgba(239, 68, 68, 0.14)",
    "error_border": "rgba(239, 68, 68, 0.38)",
    "error_text": "#FECACA",
}

LIGHT_PALETTE: dict[str, str] = {
    "bg": "#F8FAFC",
    "sidebar_bg": "#FFFFFF",
    "card_bg": "#FFFFFF",
    "surface_bg": "#F1F5F9",
    "input_bg": "#FFFFFF",
    "border": "#E2E8F0",
    "input_border": "#CBD5E1",
    "accent": "#4F46E5",
    "accent_secondary": "#7C3AED",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "text": "#0F172A",
    "muted_text": "#64748B",
    "hero_sub": "#475569",
    "app_gradient": (
        "radial-gradient(circle at 88% 8%, rgba(124, 58, 237, 0.08) 0%, "
        "rgba(248, 250, 252, 0) 44%), linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%)"
    ),
    "hero_gradient": "linear-gradient(135deg, #EEF2FF 0%, #E0E7FF 55%, #EDE9FE 100%)",
    "hero_border": "#C7D2FE",
    "card_shadow": "0 4px 16px rgba(15, 23, 42, 0.06)",
    "glow_shadow": "0 0 0 1px rgba(79, 70, 229, 0.28), 0 8px 18px rgba(79, 70, 229, 0.12)",
    "info_bg": "#EFF6FF",
    "info_border": "#BFDBFE",
    "info_text": "#1E3A8A",
    "status_bg": "rgba(34, 197, 94, 0.10)",
    "status_border": "rgba(34, 197, 94, 0.35)",
    "success_text": "#166534",
    "warn_bg": "rgba(245, 158, 11, 0.10)",
    "warn_border": "rgba(245, 158, 11, 0.35)",
    "warn_text": "#92400E",
    "error_bg": "#FEF2F2",
    "error_border": "#FECACA",
    "error_text": "#991B1B",
}


def build_theme_css(dark_mode: bool = True) -> str:
    """Return CSS rules for either the Dark or Light SaaS palette."""
    palette = DARK_PALETTE if dark_mode else LIGHT_PALETTE

    return f"""
:root {{
    --opspilot-bg: {palette["bg"]};
    --opspilot-sidebar-bg: {palette["sidebar_bg"]};
    --opspilot-card-bg: {palette["card_bg"]};
    --opspilot-surface-bg: {palette["surface_bg"]};
    --opspilot-input-bg: {palette["input_bg"]};
    --opspilot-border: {palette["border"]};
    --opspilot-input-border: {palette["input_border"]};
    --opspilot-accent: {palette["accent"]};
    --opspilot-accent-secondary: {palette["accent_secondary"]};
    --opspilot-success: {palette["success"]};
    --opspilot-warning: {palette["warning"]};
    --opspilot-text: {palette["text"]};
    --opspilot-muted-text: {palette["muted_text"]};
    --opspilot-hero-sub: {palette["hero_sub"]};
    --opspilot-app-gradient: {palette["app_gradient"]};
    --opspilot-hero-gradient: {palette["hero_gradient"]};
    --opspilot-hero-border: {palette["hero_border"]};
    --opspilot-card-shadow: {palette["card_shadow"]};
    --opspilot-glow-shadow: {palette["glow_shadow"]};
    --opspilot-info-bg: {palette["info_bg"]};
    --opspilot-info-border: {palette["info_border"]};
    --opspilot-info-text: {palette["info_text"]};
    --opspilot-status-bg: {palette["status_bg"]};
    --opspilot-status-border: {palette["status_border"]};
    --opspilot-success-text: {palette["success_text"]};
    --opspilot-warn-bg: {palette["warn_bg"]};
    --opspilot-warn-border: {palette["warn_border"]};
    --opspilot-warn-text: {palette["warn_text"]};
    --opspilot-error-bg: {palette["error_bg"]};
    --opspilot-error-border: {palette["error_border"]};
    --opspilot-error-text: {palette["error_text"]};
}}

/* Main application canvas and top header */
.stApp,
[data-testid="stAppViewContainer"] {{
    background: var(--opspilot-app-gradient);
    background-color: var(--opspilot-bg);
    color: var(--opspilot-text);
}}

.stApp [data-testid="stHeader"] {{
    background: transparent;
    color: var(--opspilot-text);
}}

.stApp [data-testid="stHeader"] button,
.stApp [data-testid="stHeader"] span,
.stApp [data-testid="stHeader"] svg,
.stApp [data-testid="stSidebarCollapseButton"] button,
.stApp [data-testid="stSidebarCollapseButton"] span,
.stApp [data-testid="stSidebarCollapseButton"] svg,
.stApp [data-testid="stExpandSidebarButton"] button,
.stApp [data-testid="stExpandSidebarButton"] span,
.stApp [data-testid="stExpandSidebarButton"] svg {{
    color: var(--opspilot-muted-text);
    fill: currentColor;
}}

/* Sidebar navigation panel */
[data-testid="stSidebar"] {{
    background-color: var(--opspilot-sidebar-bg);
    border-right: 1px solid var(--opspilot-border);
    color: var(--opspilot-text);
}}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {{
    color: var(--opspilot-text);
}}

/* Sidebar active navigation pill */
.st-key-active_page [role="radiogroup"] {{
    gap: 0.35rem;
}}

.st-key-active_page [role="radiogroup"] label {{
    border-radius: 10px;
    padding: 0.45rem 0.7rem;
    border: 1px solid transparent;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}

.st-key-active_page [role="radiogroup"] label:hover {{
    background-color: var(--opspilot-surface-bg);
    border-color: var(--opspilot-border);
}}

.st-key-active_page [role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(90deg, var(--opspilot-accent), var(--opspilot-accent-secondary));
    border-color: transparent;
    box-shadow: var(--opspilot-glow-shadow);
}}

.st-key-active_page [role="radiogroup"] label:has(input:checked) p,
.st-key-active_page [role="radiogroup"] label:has(input:checked) span {{
    color: #FFFFFF;
    font-weight: 600;
}}

/* Main typography and inline code */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label {{
    color: var(--opspilot-text);
}}

.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    color: var(--opspilot-muted-text);
}}

.stApp [data-testid="stAppViewContainer"] code,
.stApp [data-testid="stSidebar"] code {{
    background-color: var(--opspilot-surface-bg);
    color: var(--opspilot-text);
    border-radius: 6px;
    padding: 0.1rem 0.4rem;
}}

/* Branded hero banner */
.stApp .st-key-hero_banner,
.stApp .st-key-tickets_hero,
.stApp .st-key-auth_hero {{
    background: var(--opspilot-hero-gradient);
    border: 1px solid var(--opspilot-hero-border);
    border-radius: 14px;
    box-shadow: var(--opspilot-card-shadow);
    padding: 1.2rem 1.45rem;
    height: auto;
    min-height: 0;
    overflow: visible;
    text-align: left;
}}

.stApp .st-key-hero_banner [data-testid="stLayoutWrapper"],
.stApp .st-key-tickets_hero [data-testid="stLayoutWrapper"],
.stApp .st-key-auth_hero [data-testid="stLayoutWrapper"],
.stApp .st-key-hero_banner [data-testid="stVerticalBlock"],
.stApp .st-key-tickets_hero [data-testid="stVerticalBlock"],
.stApp .st-key-auth_hero [data-testid="stVerticalBlock"],
.stApp .st-key-hero_banner [data-testid="stHorizontalBlock"] {{
    height: auto;
    overflow: visible;
    min-width: 0;
}}

/* Neutralize Streamlit's default -1rem Markdown/Caption bottom margin inside hero cards */
.stApp .st-key-hero_banner [data-testid="stMarkdownContainer"],
.stApp .st-key-tickets_hero [data-testid="stMarkdownContainer"],
.stApp .st-key-auth_hero [data-testid="stMarkdownContainer"],
.stApp .st-key-hero_banner [data-testid="stCaptionContainer"],
.stApp .st-key-tickets_hero [data-testid="stCaptionContainer"],
.stApp .st-key-auth_hero [data-testid="stCaptionContainer"] {{
    margin-bottom: 0;
    overflow: visible;
    text-align: left;
}}

.stApp .st-key-hero_banner h1,
.stApp .st-key-tickets_hero h1,
.stApp .st-key-auth_hero h1 {{
    font-size: 1.85rem;
    line-height: 1.25;
    padding: 0;
    margin: 0;
    text-align: left;
}}

.stApp .st-key-hero_banner [data-testid="stHeadingWithActionElements"],
.stApp .st-key-tickets_hero [data-testid="stHeadingWithActionElements"],
.stApp .st-key-auth_hero [data-testid="stHeadingWithActionElements"] {{
    justify-content: flex-start;
}}

.stApp .st-key-hero_banner [data-testid="stMarkdownContainer"] p,
.stApp .st-key-tickets_hero [data-testid="stMarkdownContainer"] p,
.stApp .st-key-auth_hero [data-testid="stMarkdownContainer"] p {{
    margin: 0;
    line-height: 1.45;
    text-align: left;
}}

.stApp .st-key-hero_banner [data-testid="stCaptionContainer"] p,
.stApp .st-key-tickets_hero [data-testid="stCaptionContainer"] p,
.stApp .st-key-auth_hero [data-testid="stCaptionContainer"] p {{
    color: var(--opspilot-hero-sub);
    font-size: 0.92rem;
    line-height: 1.45;
    margin: 0;
    text-align: left;
}}

/* Suggested question cards on welcome screen */
.stApp div[class*="st-key-suggestion_btn_"] [data-testid="stButton"] button {{
    background-color: var(--opspilot-card-bg);
    border: 1px solid var(--opspilot-border);
    border-radius: 12px;
    min-height: 80px;
    padding: 0.9rem 1.05rem;
    box-shadow: var(--opspilot-card-shadow);
    justify-content: flex-start;
    text-align: left;
    white-space: normal;
    line-height: 1.35;
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}}

.stApp div[class*="st-key-suggestion_btn_"] [data-testid="stButton"] button:hover {{
    border-color: var(--opspilot-accent);
    box-shadow: var(--opspilot-glow-shadow);
    transform: translateY(-2px);
}}

/* Chat message bubbles, metrics, and expandable cards */
.stApp [data-testid="stChatMessage"],
.stApp [data-testid="stExpander"],
.stApp [data-testid="stMetric"],
.stApp div[class*="st-key-citation_card_"],
.stApp div[class*="st-key-created_ticket_card_"],
.stApp div[class*="st-key-ticket_card_"],
.stApp .st-key-ticket_empty_card {{
    background-color: var(--opspilot-card-bg);
    border: 1px solid var(--opspilot-border);
    border-radius: 12px;
    box-shadow: var(--opspilot-card-shadow);
}}

.stApp [data-testid="stMetric"] {{
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}}

.stApp [data-testid="stMetric"]:hover {{
    border-color: var(--opspilot-accent);
}}

.stApp [data-testid="stChatMessage"] {{
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.7rem;
}}

.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricLabel"] p {{
    color: var(--opspilot-muted-text);
}}

.stApp [data-testid="stMetricValue"] {{
    color: var(--opspilot-text);
}}

/* Sidebar file uploader dropzone, button, instructions, and staged file chips */
.stApp [data-testid="stSidebar"] [data-testid="stFileUploader"] {{
    background: transparent;
}}

.stApp [data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg,
.stApp [data-testid="stAppViewContainer"] [data-testid="stTooltipHoverTarget"] svg {{
    color: var(--opspilot-muted-text);
    fill: currentColor;
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
    background-color: var(--opspilot-surface-bg);
    color: var(--opspilot-text);
    border: 1.5px dashed var(--opspilot-input-border);
    border-radius: 12px;
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--opspilot-accent);
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{
    background-color: var(--opspilot-card-bg);
    color: var(--opspilot-text);
    border: 1px solid var(--opspilot-input-border);
    border-radius: 10px;
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button span,
.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button p,
.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button svg {{
    color: var(--opspilot-text);
    fill: currentColor;
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover,
.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:focus-visible,
.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:active {{
    background-color: var(--opspilot-card-bg);
    border-color: var(--opspilot-accent);
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"],
.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzone"] small {{
    background-color: transparent;
    color: var(--opspilot-muted-text);
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileChip"] {{
    background-color: var(--opspilot-card-bg);
    border: 1px solid var(--opspilot-input-border);
    border-radius: 10px;
    color: var(--opspilot-text);
}}

.stApp [data-testid="stSidebar"] [data-testid="stFileChipName"],
.stApp [data-testid="stSidebar"] [data-testid="stFileChip"] [data-testid="stFileChipDeleteBtn"] button {{
    color: var(--opspilot-text);
}}

/* Prominent floating bottom chat bar and inner container */
.stApp [data-testid="stBottom"],
.stApp [data-testid="stBottom"] > div,
.stApp [data-testid="stBottomBlockContainer"] {{
    background-color: var(--opspilot-bg);
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stChatInput"] {{
    background-color: transparent;
    border: none;
    box-shadow: none;
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stChatInput"] > div {{
    background-color: var(--opspilot-input-bg);
    color: var(--opspilot-text);
    border: 1px solid var(--opspilot-input-border);
    border-radius: 14px;
    box-shadow: var(--opspilot-card-shadow);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stChatInput"] > div:focus-within {{
    border-color: var(--opspilot-accent);
    box-shadow: var(--opspilot-glow-shadow);
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stChatInputTextArea"] {{
    background-color: transparent;
    border: none;
    box-shadow: none;
    color: var(--opspilot-text);
    caret-color: var(--opspilot-accent);
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stChatInputTextArea"]::placeholder {{
    color: var(--opspilot-muted-text);
    opacity: 1;
}}

/* Search text input and status filter selectbox */
.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputRootElement"],
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] [role="group"] {{
    background-color: var(--opspilot-input-bg);
    color: var(--opspilot-text);
    border: 1px solid var(--opspilot-input-border);
    border-radius: 12px;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputRootElement"]:focus-within,
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] [role="group"]:focus-within,
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] [role="group"][data-focus-within] {{
    border-color: var(--opspilot-accent);
    box-shadow: var(--opspilot-glow-shadow);
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputField"],
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] input {{
    background-color: transparent;
    border: none;
    color: var(--opspilot-text);
    -webkit-text-fill-color: var(--opspilot-text);
    caret-color: var(--opspilot-accent);
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputField"]::placeholder,
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] input::placeholder {{
    color: var(--opspilot-muted-text);
    opacity: 1;
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputClearButton"],
.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputRootElement"] button,
.stApp [data-testid="stAppViewContainer"] [data-testid="stTextInputRootElement"] svg,
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] button,
.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] svg {{
    color: var(--opspilot-text);
    fill: currentColor;
}}

/* Auth forms and tabs */
.stApp [data-testid="stAppViewContainer"] [data-testid="stForm"] {{
    background-color: var(--opspilot-card-bg);
    border: 1px solid var(--opspilot-border);
    border-radius: 14px;
    box-shadow: var(--opspilot-card-shadow);
    padding: 1.25rem;
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stTabs"] button[role="tab"] {{
    color: var(--opspilot-muted-text);
    font-weight: 600;
}}

.stApp [data-testid="stAppViewContainer"] [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: var(--opspilot-text);
}}

/* Selectbox dropdown portal (mounted under document.body) */
body div[data-testid="stSelectboxVirtualDropdown"],
body div[data-testid="stSelectboxVirtualDropdown"] ul {{
    background-color: var(--opspilot-card-bg);
    color: var(--opspilot-text);
    border-color: var(--opspilot-input-border);
}}

body div[data-testid="stSelectboxVirtualDropdown"] {{
    border: 1px solid var(--opspilot-input-border);
    border-radius: 12px;
    box-shadow: var(--opspilot-card-shadow);
}}

body div[data-testid="stSelectboxVirtualDropdown"] [role="option"],
body div[data-testid="stSelectboxVirtualDropdown"] [role="option"] [data-item-hl],
body div[data-testid="stSelectboxVirtualDropdown"] li {{
    background-color: transparent;
    color: var(--opspilot-text);
}}

body div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered] [data-item-hl],
body div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused] [data-item-hl],
body div[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover [data-item-hl],
body div[data-testid="stSelectboxVirtualDropdown"] li:hover {{
    background-color: var(--opspilot-surface-bg);
    color: var(--opspilot-text);
}}

body div[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] [data-item-hl] {{
    background-color: var(--opspilot-surface-bg);
    color: var(--opspilot-accent);
    font-weight: 600;
}}

/* Alerts (info, success, warning, error) and Support Tickets empty-state card */
.stApp [data-testid="stAlertContainer"] {{
    background-color: var(--opspilot-surface-bg);
    border: 1px solid var(--opspilot-input-border);
    border-radius: 10px;
    color: var(--opspilot-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
    background-color: var(--opspilot-info-bg);
    border-color: var(--opspilot-info-border);
    color: var(--opspilot-info-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) p,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) span,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) svg,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertTitle"],
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertDynamicIcon"] {{
    color: var(--opspilot-info-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
    background-color: var(--opspilot-status-bg);
    border-color: var(--opspilot-status-border);
    color: var(--opspilot-success-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) p,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) span,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) svg,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertTitle"],
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertDynamicIcon"] {{
    color: var(--opspilot-success-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
    background-color: var(--opspilot-warn-bg);
    border-color: var(--opspilot-warn-border);
    color: var(--opspilot-warn-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) p,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) span,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) svg,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertTitle"],
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertDynamicIcon"] {{
    color: var(--opspilot-warn-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
    background-color: var(--opspilot-error-bg);
    border-color: var(--opspilot-error-border);
    color: var(--opspilot-error-text);
}}

.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) span,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) svg,
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertTitle"],
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertDynamicIcon"] {{
    color: var(--opspilot-error-text);
}}

.stApp .st-key-ticket_empty_card [data-testid="stAlertContainer"] {{
    background-color: var(--opspilot-surface-bg);
    border-color: var(--opspilot-input-border);
    color: var(--opspilot-text);
}}

.stApp .st-key-ticket_empty_card [data-testid="stAlertContainer"] p,
.stApp .st-key-ticket_empty_card [data-testid="stAlertContainer"] span {{
    color: var(--opspilot-text);
}}

.stApp .st-key-ticket_empty_card [data-testid="stAlertDynamicIcon"],
.stApp .st-key-ticket_empty_card [data-testid="stAlertDynamicIcon"] span,
.stApp .st-key-ticket_empty_card [data-testid="stAlertDynamicIcon"] svg {{
    color: var(--opspilot-accent);
}}

/* Primary and secondary buttons */
.stApp [data-testid="stButton"] button,
.stApp [data-testid="stFormSubmitButton"] button,
.stApp [data-testid="stDownloadButton"] button {{
    border-radius: 10px;
    border: 1px solid var(--opspilot-input-border);
    background-color: var(--opspilot-card-bg);
    color: var(--opspilot-text);
    transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease;
}}

.stApp [data-testid="stButton"] button p,
.stApp [data-testid="stButton"] button span,
.stApp [data-testid="stButton"] button svg,
.stApp [data-testid="stFormSubmitButton"] button p,
.stApp [data-testid="stFormSubmitButton"] button span,
.stApp [data-testid="stFormSubmitButton"] button svg,
.stApp [data-testid="stDownloadButton"] button p,
.stApp [data-testid="stDownloadButton"] button span,
.stApp [data-testid="stDownloadButton"] button svg {{
    color: var(--opspilot-text);
    fill: currentColor;
}}

.stApp [data-testid="stButton"] button:disabled,
.stApp [data-testid="stFormSubmitButton"] button:disabled,
.stApp [data-testid="stDownloadButton"] button:disabled {{
    background-color: var(--opspilot-surface-bg);
    border-color: var(--opspilot-border);
    color: var(--opspilot-muted-text);
    opacity: 0.72;
}}

.stApp [data-testid="stButton"] button:disabled p,
.stApp [data-testid="stButton"] button:disabled span,
.stApp [data-testid="stButton"] button:disabled svg,
.stApp [data-testid="stFormSubmitButton"] button:disabled p,
.stApp [data-testid="stFormSubmitButton"] button:disabled span,
.stApp [data-testid="stFormSubmitButton"] button:disabled svg,
.stApp [data-testid="stDownloadButton"] button:disabled p,
.stApp [data-testid="stDownloadButton"] button:disabled span,
.stApp [data-testid="stDownloadButton"] button:disabled svg {{
    color: var(--opspilot-muted-text);
}}

.stApp [data-testid="stButton"] button:hover:not(:disabled),
.stApp [data-testid="stFormSubmitButton"] button:hover:not(:disabled),
.stApp [data-testid="stDownloadButton"] button:hover:not(:disabled) {{
    border-color: var(--opspilot-accent);
}}

.stApp [data-testid="stButton"] button[kind="primary"],
.stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
.stApp [data-testid="stFormSubmitButton"] button[kind="primary"],
.stApp [data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"],
.stApp [data-testid="stChatInputSubmitButton"]:not(:disabled) {{
    background: linear-gradient(135deg, var(--opspilot-accent), var(--opspilot-accent-secondary));
    border-color: transparent;
    color: #FFFFFF;
    border-radius: 10px;
    box-shadow: var(--opspilot-glow-shadow);
}}

.stApp [data-testid="stButton"] button[kind="primary"] p,
.stApp [data-testid="stButton"] button[kind="primary"] span,
.stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"] span,
.stApp [data-testid="stFormSubmitButton"] button[kind="primary"] p,
.stApp [data-testid="stFormSubmitButton"] button[kind="primary"] span,
.stApp [data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"] span,
.stApp [data-testid="stChatInputSubmitButton"]:not(:disabled) svg {{
    color: #FFFFFF;
    fill: currentColor;
}}

.stApp [data-testid="stChatInputSubmitButton"]:disabled {{
    background: var(--opspilot-surface-bg);
    background-color: var(--opspilot-surface-bg);
    color: var(--opspilot-muted-text);
    border-radius: 10px;
    box-shadow: none;
}}

.stApp [data-testid="stChatInputSubmitButton"]:disabled svg {{
    fill: currentColor;
}}

/* Body-mounted tooltips and toast notifications */
body div[data-testid="stTooltipContent"],
body div[data-testid="stToast"] {{
    background-color: var(--opspilot-card-bg);
    color: var(--opspilot-text);
    border: 1px solid var(--opspilot-input-border);
    box-shadow: var(--opspilot-card-shadow);
}}

body div[data-testid="stToast"] p,
body div[data-testid="stToast"] span {{
    color: var(--opspilot-text);
}}

/* Compact circular Moon/Sun theme toggle button in sidebar */
[data-testid="stSidebar"] .st-key-theme_toggle_btn {{
    display: flex;
    justify-content: flex-end;
}}

[data-testid="stSidebar"] .st-key-theme_toggle_btn button {{
    width: 38px;
    height: 38px;
    min-width: 38px;
    min-height: 38px;
    padding: 0;
    border-radius: 9999px;
    border: 1px solid var(--opspilot-input-border);
    background-color: var(--opspilot-surface-bg);
    color: var(--opspilot-text);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: var(--opspilot-card-shadow);
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
}}

[data-testid="stSidebar"] .st-key-theme_toggle_btn button span,
[data-testid="stSidebar"] .st-key-theme_toggle_btn button svg {{
    color: var(--opspilot-text);
    fill: currentColor;
}}

[data-testid="stSidebar"] .st-key-theme_toggle_btn button:hover {{
    border-color: var(--opspilot-accent);
    box-shadow: var(--opspilot-glow-shadow);
    transform: translateY(-1px);
}}

.opspilot-sidebar-label {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--opspilot-muted-text);
    margin: 0.65rem 0 0.25rem 0;
}}

/* Reusable SaaS HTML classes for branding, status cards, and welcome panel */
.opspilot-brand {{
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.25rem 0 0.6rem 0;
}}

.opspilot-brand-title {{
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--opspilot-text);
    line-height: 1.2;
}}

.opspilot-brand-subtitle {{
    font-size: 0.78rem;
    color: var(--opspilot-muted-text);
}}

.opspilot-status-card {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    background-color: var(--opspilot-status-bg);
    border: 1px solid var(--opspilot-status-border);
    margin: 0.35rem 0 0.6rem 0;
}}

.opspilot-status-card.is-warning {{
    background-color: var(--opspilot-warn-bg);
    border-color: var(--opspilot-warn-border);
}}

.opspilot-status-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background-color: var(--opspilot-success);
    flex-shrink: 0;
}}

.opspilot-status-card.is-warning .opspilot-status-dot {{
    background-color: var(--opspilot-warning);
}}

.opspilot-status-title {{
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--opspilot-text);
}}

.opspilot-status-sub {{
    font-size: 0.75rem;
    color: var(--opspilot-muted-text);
}}

.opspilot-online-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    background-color: var(--opspilot-card-bg);
    border: 1px solid var(--opspilot-border);
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--opspilot-text);
}}

.opspilot-welcome-box {{
    text-align: center;
    padding: 0.45rem 1rem 0.55rem 1rem;
}}

.opspilot-welcome-title {{
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--opspilot-text);
    margin: 0.35rem 0 0.25rem 0;
}}

.opspilot-welcome-sub {{
    font-size: 0.96rem;
    color: var(--opspilot-muted-text);
    margin: 0;
}}

[data-testid="stSidebar"] hr {{
    margin: 0.75rem 0;
    border-color: var(--opspilot-border);
}}

.opspilot-card {{
    background-color: var(--opspilot-card-bg);
    border: 1px solid var(--opspilot-border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--opspilot-card-shadow);
}}

.opspilot-citation {{
    background-color: var(--opspilot-surface-bg);
    border: 1px solid var(--opspilot-border);
    border-radius: 10px;
    padding: 0.5rem 0.75rem;
    color: var(--opspilot-text);
    font-size: 0.875rem;
}}
""".strip()


def format_chat_export(messages: list[dict[str, Any]] | None) -> str:
    """Format chat messages and available citations into readable TXT content."""
    lines = [
        "OpsPilot AI - Chat Export",
        "=" * 25,
        "",
    ]

    if not messages:
        lines.append("No messages in this conversation.")
        return "\n".join(lines)

    exported_count = 0
    for message in messages:
        if not isinstance(message, dict):
            continue

        exported_count += 1
        raw_role = str(message.get("role") or "unknown").strip().lower()
        if raw_role == "user":
            role_label = "User (Question)"
        elif raw_role == "assistant":
            role_label = "Assistant (Answer)"
        else:
            role_label = raw_role.title()

        content = str(message.get("content") or "").strip() or "(empty message)"
        lines.append(f"[{exported_count}] {role_label}:")
        lines.append(content)

        sources = message.get("sources")
        if isinstance(sources, list) and sources:
            citation_lines: list[str] = []
            for source_entry in sources:
                if isinstance(source_entry, dict):
                    source_name = str(source_entry.get("source") or "Unknown").strip()
                    page = source_entry.get("page")
                    if page is not None and str(page).strip() != "":
                        citation_lines.append(f"  - {source_name} (Page {page})")
                    else:
                        citation_lines.append(f"  - {source_name}")
                elif source_entry is not None and str(source_entry).strip():
                    citation_lines.append(f"  - {str(source_entry).strip()}")

            if citation_lines:
                lines.append("Sources:")
                lines.extend(citation_lines)

        lines.append("")

    if exported_count == 0:
        lines.append("No messages in this conversation.")

    return "\n".join(lines).strip()


def filter_tickets(
    tickets: list[dict[str, Any]] | None,
    search_query: str = "",
    status_filter: str = "All",
) -> list[dict[str, Any]]:
    """Filter support tickets by keyword and status safely."""
    if not tickets:
        return []

    clean_query = (search_query or "").strip().lower()
    clean_status = (status_filter or "All").strip().lower().replace(" ", "_")

    filtered: list[dict[str, Any]] = []
    for ticket in tickets:
        if not isinstance(ticket, dict):
            continue

        ticket_status = str(ticket.get("status") or "").strip().lower().replace(" ", "_")
        if clean_status and clean_status != "all" and ticket_status != clean_status:
            continue

        if clean_query:
            searchable_text = " ".join(
                [
                    str(ticket.get("ticket_id") or ""),
                    str(ticket.get("title") or ""),
                    str(ticket.get("description") or ""),
                ]
            ).lower()
            if clean_query not in searchable_text:
                continue

        filtered.append(ticket)

    return filtered


def _parse_ticket_timestamp(raw_timestamp: Any) -> datetime:
    """Parse an ISO timestamp string safely for comparing ticket recency."""
    if not raw_timestamp:
        return datetime.min.replace(tzinfo=timezone.utc)

    try:
        parsed = datetime.fromisoformat(str(raw_timestamp).strip())
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def compute_ticket_stats(tickets: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Return total ticket count, open ticket count, and latest ticket ID."""
    if not tickets:
        return {
            "total_tickets": 0,
            "open_tickets": 0,
            "latest_ticket_id": "N/A",
        }

    valid_tickets = [ticket for ticket in tickets if isinstance(ticket, dict)]
    if not valid_tickets:
        return {
            "total_tickets": 0,
            "open_tickets": 0,
            "latest_ticket_id": "N/A",
        }

    open_count = sum(
        1
        for ticket in valid_tickets
        if str(ticket.get("status") or "").strip().lower() == "open"
    )

    latest_ticket = valid_tickets[0]
    latest_time = _parse_ticket_timestamp(latest_ticket.get("created_at"))
    for ticket in valid_tickets[1:]:
        ticket_time = _parse_ticket_timestamp(ticket.get("created_at"))
        # Use >= so tickets without valid timestamps fall back to the newest item in list order.
        if ticket_time >= latest_time:
            latest_time = ticket_time
            latest_ticket = ticket

    latest_ticket_id = str(latest_ticket.get("ticket_id") or "").strip() or "N/A"

    return {
        "total_tickets": len(valid_tickets),
        "open_tickets": open_count,
        "latest_ticket_id": latest_ticket_id,
    }
