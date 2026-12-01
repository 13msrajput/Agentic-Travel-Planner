"""Visual theme: design tokens, one stylesheet and a few helpers.

The look is deliberately restrained: soft surfaces with hairline borders, one teal
accent, a serif for headings and a clean sans for everything else. There are no
emojis or decorative icons.

How theming works
-----------------
Every colour comes from a CSS variable (a "token"). There are two token sets,
LIGHT and DARK. The dark set is intentionally "faded": a soft charcoal rather
than black, off-white text rather than white, and desaturated accents, so it is
easy on the eyes.

The stylesheet restyles Streamlit's own widgets (inputs, tabs, buttons, menus)
using those same tokens, so switching theme changes everything at once and the
two themes cannot drift apart. Two modes are offered, light and dark, and dark is the default.
"""

from __future__ import annotations

import html

import streamlit as st

THEME_MODES = ("Light", "Dark")
DEFAULT_THEME = "Dark"

LIGHT = {
    "bg": "#F6F5F1",
    "surface": "#FFFFFF",
    "surface-2": "#FAF9F6",
    "border": "#E6E3DB",
    "border-strong": "#D3CFC3",
    "text": "#15181E",
    "muted": "#667085",
    "faint": "#98A1B0",
    "accent": "#0E5A55",
    "accent-hover": "#0B4A46",
    "accent-ink": "#FFFFFF",
    "accent-soft": "#E3EFED",
    "ok": "#1E7A52",
    "ok-soft": "#E4F2EA",
    "bad": "#B03A3A",
    "bad-soft": "#FBEAEA",
    "warn": "#7A4E0F",
    "warn-soft": "#FBF3E4",
    "warn-border": "#EBD9B4",
    "shadow": "0 1px 2px rgba(16,24,40,.04), 0 8px 24px rgba(16,24,40,.05)",
    "glow": "radial-gradient(60% 80% at 85% 0%, rgba(14,90,85,.10), transparent 70%)",
    "c1": "#0E5A55",
    "c2": "#58A29B",
    "c3": "#B45309",
    "c4": "#D9A441",
    "scheme": "light",
}
DARK = {
    "bg": "#12151A",
    "surface": "#191D23",
    "surface-2": "#1E232A",
    "border": "#2A3039",
    "border-strong": "#394150",
    "text": "#E3E6EA",
    "muted": "#9BA5B3",
    "faint": "#6F7A89",
    "accent": "#6DBFB5",
    "accent-hover": "#8BD3CA",
    "accent-ink": "#0D1B1A",
    "accent-soft": "rgba(109,191,181,.13)",
    "ok": "#7CC8A2",
    "ok-soft": "rgba(124,200,162,.12)",
    "bad": "#E59696",
    "bad-soft": "rgba(229,150,150,.12)",
    "warn": "#DDBB7B",
    "warn-soft": "rgba(221,187,123,.09)",
    "warn-border": "rgba(221,187,123,.26)",
    "shadow": "0 1px 2px rgba(0,0,0,.28), 0 10px 28px rgba(0,0,0,.22)",
    "glow": "radial-gradient(60% 80% at 85% 0%, rgba(109,191,181,.10), transparent 70%)",
    "c1": "#6DBFB5",
    "c2": "#3F817B",
    "c3": "#D9A15B",
    "c4": "#B58A3E",
    "scheme": "dark",
}

# One colour per day, for the map and its legend (vivid enough for satellite imagery and for both themes).
DAY_COLOURS = [
    "#2A9D8F",
    "#E08A2E",
    "#4F7CE0",
    "#D4527F",
    "#7DA82D",
    "#8B6FD6",
    "#2FA3B7",
]

FONTS = (
    "@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600"
    "&family=Inter:wght@400;500;600&display=swap');"
)

COMPONENTS = """
.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
[data-testid="stMainBlockContainer"]{max-width:1180px;padding:2.2rem 2rem 4rem;}
#MainMenu,[data-testid="stAppDeployButton"],[data-testid="stMainMenu"],[data-testid="stToolbarActions"],footer{display:none !important;}
[data-testid="stHeader"],[data-testid="stToolbar"]{background:transparent !important;}
[data-testid="stExpandSidebarButton"]{background:var(--surface) !important;border:1px solid var(--border-strong) !important;border-radius:12px !important;
 color:var(--text) !important;box-shadow:var(--shadow);margin:.5rem 0 0 .4rem;padding:.35rem .5rem !important;}
[data-testid="stExpandSidebarButton"] *{color:var(--text) !important;}
[data-testid="stExpandSidebarButton"]:hover{border-color:var(--accent) !important;}
h1,h2,h3,h4{font-family:'Fraunces',Georgia,'Times New Roman',serif !important;font-weight:500 !important;letter-spacing:-.01em;}
.stMarkdown h4{font-size:1.15rem;margin:1.6rem 0 .6rem;padding:0;}

.kicker{font-size:.7rem;letter-spacing:.15em;text-transform:uppercase;color:var(--muted);font-weight:600;}
.muted{color:var(--muted);}
.brand{display:flex;align-items:center;gap:.7rem;margin:.2rem 0 1.4rem;}
.brand .mark{width:34px;height:34px;border-radius:10px;background:var(--accent);display:grid;place-items:center;}
.brand .mark svg{width:20px;height:20px;stroke:var(--accent-ink);fill:none;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round;}
.brand .name{font-family:'Fraunces',Georgia,serif;font-size:1.12rem;line-height:1.1;}
.brand .sub{font-size:.72rem;color:var(--muted);margin-top:.12rem;}
.side-title{font-size:.68rem;letter-spacing:.15em;text-transform:uppercase;color:var(--faint);font-weight:600;margin:1.5rem 0 .5rem;}
.status-line{display:flex;align-items:center;gap:.5rem;font-size:.82rem;color:var(--muted);margin:.35rem 0 .9rem;}
.dot{display:inline-block;width:.55rem;height:.55rem;border-radius:50%;flex:none;}
.dot.on{background:var(--ok);} .dot.off{background:var(--faint);}

.hero{position:relative;padding:1.6rem 1.8rem 1.5rem;border:1px solid var(--border);border-radius:20px;background:var(--surface);
 background-image:var(--glow);box-shadow:var(--shadow);margin-bottom:1.3rem;overflow:hidden;}
.hero h1{font-size:2.55rem;line-height:1.12;margin:.5rem 0 .7rem;padding:0;max-width:34rem;}
.lede{color:var(--muted);font-size:1.02rem;line-height:1.65;max-width:42rem;margin:0;}
.pills{display:flex;gap:.45rem;flex-wrap:wrap;margin-top:1.1rem;}
.pill{display:inline-flex;align-items:center;gap:.35rem;padding:.26rem .7rem;border-radius:999px;background:var(--accent-soft);
 color:var(--accent);font-size:.78rem;font-weight:500;white-space:nowrap;}
.pill.muted{background:var(--surface-2);color:var(--muted);border:1px solid var(--border);}
.pill.ok{background:var(--ok-soft);color:var(--ok);} .pill.bad{background:var(--bad-soft);color:var(--bad);}
.pill.warn{background:var(--warn-soft);color:var(--warn);border:1px solid var(--warn-border);}
.trust{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.8rem;margin:0 0 1.4rem;}
.trust div{padding:.8rem 1rem;border:1px solid var(--border);border-radius:14px;background:var(--surface);}
.trust b{display:block;font-family:'Fraunces',Georgia,serif;font-size:1.45rem;font-weight:500;}
.trust span{font-size:.78rem;color:var(--muted);}

.card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:1.15rem 1.3rem;box-shadow:var(--shadow);}
.grid{display:grid;gap:.9rem;margin:.9rem 0 1.1rem;}
.grid.four{grid-template-columns:repeat(auto-fit,minmax(200px,1fr));}
.grid.three{grid-template-columns:repeat(auto-fit,minmax(240px,1fr));}
.grid.two{grid-template-columns:repeat(auto-fit,minmax(320px,1fr));}
.stat .value{font-family:'Fraunces',Georgia,serif;font-size:1.75rem;margin-top:.3rem;line-height:1.15;}
.stat .sub{color:var(--muted);font-size:.84rem;margin-top:.15rem;}
.tone-ok .value{color:var(--ok);} .tone-bad .value{color:var(--bad);}
.notice{background:var(--warn-soft);border:1px solid var(--warn-border);color:var(--warn);border-radius:14px;padding:.85rem 1.1rem;
 font-size:.92rem;line-height:1.55;margin:.8rem 0;}
.notice ul{margin:.35rem 0 0 1.1rem;padding:0;}

.result-head{margin:2.2rem 0 .4rem;}
.result-head h2{font-size:2.1rem;margin:.3rem 0 .5rem;padding:0;}
.route{display:flex;align-items:center;gap:.8rem;font-family:'Fraunces',Georgia,serif;font-size:1.4rem;margin:.4rem 0 .15rem;}
.result-head .route{max-width:30rem;}
.route .line{flex:1;height:1px;background:var(--border-strong);position:relative;min-width:2rem;}
.route .line::after{content:"";position:absolute;right:0;top:-3px;width:7px;height:7px;border-top:1px solid var(--border-strong);
 border-right:1px solid var(--border-strong);transform:rotate(45deg);}
.meta{color:var(--muted);font-size:.9rem;line-height:1.6;}
.sep{display:inline-block;width:3px;height:3px;border-radius:50%;background:var(--faint);margin:0 .55rem;vertical-align:middle;}

.day{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:1.2rem 1.4rem .6rem;margin-bottom:1rem;box-shadow:var(--shadow);}
.day-head{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;align-items:flex-start;}
.day-head h3{margin:.3rem 0 0;padding:0;font-size:1.3rem;}
.weather{display:flex;gap:.4rem;flex-wrap:wrap;}
.day-note{margin-top:.7rem;color:var(--muted);font-size:.92rem;font-style:italic;}
.advice{margin:.8rem 0 .3rem;padding:.55rem .85rem;border-left:3px solid var(--accent);background:var(--surface-2);color:var(--muted);
 font-size:.88rem;border-radius:0 10px 10px 0;}
.stop{display:grid;grid-template-columns:5.5rem 1fr;gap:1rem;padding:.9rem 0;border-top:1px solid var(--border);}
.stop.first{border-top:none;}
.slot{color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;font-weight:600;padding-top:.25rem;}
.stop-name{font-weight:600;}
.stop-meta{color:var(--muted);font-size:.84rem;margin:.1rem 0 .3rem;}
.stop-desc{font-size:.92rem;line-height:1.5;color:var(--muted);}
.day-foot{display:flex;gap:1.4rem;flex-wrap:wrap;padding:.8rem 0 .6rem;border-top:1px dashed var(--border);color:var(--muted);font-size:.82rem;}
.day-foot b{color:var(--text);font-weight:600;}
.empty-day{padding:.9rem 0 .5rem;color:var(--muted);font-size:.92rem;}

.bigtime{font-size:1.5rem;font-weight:500;margin:.2rem 0;}
.fare{margin-top:.7rem;padding-top:.7rem;border-top:1px solid var(--border);font-size:.92rem;}
.chips{display:flex;gap:.35rem;flex-wrap:wrap;margin-top:.6rem;}

.donut-wrap{display:grid;grid-template-columns:minmax(180px,230px) 1fr;gap:1.6rem;align-items:center;}
.donut text{fill:var(--text);font-family:'Fraunces',Georgia,serif;}
.donut .sub{fill:var(--muted);font-family:'Inter',sans-serif;}
.legend-rows{display:grid;gap:.55rem;font-size:.92rem;}
.legend-rows .row{display:flex;align-items:center;gap:.6rem;}
.legend-rows .row b{margin-left:auto;font-weight:600;}
.legend-rows .row i{color:var(--muted);font-style:normal;font-size:.82rem;min-width:2.6rem;text-align:right;}
.legend{display:flex;gap:1.1rem;flex-wrap:wrap;font-size:.84rem;color:var(--muted);margin:.4rem 0 .9rem;}
table.ledger{width:100%;border-collapse:collapse;font-size:.92rem;border:0 !important;}
table.ledger th,table.ledger td{border-left:0 !important;border-right:0 !important;background:transparent !important;}
table.ledger th{border-top:0 !important;} table.ledger td{border-top:0 !important;}
table.ledger tr,table.ledger tr:nth-child(even),table.ledger thead tr{border:0 !important;background:transparent !important;}
table.ledger th{text-align:left;color:var(--muted);font-weight:600;font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;
 padding:.5rem 0;border-bottom:1px solid var(--border);}
table.ledger td{padding:.75rem 0;border-bottom:1px solid var(--border);vertical-align:top;}
table.ledger .amt{text-align:right;white-space:nowrap;}
table.ledger tr.total td{font-weight:600;border-bottom:none;padding-top:.95rem;}
table.ledger td.delta{white-space:nowrap;text-align:right;color:var(--muted);}
table.ledger td.delta.up{color:var(--bad);} table.ledger td.delta.down{color:var(--ok);}

.weather-chart text{fill:var(--muted);font-family:'Inter',sans-serif;font-size:12px;}
.weather-chart .hi{fill:var(--text);font-weight:600;}
.weather-chart .rain{fill:var(--c4);opacity:.28;}
.weather-chart .range{fill:var(--accent);opacity:.85;}
.weather-chart .base{stroke:var(--border);stroke-width:1;}

.checks{display:grid;gap:.1rem;}
.check{display:grid;grid-template-columns:1.6rem 1fr auto;gap:.7rem;align-items:start;padding:.65rem 0;border-bottom:1px solid var(--border);}
.check:last-child{border-bottom:none;}
.check .badge{width:1.15rem;height:1.15rem;border-radius:50%;display:grid;place-items:center;margin-top:.1rem;}
.check .badge svg{width:.7rem;height:.7rem;fill:none;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round;}
.check.pass .badge{background:var(--ok-soft);} .check.pass svg{stroke:var(--ok);}
.check.note .badge{background:var(--warn-soft);border:1px solid var(--warn-border);} .check.note svg{stroke:var(--warn);}
.check.fail .badge{background:var(--bad-soft);} .check.fail svg{stroke:var(--bad);}
.check .title{font-weight:500;} .check .detail{color:var(--muted);font-size:.86rem;margin-top:.1rem;line-height:1.5;}
.check .state{font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600;padding-top:.2rem;}
.footnote{color:var(--muted);font-size:.82rem;margin-top:2.2rem;line-height:1.6;border-top:1px solid var(--border);padding-top:1rem;}
"""

# Restyle Streamlit's own widgets with the tokens, so both themes are covered by one set of rules.
# Streamlit 1.6x builds its widgets with React Aria (data-testid based), earlier versions with BaseWeb
# (data-baseweb based). Both families of selectors are listed so the theme holds across versions.
NATIVE = """
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--bg) !important;color:var(--text);color-scheme:var(--scheme);}
[data-testid="stSidebar"]{background:var(--surface) !important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{background:transparent !important;}
.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp summary,
[data-testid="stWidgetLabel"] p,[data-testid="stMarkdownContainer"] p{color:var(--text);}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p,.stApp small{color:var(--muted) !important;}
.stApp hr{border-color:var(--border) !important;}
.brand .name,.hero h1,.stat .value,.trust b,.card,.day,.stop-name,.bigtime,.route,.check .title,.legend-rows,table.ledger,
.day-foot b,.result-head h2{color:var(--text);}

[data-testid="stForm"]{background:var(--surface) !important;border:1px solid var(--border) !important;border-radius:18px !important;
 padding:1.4rem 1.5rem !important;box-shadow:var(--shadow);}

/* input boxes */
[data-testid="stSelectbox"] div[role="group"],[data-testid="stTextInputRootElement"],[data-testid="stTextAreaRootElement"],
[data-testid="stNumberInputContainer"],[data-testid="stDateInputField"],
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],[data-baseweb="select"]>div{
 background:var(--surface-2) !important;border:1px solid var(--border) !important;border-radius:10px !important;color:var(--text) !important;}
[data-testid="stSelectbox"] div[role="group"]:focus-within,[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within,[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stDateInputField"]:focus-within,[data-baseweb="input"]:focus-within,[data-baseweb="textarea"]:focus-within{
 border-color:var(--accent) !important;box-shadow:0 0 0 1px var(--accent) !important;}
/* input text */
[data-testid="stSelectbox"] input,input[data-testid="stTextInputField"],input[data-testid="stNumberInputField"],
[data-testid="stTextArea"] textarea,[data-testid="stDateInputField"] span,[data-baseweb] input,[data-baseweb] textarea{
 color:var(--text) !important;-webkit-text-fill-color:var(--text) !important;caret-color:var(--accent);}
input::placeholder,textarea::placeholder{color:var(--faint) !important;-webkit-text-fill-color:var(--faint) !important;opacity:1;}
[data-testid="stSelectbox"] svg,[data-testid="stDateInputCalendarButton"] svg,[data-testid="stNumberInputStepDown"] svg,
[data-testid="stNumberInputStepUp"] svg,[data-baseweb="select"] svg{fill:var(--muted) !important;color:var(--muted) !important;}
[data-testid="stTooltipIcon"] svg,[data-testid="stTooltipIcon"] svg *{stroke:var(--muted) !important;color:var(--muted) !important;fill:none !important;}
[data-testid="stNumberInputStepDown"],[data-testid="stNumberInputStepUp"]{background:transparent !important;color:var(--muted) !important;
 border-color:var(--border) !important;}
[data-testid="stNumberInputStepDown"]:disabled,[data-testid="stNumberInputStepUp"]:disabled{opacity:.4;}

/* pop-ups: select list and calendar */
[data-testid="stSelectboxVirtualDropdown"],[data-testid="stDateInputCalendar"],[data-baseweb="popover"]>div,[data-baseweb="menu"],
[data-baseweb="calendar"],ul[role="listbox"]{background:var(--surface) !important;color:var(--text) !important;
 border:1px solid var(--border) !important;border-radius:12px !important;box-shadow:var(--shadow) !important;}
[role="option"],[role="option"] *{background:transparent;color:var(--text) !important;}
[role="option"]:hover,[role="option"][data-focused],[role="option"][data-focus-visible],[role="option"][aria-selected="true"]{
 background:var(--accent-soft) !important;}
[data-testid="stDateInputCalendar"] *{color:var(--text);}
[data-testid="stDateInputCalendar"] button{background:transparent !important;color:var(--text) !important;}
[data-testid="stDateInputCalendar"] button:hover,[data-testid="stDateInputCalendar"] [role="button"]:hover{background:var(--accent-soft) !important;}
[data-testid="stDateInputCalendar"] td[aria-selected="true"]{background:transparent !important;}
[data-testid="stDateInputCalendar"] [role="button"][data-selected="true"]{background:var(--accent) !important;color:var(--accent-ink) !important;}
[data-testid="stDateInputCalendar"] [data-today="true"]{text-decoration-color:var(--accent) !important;}
[data-testid="stDateInputCalendar"] button:disabled,[data-testid="stDateInputCalendar"] [data-disabled="true"]{opacity:.35;}
[data-baseweb="calendar"] *{color:var(--text);background-color:transparent;}

/* pills, segmented control, toggle, radio */
[data-testid="stButtonGroup"] button{background:var(--surface-2) !important;border:1px solid var(--border) !important;color:var(--text) !important;border-radius:999px !important;}
[data-testid="stButtonGroup"] button:hover{border-color:var(--accent) !important;}
[data-testid="stButtonGroup"] button[aria-pressed="true"],[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[data-testid*="Active"]{background:var(--accent) !important;border-color:var(--accent) !important;color:var(--accent-ink) !important;}
[data-testid="stButtonGroup"] button[aria-pressed="true"] p,[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[data-testid*="Active"] p{color:var(--accent-ink) !important;}
[data-testid="stCheckbox"] label>div:not([data-testid]){background:var(--border-strong) !important;}
[data-testid="stCheckbox"] label[data-selected="true"]>div:not([data-testid]){background:var(--accent) !important;}
[data-testid="stCheckbox"] label span,[data-testid="stRadio"] label p{color:var(--text);}
[data-testid="stRadioOption"]>div>div:first-child{background:transparent !important;border:1.5px solid var(--border-strong) !important;}
[data-testid="stRadioOption"][data-selected="true"]>div>div:first-child{background:var(--accent) !important;border-color:var(--accent) !important;}
[data-testid="stRadioOption"][data-selected="true"]>div>div:first-child>div{background:var(--accent-ink) !important;}

/* buttons */
button[data-testid="stBaseButton-primaryFormSubmit"],button[data-testid="stBaseButton-primary"]{background:var(--accent) !important;border:1px solid var(--accent) !important;
 color:var(--accent-ink) !important;border-radius:11px !important;font-weight:500;padding:.55rem 1.5rem;transition:background .15s ease;}
button[data-testid="stBaseButton-primaryFormSubmit"] p,button[data-testid="stBaseButton-primary"] p{color:var(--accent-ink) !important;}
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:var(--accent-hover) !important;border-color:var(--accent-hover) !important;}
button[data-testid="stBaseButton-primaryFormSubmit"]:disabled{opacity:.45;}
button[data-testid="stBaseButton-secondary"],button[data-testid="stBaseButton-secondaryFormSubmit"]{background:var(--surface) !important;border:1px solid var(--border-strong) !important;
 color:var(--text) !important;border-radius:11px !important;font-weight:500;}
button[data-testid="stBaseButton-secondary"]:hover{border-color:var(--accent) !important;color:var(--accent) !important;}
button[data-testid="stBaseButton-secondary"] p{color:inherit !important;}

/* tabs */
[role="tablist"],[data-baseweb="tab-list"]{gap:1.3rem;border-bottom:1px solid var(--border);}
[data-testid="stProgress"]{margin-top:1rem;}
[data-testid="stTab"],button[data-baseweb="tab"]{background:transparent !important;}
[data-testid="stTab"] p,button[data-baseweb="tab"] p{color:var(--muted) !important;font-weight:500;}
[data-testid="stTab"][aria-selected="true"] p,button[data-baseweb="tab"][aria-selected="true"] p{color:var(--accent) !important;}
[data-testid="stTab"]>div:not([data-testid]),[data-baseweb="tab-highlight"]{background-color:var(--accent) !important;}
[data-baseweb="tab-border"]{background-color:transparent !important;}

/* containers and feedback */
[data-testid="stExpander"] details{background:var(--surface) !important;border:1px solid var(--border) !important;border-radius:14px !important;}
[data-testid="stExpander"] summary{background:transparent !important;color:var(--text) !important;border-radius:14px;}
[data-testid="stExpander"] summary *{color:var(--text) !important;}
[data-testid="stExpander"] summary:hover,[data-testid="stExpander"] summary:hover *{color:var(--accent) !important;}
[data-testid="stExpander"] summary svg{fill:var(--muted) !important;}
[data-testid="stExpanderDetails"]{border-color:var(--border) !important;}
[data-testid="stStatus"],[data-testid="stStatusWidget"]{background:var(--surface) !important;border:1px solid var(--border) !important;border-radius:14px !important;}
[data-testid="stAlert"]{background:var(--surface) !important;border:1px solid var(--border) !important;border-radius:14px !important;}
[data-testid="stAlert"] p,[data-testid="stAlert"] div{color:var(--text) !important;}
[data-testid="stProgress"] [role="progressbar"]>div{background:var(--accent-soft) !important;}
[data-testid="stProgress"] [role="progressbar"]>div>div{background:var(--accent) !important;}
[data-testid="stCode"],[data-testid="stCode"] pre,pre{background:var(--surface-2) !important;color:var(--text) !important;border:1px solid var(--border);border-radius:12px;}
[data-testid="stCode"] code,pre code{color:var(--text) !important;}
[data-testid="stJson"]{background:var(--surface-2) !important;border-radius:12px;padding:.6rem;}
[data-testid="stDeckGlJsonChart"]{border-radius:16px;overflow:hidden;border:1px solid var(--border);}
[data-testid="stSidebarCollapseButton"] *{color:var(--muted) !important;}
::-webkit-scrollbar{width:10px;height:10px;} ::-webkit-scrollbar-thumb{background:var(--border-strong);border-radius:8px;border:2px solid var(--bg);}
"""


def _tokens(values: dict[str, str]) -> str:
    return ";".join(f"--{name}:{value}" for name, value in values.items())


def build_css(mode: str = DEFAULT_THEME) -> str:
    """The full stylesheet for a theme mode, 'Light' or 'Dark'. Anything else gives the default (dark)."""
    tokens = LIGHT if mode == "Light" else DARK
    return FONTS + f":root{{{_tokens(tokens)}}}" + COMPONENTS + NATIVE


def inject_css(mode: str = DEFAULT_THEME) -> None:
    st.markdown(f"<style>{build_css(mode)}</style>", unsafe_allow_html=True)


def esc(value: object) -> str:
    """Escape text for HTML, and neutralise the characters Markdown would otherwise interpret."""
    text = html.escape(str(value), quote=True)
    return text.replace("*", "&#42;").replace("_", "&#95;").replace("`", "&#96;")


def compact(markup: str) -> str:
    """Put the HTML on one line with no indentation, so Markdown never mistakes it for a code block.

    Lines are joined with a single space so that text wrapped across lines keeps its word breaks.
    """
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def block(markup: str) -> None:
    st.markdown(compact(markup), unsafe_allow_html=True)
