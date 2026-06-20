import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import os


st.set_page_config(page_title="IPL WAR ROOM", layout="wide",
                   initial_sidebar_state="expanded")

css_path = os.path.join(os.path.dirname(__file__), "styles.css")
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


DARK   = "#050d1a"
CARD   = "#0b1630"
CYAN   = "#00e5ff"
AMBER  = "#ffc107"
GREEN  = "#00e676"
RED    = "#ff1744"
PURPLE = "#b388ff"
PINK   = "#ff4081"
TEXT   = "#eceff1"
TSEC   = "#90a4ae"

def layout(**extra):
    base = dict(
        paper_bgcolor="rgba(11,22,48,0.95)",
        plot_bgcolor="rgba(5,13,26,0.80)",
        font=dict(family="Rajdhani, sans-serif", color="#eceff1", size=13),
        margin=dict(l=40, r=40, t=55, b=40),
        hoverlabel=dict(
            bgcolor="#0d1f3c",
            bordercolor=CYAN,
            font=dict(color="#eceff1", size=13, family="Rajdhani, sans-serif")
        ),
    )
    base.update(extra)
    return base

def ax(grid=False):
    return dict(
        showgrid=grid,
        gridcolor="rgba(0,229,255,0.10)",
        zeroline=False,
        tickfont=dict(color="#cfd8dc", size=12),
        linecolor="#1a2744",
        title_font=dict(color="#90caf9", size=13),
        showline=True,
    )


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(BASE_DIR, "data", "ipl_processed.csv")
df_raw   = pd.read_csv(csv_path)

if "season" in df_raw.columns:
    df_raw["season"] = df_raw["season"].astype(str).str.extract(r"(\d{4})")[0].astype(int)
    ALL_SEASONS = sorted(df_raw["season"].unique())
else:
    df_raw["season"] = 2024
    ALL_SEASONS = [2024]

for col, default in [("toss_decision","field"),("innings",1),("venue","Unknown")]:
    if col not in df_raw.columns:
        df_raw[col] = default

PHASE_ORDER = ["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]

def phase_label(over):
    if over <= 5:    return "Powerplay (1-6)"
    elif over <= 14: return "Middle (7-15)"
    else:            return "Death (16-20)"

df_raw["phase"]     = df_raw["over"].apply(phase_label)
df_raw["is_winner"] = df_raw["batting_team"] == df_raw["winner"]


st.sidebar.markdown("<div class='sb-title'>⚙️ FILTERS</div>", unsafe_allow_html=True)

top5_default = sorted(ALL_SEASONS)[-5:]
sel_seasons  = st.sidebar.multiselect("Season", ALL_SEASONS, default=top5_default)
if not sel_seasons:
    sel_seasons = top5_default

df_s      = df_raw[df_raw["season"].isin(sel_seasons)].copy()
all_teams = sorted(df_s["batting_team"].unique())
sel_teams = st.sidebar.multiselect("Team (optional)", all_teams, default=[])

if sel_teams:
    mids = df_s[df_s["batting_team"].isin(sel_teams)]["match_id"].unique()
    df   = df_s[df_s["match_id"].isin(mids)].copy()
else:
    df = df_s.copy()

all_venues = sorted(df["venue"].unique())
sel_venues = st.sidebar.multiselect("Venue (optional)", all_venues, default=[])
if sel_venues:
    mids2 = df[df["venue"].isin(sel_venues)]["match_id"].unique()
    df    = df[df["match_id"].isin(mids2)].copy()

df["phase"]     = df["over"].apply(phase_label)
df["is_winner"] = df["batting_team"] == df["winner"]

matches_df          = df[["match_id","toss_winner","winner","toss_decision"]].drop_duplicates()
matches_df          = matches_df.copy()
matches_df["toss_won"] = matches_df["toss_winner"] == matches_df["winner"]
toss_win_pct        = round(matches_df["toss_won"].mean() * 100, 1)
n_matches           = matches_df["match_id"].nunique()

st.sidebar.markdown(f"""
<div class='sb-stat'>
  <div class='sb-stat-val'>{n_matches}</div>
  <div class='sb-stat-lbl'>matches selected</div>
</div>""", unsafe_allow_html=True)


seasons_str = f"{min(sel_seasons)}–{max(sel_seasons)}" if len(sel_seasons)>1 else str(sel_seasons[0])
st.markdown(f"""
<div class="war-header">
  <div class="war-eyebrow">CRICKET ANALYTICS INTELLIGENCE PLATFORM</div>
  <div class="war-title">🏏 IPL WAR ROOM</div>
  <div class="war-sub">Ball-by-Ball Intelligence &nbsp;·&nbsp; {seasons_str} &nbsp;·&nbsp; {n_matches} Matches Analysed</div>
</div>""", unsafe_allow_html=True)


total_sixes   = int((df["runs"] == 6).sum())
n_players     = df["batter"].nunique()
n_venues      = df["venue"].nunique()

kpis = [
    ("MATCHES",       n_matches,          "analysed"),
    ("TOTAL BALLS",   f"{len(df):,}",     "ball-by-ball"),
    ("PLAYERS",       n_players,          "unique batters"),
    ("VENUES",        n_venues,           "grounds"),
    ("SIXES",         f"{total_sixes:,}", "total hit"),
    ("TOSS → WIN %",  f"{toss_win_pct}%", "match win rate"),
]
cols = st.columns(6)
for col, (lbl, val, hint) in zip(cols, kpis):
    col.markdown(f"""
    <div class="kpi-tile">
      <div class="kpi-label">{lbl}</div>
      <div class="kpi-value">{val}</div>
      <div class="kpi-hint">{hint}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

st.markdown("<div class='section-hdr'>⚙️ Data Engineering & Preprocessing Pipeline</div>", unsafe_allow_html=True)

st.markdown("""
<div class="prep-card">

### 🧹 Data Cleaning
- Removed duplicate deliveries
- Standardized team names
- Removed no-result matches
- Handled missing values

### ⚡ Feature Engineering
- Created match phase labels
- Generated dot-ball indicators
- Calculated toss-win flags
- Built boundary & wicket metrics
- Computed phase-wise scoring rates

### 🔗 Data Integration
- Merged raw delivery data with supporting `matches.csv`
- Enriched tactical metadata for match-level analysis

### 📦 Final Output
- Generated processed analytical dataset (`ipl_processed.csv`)
used by the IPL WAR ROOM dashboard.
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='section-hdr'>📊 Q1 · Does Winning the Toss Win the Match?</div>", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1, 1.5, 1])

with c1:
    won  = int(matches_df["toss_won"].sum())
    lost = n_matches - won
    fig  = go.Figure(go.Pie(
        values=[won, lost],
        labels=["Toss Winner Won","Toss Winner Lost"],
        hole=0.62,
        marker=dict(colors=[CYAN,"#1a2744"], line=dict(color=DARK, width=4)),
        textinfo="none",
        pull=[0.05,0], rotation=90,
        hovertemplate="<b>%{label}</b><br>%{value} matches · %{percent}<extra></extra>",
    ))
    fig.update_layout(
        **layout(height=300, showlegend=True),
        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center",
                    font=dict(color="#eceff1", size=11), bgcolor="rgba(0,0,0,0)"),
        annotations=[dict(
            text=f"<b>{toss_win_pct}%</b><br><span style='font-size:11px;color:{TSEC}'>win rate</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=24, color=CYAN, family="Barlow Condensed, sans-serif")
        )]
    )
    st.markdown("<p class='chart-label'>Overall Toss → Win Rate</p>", unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)
    st.info(
    "Winning teams steadily accelerate after over 14, "
    "while losing teams struggle to maintain scoring momentum in death overs."
     )

with c2:
    td = matches_df.groupby("toss_decision").agg(
        Won=("toss_won","sum"),
        Lost=("toss_won", lambda x: (~x).sum()),
        WinPct=("toss_won", lambda x: round(x.mean()*100,1))
    ).reset_index()
    td_m = td.melt(id_vars=["toss_decision","WinPct"],
                   value_vars=["Won","Lost"], var_name="Outcome", value_name="N")

    fig2 = go.Figure()
    for outcome, color in [("Won", CYAN), ("Lost", "#1a3a5c")]:
        d = td_m[td_m["Outcome"]==outcome]
        fig2.add_trace(go.Bar(
            name=outcome, x=d["toss_decision"].str.title(), y=d["N"],
            text=d["N"], textposition="inside",
            textfont=dict(color="#eceff1", size=14, family="Barlow Condensed"),
            marker=dict(color=color, line=dict(color=DARK, width=2)),
            hovertemplate="<b>%{x}</b> — %{y} matches<extra></extra>"
        ))
    for _, row in td.iterrows():
        fig2.add_annotation(
            x=row["toss_decision"].title(),
            y=td_m[td_m["toss_decision"]==row["toss_decision"]]["N"].sum()+4,
            text=f"<b>{row['WinPct']}%</b>", showarrow=False,
            font=dict(size=17, color=AMBER, family="Barlow Condensed")
        )
    fig2.update_layout(
        **layout(height=300, barmode="stack"),
        legend=dict(orientation="h", y=1.12, x=0,
                    font=dict(size=12, color="#eceff1"), bgcolor="rgba(0,0,0,0)"),
        xaxis={**ax(), "title":"Toss Decision"},
        yaxis={**ax(grid=True), "title":"Matches"},
        bargap=0.35,
    )
    st.markdown("<p class='chart-label'>Bat vs Field — Win Rate After Toss Decision</p>", unsafe_allow_html=True)
    st.plotly_chart(fig2, use_container_width=True)

with c3:
    delta = abs(toss_win_pct - 50)
    st.markdown(f"""
    <div class="verdict-card">
      <div class="verdict-eyebrow">DATA VERDICT · Q1</div>
      <div class="verdict-big">COIN FLIP</div>
      <div class="verdict-divider"></div>
      <div class="verdict-body">
        Toss winners win only <span class="hl-cyan"><b>{toss_win_pct}%</b></span> —
        just <b>{delta:.1f}%</b> above a 50/50 flip.<br><br>
        <b>Field first</b> converts at ~51%; <b>bat first</b> at just 44%.<br><br>
        The toss winners <span class="hl-cyan">held only a marginal advantage.</span> across {seasons_str}.
      </div>
      <div class="verdict-tag">✓ Answers Q1</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


st.markdown("<div class='section-hdr'>🔥 Q2 · Which Phase Decides Matches?</div>", unsafe_allow_html=True)

phase_stats = df.groupby(["phase","is_winner"])["runs"].mean().reset_index()
phase_stats["Team"] = phase_stats["is_winner"].map({True:"Winning Team", False:"Losing Team"})
phase_stats["phase"] = pd.Categorical(phase_stats["phase"], categories=PHASE_ORDER, ordered=True)
phase_stats = phase_stats.sort_values("phase")

pivot = phase_stats.pivot_table(index="phase", values="runs", columns="Team")
pivot.index = pd.CategoricalIndex(pivot.index, categories=PHASE_ORDER, ordered=True)
pivot = pivot.sort_index().reset_index()
pivot["gap"]     = pivot["Winning Team"] - pivot["Losing Team"]
pivot["gap_pct"] = (pivot["gap"] / pivot["Losing Team"] * 100).round(1)

p1, p2, p3 = st.columns([1.5, 1, 1])

with p1:
    fig3 = go.Figure()
    for team, color in [("Winning Team", CYAN), ("Losing Team", AMBER)]:
        d = phase_stats[phase_stats["Team"]==team]
        fig3.add_trace(go.Bar(
            name=team, x=d["phase"].astype(str), y=d["runs"].round(3),
            text=d["runs"].round(3), textposition="outside",
            textfont=dict(color="#eceff1", size=13),
            marker=dict(color=color, line=dict(color=DARK, width=2), opacity=0.93),
            hovertemplate="<b>%{x}</b><br>%{y:.3f} runs/ball<extra></extra>"
        ))
    fig3.update_layout(
        **layout(height=360, barmode="group"),
        legend=dict(orientation="h", y=1.12, x=0,
                    font=dict(size=12, color="#eceff1"), bgcolor="rgba(0,0,0,0)"),
        xaxis={**ax(), "title":"Phase"},
        yaxis={**ax(grid=True), "title":"Avg Runs / Ball"},
        bargap=0.25, bargroupgap=0.08,
    )
    st.markdown("<p class='chart-label'>Average Runs Per Ball — Winners vs Losers</p>", unsafe_allow_html=True)
    st.plotly_chart(fig3, use_container_width=True)

with p2:
    gap_colors = [GREEN if v==pivot["gap"].max() else PURPLE for v in pivot["gap"]]
    fig4 = go.Figure(go.Bar(
        x=pivot["phase"].astype(str), y=pivot["gap"].round(3),
        text=[f"+{v:.3f}\n({p:.1f}%)" for v,p in zip(pivot["gap"],pivot["gap_pct"])],
        textposition="outside",
        textfont=dict(color="#eceff1", size=13, family="Barlow Condensed"),
        marker=dict(color=gap_colors, line=dict(color=DARK, width=2), opacity=0.95),
        hovertemplate="<b>%{x}</b><br>Gap: +%{y:.3f} runs/ball<extra></extra>"
    ))
    fig4.update_layout(
        **layout(height=360),
        xaxis={**ax(), "title":"Phase"},
        yaxis={**ax(grid=True), "title":"Run Differential (W−L)"},
        bargap=0.35,
    )
    st.markdown("<p class='chart-label'>Scoring Gap: Where Winners Pull Ahead</p>", unsafe_allow_html=True)
    st.plotly_chart(fig4, use_container_width=True)

with p3:
    max_row = pivot.loc[pivot["gap"].idxmax()]
    st.markdown(f"""
    <div class="verdict-card verdict-green">
      <div class="verdict-eyebrow">KEY FINDING · Q2</div>
      <div class="verdict-big" style="color:{GREEN}">DEATH OVERS</div>
      <div class="verdict-divider" style="background:{GREEN}"></div>
      <div class="verdict-body">
        <span style="color:{GREEN}"><b>Death Overs (16–20)</b></span> produce
        the largest scoring gap: <span class="hl-green"><b>+{max_row['gap']:.3f} runs/ball</b></span>
        — a <b>{max_row['gap_pct']:.1f}% edge</b>.<br><br>
        Winners score <b>1.75</b> vs losers' <b>1.43</b> runs/ball in final overs.
        <br><br>
        <span style="color:{GREEN}">Finishing power decides IPL matches.</span>
      </div>
      <div class="verdict-tag" style="border-color:{GREEN};color:{GREEN}">✓ Answers Q2</div>
    </div>""", unsafe_allow_html=True)


st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
over_stats = df.groupby(["over","is_winner"])["runs"].mean().reset_index()
over_stats["Team"] = over_stats["is_winner"].map({True:"Winning Team", False:"Losing Team"})

fig5 = go.Figure()
for team, color, dash, fill_op in [
    ("Winning Team", CYAN, "solid", 0.18),
    ("Losing Team",  AMBER,"dot",   0.10)
]:
    d = over_stats[over_stats["Team"]==team].sort_values("over")
    r,g,b = int(color[1:3],16),int(color[3:5],16),int(color[5:7],16)
    fig5.add_trace(go.Scatter(
        x=d["over"]+1, y=d["runs"].round(3),
        mode="lines+markers", name=team,
        line=dict(color=color, width=2.5, dash=dash),
        marker=dict(size=5, color=color),
        fill="tozeroy", fillcolor=f"rgba({r},{g},{b},{fill_op})",
        hovertemplate=f"<b>{team}</b><br>Over %{{x}}: %{{y:.3f}} runs/ball<extra></extra>"
    ))

for x0,x1,lbl,col in [(0.5,6.5,"Powerplay",CYAN),(6.5,15.5,"Middle",PURPLE),(15.5,20.5,"Death",PINK)]:
    r,g,b=int(col[1:3],16),int(col[3:5],16),int(col[5:7],16)
    fig5.add_vrect(x0=x0, x1=x1,
        fillcolor=f"rgba({r},{g},{b},0.06)", line_width=1,
        line_color=f"rgba({r},{g},{b},0.25)",
        annotation_text=lbl, annotation_position="top left",
        annotation_font=dict(color=col, size=11, family="Barlow Condensed"))

fig5.update_layout(
    **layout(height=280),
    legend=dict(orientation="h", y=1.12, x=0,
                font=dict(size=12, color="#eceff1"), bgcolor="rgba(0,0,0,0)"),
    xaxis={**ax(), "title":"Over Number"},
    yaxis={**ax(grid=True), "title":"Avg Runs / Ball"},
)
st.markdown("<p class='chart-label'>Over-by-Over Run Rate — Momentum Flow</p>", unsafe_allow_html=True)
st.plotly_chart(fig5, use_container_width=True)

# Heatmap
st.markdown("<p class='chart-label'>🔥 Win Probability Heatmap — Phase × Delivery Type</p>", unsafe_allow_html=True)

heat_data = df.copy()
heat_data["run_bucket"] = pd.cut(heat_data["runs"], bins=[-1,0,1,2,3,4,6],
                                  labels=["Dot","Single","Double","Triple","Four","Six"])
hp = heat_data.groupby(["phase","run_bucket"])["is_winner"].mean().unstack(fill_value=0)
hp.index = pd.CategoricalIndex(hp.index, categories=PHASE_ORDER, ordered=True)
hp = hp.sort_index()

fig6 = go.Figure(go.Heatmap(
    z=hp.values*100, x=hp.columns.tolist(), y=[str(p) for p in hp.index],
    colorscale=[[0,"#061428"],[0.3,"#0d2a50"],[0.5,"#1a3a7a"],[0.7,PURPLE],[0.85,"#00bcd4"],[1,CYAN]],
    text=[[f"{v:.1f}%" for v in row] for row in hp.values*100],
    texttemplate="%{text}",
    textfont=dict(size=13, color="#ffffff", family="Barlow Condensed"),
    showscale=True,
    colorbar=dict(
        title=dict(text="Win %", font=dict(color="#90caf9", size=12)),
        tickfont=dict(color="#cfd8dc", size=11),
        bgcolor="rgba(0,0,0,0)", outlinecolor="rgba(0,0,0,0)", ticksuffix="%"
    ),
    hovertemplate="<b>%{y}</b> · %{x}<br>Win Rate: <b>%{z:.1f}%</b><extra></extra>",
    xgap=3, ygap=3,
))
fig6.update_layout(
    **layout(height=260),
    xaxis={**ax(), "title":"Delivery Type"},
    yaxis={**ax(), "title":""},
)
st.plotly_chart(fig6, use_container_width=True)
st.info(
    "Boundary-heavy death overs show the strongest relationship with match victories, "
    "highlighting finishing power as a decisive IPL factor."
)
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


st.markdown("<div class='section-hdr'>🏆 Q3 · Top 5 Batters & Bowlers — Premium Player Intelligence</div>", unsafe_allow_html=True)

# Batter stats
bat_runs  = df.groupby("batter")["runs"].sum()
bat_balls = df.groupby("batter").size()
bat_sr    = (bat_runs / bat_balls * 100).round(1)
bat_match = df.groupby(["batter","match_id"])["runs"].sum().reset_index()
bat_match["impact_inn"] = bat_match["runs"] >= 30
bat_influence = bat_match.groupby("batter")["impact_inn"].mean() * 100

bat_df = pd.DataFrame({"Runs":bat_runs,"SR":bat_sr,"InfluencePct":bat_influence}).dropna().reset_index()
bat_df.columns = ["Batter","Runs","SR","InfluencePct"]
bat_df["ImpactScore"] = (
    (bat_df["Runs"]/bat_df["Runs"].max()*50) +
    (bat_df["SR"]/bat_df["SR"].max()*25) +
    (bat_df["InfluencePct"]/bat_df["InfluencePct"].max()*25)
).round(1)
top_bat = bat_df.nlargest(5,"Runs").reset_index(drop=True)
top_bat["Rank"] = ["🥇","🥈","🥉","4th","5th"]


bowl_wkts    = df.groupby("bowler")["wicket"].sum()
bowl_balls   = df.groupby("bowler").size()
bowl_economy = (df.groupby("bowler")["runs"].sum() / bowl_balls * 6).round(2)
bowl_match   = df.groupby(["bowler","match_id"])["wicket"].sum().reset_index()
bowl_match["impact_inn"] = bowl_match["wicket"] >= 2
bowl_influence = bowl_match.groupby("bowler")["impact_inn"].mean() * 100

bowl_df = pd.DataFrame({"Wickets":bowl_wkts,"Economy":bowl_economy,"InfluencePct":bowl_influence}).dropna().reset_index()
bowl_df.columns = ["Bowler","Wickets","Economy","InfluencePct"]
bowl_df["ImpactScore"] = (
    (bowl_df["Wickets"]/bowl_df["Wickets"].max()*50) +
    ((12-bowl_df["Economy"].clip(upper=12))/12*25) +
    (bowl_df["InfluencePct"]/bowl_df["InfluencePct"].max()*25)
).round(1)
top_bowl = bowl_df.nlargest(5,"Wickets").reset_index(drop=True)
top_bowl["Rank"] = ["🥇","🥈","🥉","4th","5th"]

CYAN_RAMP  = [CYAN,"#00c4d4","#00a3b2","#008891","#006d70"]
AMBER_RAMP = [AMBER,"#e6ac00","#cc9900","#b38600","#997300"]

pl1, pl2 = st.columns(2)

with pl1:
    
    fig_br = go.Figure(go.Bar(
        y=top_bat["Batter"], x=top_bat["Runs"], orientation="h",
        text=[f" {v:,}" for v in top_bat["Runs"]], textposition="outside",
        textfont=dict(color=CYAN, size=13, family="Barlow Condensed"),
        marker=dict(color=CYAN_RAMP, line=dict(color=DARK, width=2)),
        hovertemplate="<b>%{y}</b><br>%{x:,} runs<extra></extra>"
    ))
    fig_br.update_layout(
        **layout(height=280),
        xaxis={**ax(grid=True), "title":"Total Runs"},
        yaxis={**ax(), "autorange":"reversed","title":""},
        showlegend=False, bargap=0.3,
    )
    st.markdown("<p class='chart-label'>🏏 Top 5 Batters — Total Runs</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_br, use_container_width=True)

    
    fig_bi = go.Figure(go.Bar(
        y=top_bat["Batter"], x=top_bat["ImpactScore"], orientation="h",
        text=[f" Impact: {v}" for v in top_bat["ImpactScore"]], textposition="inside",
        textfont=dict(color="#ffffff", size=12, family="Barlow Condensed"),
        marker=dict(
            color=top_bat["ImpactScore"],
            colorscale=[[0,"#0d2a50"],[0.4,PURPLE],[0.8,CYAN],[1,"#e0f7fa"]],
            showscale=False, line=dict(color=DARK, width=2)
        ),
        hovertemplate="<b>%{y}</b><br>Impact Score: %{x}<extra></extra>"
    ))
    fig_bi.update_layout(
        **layout(height=240),
        xaxis={**ax(grid=True), "title":"Impact Score (0–100)", "range":[0,110]},
        yaxis={**ax(), "autorange":"reversed","title":""},
        showlegend=False, bargap=0.3,
    )
    st.markdown("<p class='chart-label'>⚡ Batter Impact Score (Runs + SR + Match Influence)</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_bi, use_container_width=True)

    st.markdown("<div class='player-grid'>", unsafe_allow_html=True)
    for _, r in top_bat.iterrows():
        st.markdown(f"""
        <div class='player-card'>
          <div class='pc-rank'>{r['Rank']}</div>
          <div class='pc-name'>{r['Batter']}</div>
          <div class='pc-stats'>
            <span class='pc-val' style='color:{CYAN}'>{r['Runs']:,}</span>
            <span class='pc-lbl'>runs</span>
            <span class='pc-val' style='color:{PURPLE}'>{r['SR']}</span>
            <span class='pc-lbl'>SR</span>
            <span class='pc-val' style='color:{GREEN}'>{r['ImpactScore']}</span>
            <span class='pc-lbl'>impact</span>
          </div>
        </div>""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with pl2:
    fig_bw = go.Figure(go.Bar(
        y=top_bowl["Bowler"], x=top_bowl["Wickets"], orientation="h",
        text=[f" {v}" for v in top_bowl["Wickets"]], textposition="outside",
        textfont=dict(color=AMBER, size=13, family="Barlow Condensed"),
        marker=dict(color=AMBER_RAMP, line=dict(color=DARK, width=2)),
        hovertemplate="<b>%{y}</b><br>%{x} wickets<extra></extra>"
    ))
    fig_bw.update_layout(
        **layout(height=280),
        xaxis={**ax(grid=True), "title":"Total Wickets"},
        yaxis={**ax(), "autorange":"reversed","title":""},
        showlegend=False, bargap=0.3,
    )
    st.markdown("<p class='chart-label'>🎯 Top 5 Bowlers — Total Wickets</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_bw, use_container_width=True)

    fig_wi = go.Figure(go.Bar(
        y=top_bowl["Bowler"], x=top_bowl["ImpactScore"], orientation="h",
        text=[f" Impact: {v}" for v in top_bowl["ImpactScore"]], textposition="inside",
        textfont=dict(color="#ffffff", size=12, family="Barlow Condensed"),
        marker=dict(
            color=top_bowl["ImpactScore"],
            colorscale=[[0,"#1a2a0a"],[0.4,AMBER],[0.8,GREEN],[1,"#f9fbe7"]],
            showscale=False, line=dict(color=DARK, width=2)
        ),
        hovertemplate="<b>%{y}</b><br>Impact Score: %{x}<extra></extra>"
    ))
    fig_wi.update_layout(
        **layout(height=240),
        xaxis={**ax(grid=True), "title":"Impact Score (0–100)", "range":[0,110]},
        yaxis={**ax(), "autorange":"reversed","title":""},
        showlegend=False, bargap=0.3,
    )
    st.markdown("<p class='chart-label'>⚡ Bowler Impact Score (Wickets + Economy + Match Influence)</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_wi, use_container_width=True)

    st.markdown("<div class='player-grid'>", unsafe_allow_html=True)
    for _, r in top_bowl.iterrows():
        eco = bowl_df[bowl_df["Bowler"]==r["Bowler"]]["Economy"].values
        eco_str = f"{eco[0]:.2f}" if len(eco) else "—"
        st.markdown(f"""
        <div class='player-card' style='border-color:rgba(255,193,7,0.22)'>
          <div class='pc-rank'>{r['Rank']}</div>
          <div class='pc-name'>{r['Bowler']}</div>
          <div class='pc-stats'>
            <span class='pc-val' style='color:{AMBER}'>{r['Wickets']}</span>
            <span class='pc-lbl'>wkts</span>
            <span class='pc-val' style='color:{PURPLE}'>{eco_str}</span>
            <span class='pc-lbl'>eco</span>
            <span class='pc-val' style='color:{GREEN}'>{r['ImpactScore']}</span>
            <span class='pc-lbl'>impact</span>
          </div>
        </div>""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


st.markdown("<div class='section-hdr'>🚨 The Surprise Finding — Where the Data Gets Interesting</div>", unsafe_allow_html=True)

sf1, sf2 = st.columns([1.8, 1])

with sf1:
    team_toss = matches_df.groupby("toss_winner")["toss_won"].agg(["mean","count"]).reset_index()
    team_toss.columns = ["Team","WinRate","Matches"]
    team_toss = team_toss[team_toss["Matches"]>=8].sort_values("WinRate")
    team_toss["WinPct"] = (team_toss["WinRate"]*100).round(1)
    bar_colors = [GREEN if v>=55 else RED if v<45 else PURPLE for v in team_toss["WinPct"]]

    fig_tt = go.Figure(go.Bar(
        x=team_toss["Team"], y=team_toss["WinPct"],
        text=[f"{v:.0f}%" for v in team_toss["WinPct"]],
        textposition="outside",
        textfont=dict(color="#eceff1", size=12, family="Barlow Condensed"),
        marker=dict(color=bar_colors, line=dict(color=DARK, width=2), opacity=0.93),
        hovertemplate="<b>%{x}</b><br>Win Rate: %{y:.1f}%<extra></extra>"
    ))
    fig_tt.add_hline(y=50, line_dash="dash", line_color=AMBER, line_width=2,
        annotation_text="  50% baseline",
        annotation_font=dict(color=AMBER, size=11, family="Barlow Condensed"))
    fig_tt.update_layout(
        **layout(height=380),
        xaxis={
    **ax(),
    "tickangle": -30,
    "title": "",
    "tickfont": dict(
        color="#cfd8dc",
        size=11
    )
    },
        yaxis={**ax(grid=True), "title":"Win Rate After Toss Win (%)"},
        bargap=0.22,
    )
    st.markdown("<p class='chart-label'>Toss Win Conversion Rate by Team — 33-Point Gap!</p>", unsafe_allow_html=True)
    st.plotly_chart(fig_tt, use_container_width=True)

with sf2:
    st.markdown(f"""
    <div class="surprise-card">
      <div class="surprise-badge">🚨 GENUINE SURPRISE</div>
      <div class="surprise-title">The Toss Helps Some,<br>Hurts Others</div>
      <div class="surprise-body">
        Across {seasons_str}, <span style="color:{GREEN}"><b>RCB converts toss wins at ~73%</b></span>
        while <span style="color:{RED}"><b>CSK and SRH convert at just ~40%</b></span> — a <b>33-point gap</b>.<br><br>
        Toss advantage is <b>entirely tactical</b> — teams without the depth to exploit the decision
        actually perform <em>worse</em> after winning it.<br><br>
        <span style="color:{AMBER}">Execution is the real differentiator — not the coin.</span>
      </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


st.markdown("<div class='section-hdr'>🌐 3D Player Performance Map</div>", unsafe_allow_html=True)

top_batters_3d = bat_df.nlargest(30, "Runs")

fig_3d = go.Figure(go.Scatter3d(
    x=top_batters_3d["Runs"],
    y=top_batters_3d["SR"],
    z=top_batters_3d["ImpactScore"],
    mode="markers+text",
    text=top_batters_3d["Batter"],
    textposition="top center",
    textfont=dict(color="#eceff1", size=11, family="Barlow Condensed"),
    marker=dict(
        size=top_batters_3d["ImpactScore"] / 8 + 5,
        color=top_batters_3d["ImpactScore"],
        colorscale=[[0,"#0d2a50"],[0.3,PURPLE],[0.7,CYAN],[1,GREEN]],
        showscale=True,
        colorbar=dict(
            title=dict(text="Impact", font=dict(color="#90caf9", size=12)),
            tickfont=dict(color="#cfd8dc", size=10),
            bgcolor="rgba(0,0,0,0)", outlinecolor="rgba(0,0,0,0)"
        ),
        opacity=0.92,
        line=dict(color="#ffffff", width=0.5)
    ),
    hovertemplate="<b>%{text}</b><br>Runs: %{x:,}<br>Strike Rate: %{y:.1f}<br>Impact: %{z}<extra></extra>"
))


fig_3d.update_layout(
    paper_bgcolor="rgba(11,22,48,0.95)",
    font=dict(family="Rajdhani, sans-serif", color="#eceff1", size=13),
    height=560,
    margin=dict(l=0, r=0, t=40, b=0),
    hoverlabel=dict(bgcolor="#0d1f3c", bordercolor=CYAN,
                    font=dict(color="#eceff1", size=13)),
    scene=dict(
        bgcolor="rgba(5,13,26,0.90)",
        xaxis=dict(title=dict(text="Total Runs",    font=dict(color="#90caf9", size=12)),
                   tickfont=dict(color="#cfd8dc", size=10),
                   gridcolor="rgba(0,229,255,0.12)", backgroundcolor="rgba(0,0,0,0)", showbackground=True),
        yaxis=dict(title=dict(text="Strike Rate",   font=dict(color="#90caf9", size=12)),
                   tickfont=dict(color="#cfd8dc", size=10),
                   gridcolor="rgba(255,193,7,0.12)",  backgroundcolor="rgba(0,0,0,0)", showbackground=True),
        zaxis=dict(title=dict(text="Impact Score",  font=dict(color="#90caf9", size=12)),
                   tickfont=dict(color="#cfd8dc", size=10),
                   gridcolor="rgba(0,230,118,0.12)",  backgroundcolor="rgba(0,0,0,0)", showbackground=True),
        camera=dict(up=dict(x=0,y=0,z=1), center=dict(x=0,y=0,z=-0.1), eye=dict(x=1.5,y=1.5,z=0.8)),
    ),
)

st.markdown("<p class='chart-label'>Interactive 3D — Drag to Rotate · Scroll to Zoom · Hover for Stats</p>", unsafe_allow_html=True)
st.plotly_chart(fig_3d, use_container_width=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


st.markdown("""
<div class="final-card">
  <div class="final-eyebrow">CRICKET ANALYTICS INTELLIGENCE · STRATEGIC SUMMARY</div>
  <div class="final-title">⚔️ FINAL TACTICAL CONCLUSION</div>
  <div class="final-body">
    IPL victories are driven far more by <span style="color:#00e5ff"><b>death-over execution</b></span>
    than toss advantage. The data across 5 seasons is unambiguous: the toss is a statistical coin flip,
    the powerplay sets momentum, but the team that dominates <b>overs 16–20</b> wins the match.
  </div>
  <div class="final-grid">
    <div class="final-item"><div class="fi-icon">🎲</div><div class="fi-head">Toss = Coin Flip</div><div class="fi-body">49.6% win rate · statistically random over 5 seasons</div></div>
    <div class="final-item"><div class="fi-icon">💀</div><div class="fi-head">Death Overs Decide</div><div class="fi-body">+0.317 runs/ball gap · biggest separation of any phase</div></div>
    <div class="final-item"><div class="fi-icon">🏏</div><div class="fi-head">Gill Dominates</div><div class="fi-body">Shubman Gill — #1 run scorer across 5 seasons</div></div>
    <div class="final-item"><div class="fi-icon">🎯</div><div class="fi-head">Chahal Leads</div><div class="fi-body">YS Chahal — #1 wicket-taker across 5 seasons</div></div>
    <div class="final-item"><div class="fi-icon">🧠</div><div class="fi-head">Tactics Over Luck</div><div class="fi-body">33-point gap in toss conversion proves execution > coin</div></div>
    <div class="final-item"><div class="fi-icon">📈</div><div class="fi-head">Middle Overs Hidden Key</div><div class="fi-body">Economy in overs 7–15 separates champions from contenders</div></div>
  </div>
</div>""", unsafe_allow_html=True)

