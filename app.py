"""
app.py - Streamlit Pacman Q-Learning App
Retro arcade aesthetic with live training + game visualization
"""
import streamlit as st
import numpy as np
import json, os, time, pickle
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import matplotlib
matplotlib.use("Agg")

from environment import PacmanEnv, MAZE
from agent import QLearningAgent

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Q-Learning Pacman",
    page_icon="👾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS  —  retro arcade neon style
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Orbitron:wght@400;700;900&display=swap');

:root {
    --neon-yellow: #FFE500;
    --neon-blue:   #00F5FF;
    --neon-pink:   #FF006E;
    --neon-green:  #39FF14;
    --dark-bg:     #05050F;
    --card-bg:     #0D0D2B;
}

html, body, [class*="css"] {
    background-color: var(--dark-bg) !important;
    color: #ffffff !important;
}

.stApp { background-color: var(--dark-bg) !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--card-bg) !important;
    border-right: 2px solid var(--neon-blue);
}

/* Title */
.arcade-title {
    font-family: 'Press Start 2P', monospace;
    font-size: 2.2rem;
    color: var(--neon-yellow);
    text-shadow: 0 0 20px #FFE500, 0 0 40px #FFE500, 0 0 60px #FF8C00;
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
    letter-spacing: 2px;
    animation: flicker 3s infinite;
}

@keyframes flicker {
    0%,100%{opacity:1} 92%{opacity:1} 93%{opacity:.7} 95%{opacity:1} 97%{opacity:.8} 99%{opacity:1}
}

.arcade-sub {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.85rem;
    color: var(--neon-blue);
    text-align: center;
    letter-spacing: 4px;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
    text-shadow: 0 0 10px var(--neon-blue);
}

/* Metric cards */
.metric-card {
    background: var(--card-bg);
    border: 1px solid var(--neon-blue);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    text-align: center;
    box-shadow: 0 0 15px rgba(0,245,255,0.2);
    margin-bottom: 0.5rem;
}
.metric-label {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.6rem;
    color: var(--neon-blue);
    letter-spacing: 2px;
    text-transform: uppercase;
}
.metric-value {
    font-family: 'Press Start 2P', monospace;
    font-size: 1.4rem;
    color: var(--neon-yellow);
    text-shadow: 0 0 10px var(--neon-yellow);
    margin-top: 0.3rem;
}

/* Section headers */
.section-header {
    font-family: 'Orbitron', sans-serif;
    font-size: 1rem;
    color: var(--neon-green);
    text-shadow: 0 0 8px var(--neon-green);
    border-left: 4px solid var(--neon-green);
    padding-left: 0.8rem;
    margin: 1.5rem 0 1rem 0;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* Buttons */
.stButton > button {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.55rem !important;
    background: transparent !important;
    color: var(--neon-yellow) !important;
    border: 2px solid var(--neon-yellow) !important;
    border-radius: 4px !important;
    padding: 0.7rem 1.2rem !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    text-shadow: 0 0 8px var(--neon-yellow) !important;
    box-shadow: 0 0 10px rgba(255,229,0,0.2) !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: var(--neon-yellow) !important;
    color: #000 !important;
    box-shadow: 0 0 25px rgba(255,229,0,0.6) !important;
    text-shadow: none !important;
}

/* Sliders */
.stSlider label {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.7rem !important;
    color: var(--neon-blue) !important;
    letter-spacing: 1px !important;
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, var(--neon-blue), var(--neon-green)) !important;
}

/* Info / success boxes */
.stInfo, .stSuccess, .stWarning {
    background: var(--card-bg) !important;
    border-radius: 6px !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.65rem !important;
    letter-spacing: 1px !important;
}

/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }

.insert-coin {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.65rem;
    color: var(--neon-pink);
    text-align: center;
    animation: blink 1s step-start infinite;
    text-shadow: 0 0 10px var(--neon-pink);
    margin-bottom: 1rem;
}
@keyframes blink { 50% { opacity: 0; } }

.scoreboard {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.7rem;
    background: var(--card-bg);
    border: 2px solid var(--neon-pink);
    border-radius: 8px;
    padding: 1rem;
    box-shadow: 0 0 20px rgba(255,0,110,0.3);
    text-align: center;
}
.score-row { margin: 0.4rem 0; color: var(--neon-yellow); }

.legend-box {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.65rem;
    background: var(--card-bg);
    border: 1px solid #333;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    letter-spacing: 1px;
}
.legend-row { margin: 0.3rem 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def moving_avg(vals, w=20):
    if len(vals) < w:
        return np.array(vals, dtype=float)
    return np.convolve(vals, np.ones(w)/w, mode="valid")

def draw_maze(env, title=""):
    """Draw the Pacman maze using matplotlib with neon arcade style."""
    rows, cols = env.rows, env.cols
    cell = 0.5

    fig, ax = plt.subplots(figsize=(cols*cell, rows*cell))
    fig.patch.set_facecolor("#05050F")
    ax.set_facecolor("#05050F")
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.axis("off")

    for r in range(rows):
        for c in range(cols):
            x, y = c, rows - r - 1
            v = env.maze[r][c]
            if v == 1:
                rect = patches.FancyBboxPatch(
                    (x+0.05, y+0.05), 0.9, 0.9,
                    boxstyle="round,pad=0.05",
                    linewidth=0, facecolor="#1A1AFF",
                )
                ax.add_patch(rect)
                # neon glow border
                rect2 = patches.FancyBboxPatch(
                    (x+0.07, y+0.07), 0.86, 0.86,
                    boxstyle="round,pad=0.04",
                    linewidth=1, edgecolor="#4444FF",
                    facecolor="none",
                )
                ax.add_patch(rect2)
            elif v == 2:
                ax.add_patch(plt.Circle((x+0.5, y+0.5), 0.08,
                                        color="#FFE500", zorder=3))

    # Pacman
    px, py = env.pac_col, rows - env.pac_row - 1
    pac = plt.Circle((px+0.5, py+0.5), 0.38, color="#FFE500", zorder=5)
    ax.add_patch(pac)
    # mouth
    wedge = patches.Wedge(
        (px+0.5, py+0.5), 0.38,
        -30, 30, color="#05050F", zorder=6
    )
    ax.add_patch(wedge)

    # Ghosts
    ghost_colors = ["#FF006E", "#FF8C00", "#00F5FF"]
    for i, g in enumerate(env.ghosts):
        gx, gy = g.col, rows - g.row - 1
        col = ghost_colors[i % len(ghost_colors)]
        body = plt.Circle((gx+0.5, gy+0.55), 0.35, color=col, zorder=5)
        ax.add_patch(body)
        skirt = patches.FancyBboxPatch(
            (gx+0.15, gy+0.2), 0.7, 0.35,
            boxstyle="square,pad=0",
            facecolor=col, zorder=5, linewidth=0
        )
        ax.add_patch(skirt)
        # eyes
        ax.add_patch(plt.Circle((gx+0.35, gy+0.6), 0.09, color="white", zorder=6))
        ax.add_patch(plt.Circle((gx+0.65, gy+0.6), 0.09, color="white", zorder=6))
        ax.add_patch(plt.Circle((gx+0.38, gy+0.58), 0.05, color="#0000AA", zorder=7))
        ax.add_patch(plt.Circle((gx+0.68, gy+0.58), 0.05, color="#0000AA", zorder=7))

    if title:
        ax.set_title(title, color="#FFE500", fontsize=9,
                     fontfamily="monospace", pad=4)

    plt.tight_layout(pad=0)
    return fig


def plot_training(history):
    rewards  = history["rewards"]
    lengths  = history["lengths"]
    epsilons = history["epsilons"]
    food     = history["food_pcts"]
    eps_range = range(1, len(rewards)+1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.patch.set_facecolor("#05050F")
    for ax in axes.flat:
        ax.set_facecolor("#0D0D2B")
        ax.tick_params(colors="#aaaaaa", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    def _plot(ax, data, color, label, title, ma=True):
        ax.plot(eps_range, data, alpha=0.25, color=color, linewidth=0.7)
        if ma and len(data) >= 20:
            sm = moving_avg(data)
            x  = range(len(data)-len(sm)+1, len(data)+1)
            ax.plot(x, sm, color=color, linewidth=2, label="MA-20")
        ax.set_title(title, color=color, fontsize=8, fontfamily="monospace")
        ax.set_ylabel(label, color="#aaaaaa", fontsize=7)
        ax.grid(True, alpha=0.15, color="#333355")

    _plot(axes[0,0], rewards,  "#00F5FF", "Reward",  "EPISODE REWARD")
    axes[0,0].axhline(0, color="#555", linewidth=0.7, linestyle="--")
    _plot(axes[0,1], lengths,  "#FFE500", "Steps",   "EPISODE LENGTH")
    _plot(axes[1,0], epsilons, "#FF006E", "Epsilon", "EXPLORATION ε", ma=False)
    axes[1,0].set_ylim(0, 1.05)
    _plot(axes[1,1], food,     "#39FF14", "Food %",  "FOOD COLLECTED %")

    fig.suptitle("Q-LEARNING TRAINING CURVES", color="#FFE500",
                 fontsize=11, fontfamily="monospace", y=1.01)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "agent" not in st.session_state:
    st.session_state.agent   = None
if "history" not in st.session_state:
    st.session_state.history = None
if "trained" not in st.session_state:
    st.session_state.trained = False
if "env" not in st.session_state:
    st.session_state.env = PacmanEnv()
if "play_state" not in st.session_state:
    st.session_state.play_state = None
if "play_done" not in st.session_state:
    st.session_state.play_done = True
if "play_score" not in st.session_state:
    st.session_state.play_score = 0
if "play_steps" not in st.session_state:
    st.session_state.play_steps = 0


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="arcade-title">👾 PACMAN Q-LEARNING</div>', unsafe_allow_html=True)
st.markdown('<div class="arcade-sub">Reinforcement Learning × Arcade Classic</div>', unsafe_allow_html=True)
st.markdown('<div class="insert-coin">▶ INSERT COIN ◀</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR — Controls
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">⚙ SETTINGS</div>', unsafe_allow_html=True)

    episodes = st.slider("TRAINING EPISODES", 100, 1000, 300, 50)
    lr       = st.slider("LEARNING RATE (α)", 0.01, 0.5, 0.1, 0.01)
    gamma    = st.slider("DISCOUNT (γ)", 0.80, 0.99, 0.95, 0.01)
    eps_dec  = st.slider("ε DECAY RATE", 0.990, 0.999, 0.995, 0.001, format="%.3f")

    st.markdown('<div class="section-header">🎮 ACTIONS</div>', unsafe_allow_html=True)

    train_btn = st.button("🚀 TRAIN AGENT")
    play_btn  = st.button("▶  WATCH AGENT PLAY")
    reset_btn = st.button("↺  RESET ALL")

    st.markdown("---")
    st.markdown("""
    <div class="legend-box">
    <div class="legend-row">🟡 PACMAN (agent)</div>
    <div class="legend-row">🔴 GHOST 1</div>
    <div class="legend-row">🟠 GHOST 2</div>
    <div class="legend-row">🔵 GHOST 3</div>
    <div class="legend-row">🟡· FOOD PELLET</div>
    <div class="legend-row">🟦 WALL</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# RESET
# ─────────────────────────────────────────────
if reset_btn:
    st.session_state.agent    = None
    st.session_state.history  = None
    st.session_state.trained  = False
    st.session_state.play_done = True
    st.rerun()


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
if train_btn:
    st.session_state.trained = False

    env   = PacmanEnv()
    agent = QLearningAgent(
        lr=lr, gamma=gamma,
        epsilon=1.0, epsilon_min=0.05,
        epsilon_decay=eps_dec,
    )

    rewards, lengths, epsilons, food_pcts = [], [], [], []

    st.markdown('<div class="section-header">📡 TRAINING IN PROGRESS</div>', unsafe_allow_html=True)
    prog_bar  = st.progress(0)
    stat_cols = st.columns(4)
    ep_display   = stat_cols[0].empty()
    avg_display  = stat_cols[1].empty()
    eps_display  = stat_cols[2].empty()
    food_display = stat_cols[3].empty()
    live_chart   = st.empty()

    for ep in range(1, episodes+1):
        state = env.reset()
        total_r = 0
        while True:
            action = agent.select_action(state, training=True)
            ns, r, done, info = env.step(action)
            agent.update(state, action, r, ns, done)
            state   = ns
            total_r += r
            if done:
                break
        agent.decay_epsilon()
        rewards.append(total_r)
        lengths.append(env.steps)
        epsilons.append(agent.epsilon)
        food_pcts.append(info["food"] / env.total_food * 100)

        prog_bar.progress(ep / episodes)

        if ep % 10 == 0 or ep == episodes:
            avg = np.mean(rewards[-50:])
            ep_display.markdown(f'<div class="metric-card"><div class="metric-label">EPISODE</div><div class="metric-value">{ep}</div></div>', unsafe_allow_html=True)
            avg_display.markdown(f'<div class="metric-card"><div class="metric-label">AVG REWARD</div><div class="metric-value">{avg:.0f}</div></div>', unsafe_allow_html=True)
            eps_display.markdown(f'<div class="metric-card"><div class="metric-label">EPSILON</div><div class="metric-value">{agent.epsilon:.3f}</div></div>', unsafe_allow_html=True)
            food_display.markdown(f'<div class="metric-card"><div class="metric-label">FOOD %</div><div class="metric-value">{food_pcts[-1]:.0f}%</div></div>', unsafe_allow_html=True)

        if ep % 20 == 0 or ep == episodes:
            fig = plot_training({
                "rewards": rewards, "lengths": lengths,
                "epsilons": epsilons, "food_pcts": food_pcts,
            })
            live_chart.pyplot(fig)
            plt.close(fig)

    st.session_state.agent   = agent
    st.session_state.history = {
        "rewards": rewards, "lengths": lengths,
        "epsilons": epsilons, "food_pcts": food_pcts,
    }
    st.session_state.trained = True
    st.success("✅ TRAINING COMPLETE! Click ▶ WATCH AGENT PLAY in the sidebar.")


# ─────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎮  GAME", "📊  TRAINING CURVES", "🧠  HOW IT WORKS"])

# ── TAB 1: GAME ──────────────────────────────
with tab1:
    if not st.session_state.trained:
        st.markdown('<div class="section-header">🗺 MAZE PREVIEW</div>', unsafe_allow_html=True)
        env_prev = PacmanEnv()
        fig = draw_maze(env_prev, "MAZE — TRAIN THE AGENT TO SEE IT PLAY!")
        st.pyplot(fig)
        plt.close(fig)
        st.info("👆 Configure settings in the sidebar, then click **🚀 TRAIN AGENT** to begin!")
    else:
        agent = st.session_state.agent

        if play_btn or (not st.session_state.play_done):
            if play_btn:
                env = PacmanEnv()
                st.session_state.env        = env
                st.session_state.play_state = env.reset()
                st.session_state.play_done  = False
                st.session_state.play_score = 0
                st.session_state.play_steps = 0

            env   = st.session_state.env
            state = st.session_state.play_state

            col_game, col_info = st.columns([3, 1])

            with col_info:
                st.markdown('<div class="section-header">📟 STATS</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="scoreboard">
                  <div class="score-row">SCORE</div>
                  <div style="font-size:1.4rem;color:#FFE500;text-shadow:0 0 10px #FFE500">{env.score}</div>
                  <br>
                  <div class="score-row">FOOD</div>
                  <div style="font-size:1.1rem;color:#39FF14">{env.food_eaten}/{env.total_food}</div>
                  <br>
                  <div class="score-row">STEPS</div>
                  <div style="font-size:1.1rem;color:#00F5FF">{env.steps}</div>
                  <br>
                  <div class="score-row">ε</div>
                  <div style="font-size:0.9rem;color:#FF006E">{agent.epsilon:.3f}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown('<div style="margin-top:1rem"></div>', unsafe_allow_html=True)
                q_vals = agent._get_q(state)
                dirs   = ["⬆ UP","⬇ DOWN","⬅ LEFT","➡ RIGHT"]
                best   = int(np.argmax(q_vals))
                st.markdown('<div class="section-header" style="font-size:0.6rem">Q-VALUES</div>', unsafe_allow_html=True)
                for i,(d,v) in enumerate(zip(dirs, q_vals)):
                    color = "#39FF14" if i==best else "#aaaaaa"
                    bar_w = int(min(100, max(0, (v - q_vals.min()) /
                                   (q_vals.max()-q_vals.min()+1e-9) * 100)))
                    st.markdown(
                        f'<div style="font-family:monospace;font-size:0.65rem;color:{color};margin:3px 0">'
                        f'{d}: <span style="color:#FFE500">{v:.1f}</span>'
                        f'<div style="height:4px;width:{bar_w}%;background:{color};border-radius:2px;margin-top:2px"></div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            with col_game:
                game_ph = st.empty()

                if not st.session_state.play_done:
                    action = agent.select_action(state, training=False)
                    next_state, reward, done, info = env.step(action)
                    st.session_state.play_state = next_state
                    st.session_state.play_done  = done

                    fig = draw_maze(env, f"EPISODE — SCORE: {env.score}")
                    game_ph.pyplot(fig)
                    plt.close(fig)

                    if done:
                        if env.food_eaten == env.total_food:
                            st.success("🎉 PACMAN WON! ALL FOOD COLLECTED!")
                        else:
                            st.error("💀 PACMAN WAS CAUGHT BY A GHOST!")
                        st.session_state.play_done = True
                    else:
                        time.sleep(0.12)
                        st.rerun()
        else:
            env_prev = PacmanEnv()
            fig = draw_maze(env_prev, "AGENT TRAINED! ▶ Click WATCH AGENT PLAY")
            st.pyplot(fig)
            plt.close(fig)


# ── TAB 2: TRAINING CURVES ────────────────────
with tab2:
    if st.session_state.history:
        st.markdown('<div class="section-header">📈 TRAINING RESULTS</div>', unsafe_allow_html=True)
        h = st.session_state.history

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f'<div class="metric-card"><div class="metric-label">TOTAL EPISODES</div><div class="metric-value">{len(h["rewards"])}</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><div class="metric-label">BEST REWARD</div><div class="metric-value">{max(h["rewards"]):.0f}</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-card"><div class="metric-label">FINAL AVG(20)</div><div class="metric-value">{np.mean(h["rewards"][-20:]):.0f}</div></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-card"><div class="metric-label">Q-TABLE STATES</div><div class="metric-value">{len(st.session_state.agent.q_table)}</div></div>', unsafe_allow_html=True)

        fig = plot_training(h)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Train the agent first to see learning curves here!")


# ── TAB 3: HOW IT WORKS ──────────────────────
with tab3:
    st.markdown('<div class="section-header">🧠 Q-LEARNING ALGORITHM</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="font-family:'Orbitron',sans-serif; font-size:0.75rem; line-height:2; color:#cccccc">

    **Q-Learning** is a model-free Reinforcement Learning algorithm where an agent learns
    to make decisions by trial and error, using a Q-table to store the expected reward
    for each (state, action) pair.

    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header" style="font-size:0.7rem">📐 BELLMAN EQUATION</div>', unsafe_allow_html=True)
        st.latex(r"Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]")
        st.markdown("""
        <div style="font-family:'Orbitron',sans-serif;font-size:0.65rem;color:#aaaaaa;line-height:2">
        • <b style="color:#00F5FF">α</b> = Learning rate (how fast to update)<br>
        • <b style="color:#FFE500">γ</b> = Discount factor (value of future rewards)<br>
        • <b style="color:#39FF14">r</b> = Immediate reward received<br>
        • <b style="color:#FF006E">s'</b> = Next state after action
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-header" style="font-size:0.7rem">🏆 REWARD STRUCTURE</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-family:'Press Start 2P',monospace;font-size:0.55rem;line-height:2.5">
        <span style="color:#39FF14">+10</span>  EAT A FOOD PELLET<br>
        <span style="color:#39FF14">+500</span> CLEAR ALL FOOD<br>
        <span style="color:#FF006E">-200</span> CAUGHT BY GHOST<br>
        <span style="color:#FFE500">-1</span>   EACH TIME STEP
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="font-size:0.7rem">🔄 TRAINING LOOP</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Orbitron',sans-serif;font-size:0.65rem;color:#cccccc;line-height:2.2">
    1. Agent observes <b style="color:#00F5FF">state</b> (positions of Pacman + Ghosts)<br>
    2. Agent picks <b style="color:#FFE500">action</b> using ε-greedy policy<br>
    3. Environment returns <b style="color:#39FF14">reward</b> + new state<br>
    4. Q-table is updated using the <b style="color:#FF006E">Bellman equation</b><br>
    5. Epsilon <b style="color:#FF8C00">decays</b> → less exploration, more exploitation<br>
    6. Repeat until convergence!
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="font-size:0.7rem">📦 STATE SPACE</div>', unsafe_allow_html=True)
    st.code("state = (pac_row, pac_col, ghost0_row, ghost0_col, ghost1_row, ghost1_col, ghost2_row, ghost2_col)", language="python")
    st.markdown("""
    <div style="font-family:'Orbitron',sans-serif;font-size:0.65rem;color:#aaaaaa">
    The Q-table maps each unique state tuple → array of 4 Q-values (one per action: UP / DOWN / LEFT / RIGHT).
    New states get initialized to zeros.
    </div>
    """, unsafe_allow_html=True)
