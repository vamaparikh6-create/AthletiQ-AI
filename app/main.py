import streamlit as st
import pandas as pd
import joblib
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AthletiQ AI",
    page_icon="🏏",
    layout="wide"
)

# =========================================================
# LOAD CSS
# =========================================================

with open("app/style.css", "r") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# =========================================================
# LOAD MODELS
# =========================================================

batter_model = joblib.load("models/talent_scout_model.pkl")
batter_encoder = joblib.load("models/label_encoder.pkl")

bowler_model = joblib.load("models/bowler_talent_model.pkl")
bowler_encoder = joblib.load("models/bowler_label_encoder.pkl")

# =========================================================
# LOAD DATASETS
# =========================================================

batters_df = pd.read_csv("data/final_scouting_dataset.csv")
bowlers_df = pd.read_csv("data/final_bowler_scouting_dataset.csv")

# =========================================================
# FEATURES
# =========================================================

batter_features = [
    "batting_average",
    "strike_rate",
    "boundary_percentage",
    "aggression_score",
    "consistency_score",
    "experience_score",
    "impact_score",
    "talent_score"
]

bowler_features = [
    "economy_rate",
    "bowling_average",
    "bowling_strike_rate",
    "dot_ball_percentage",
    "wicket_taking_score",
    "economy_score",
    "control_score",
    "experience_score",
    "impact_score",
    "bowler_talent_score"
]

# =========================================================
# NAME CLEANING + MAPPING
# =========================================================

def clean_name(name):
    return (
        str(name)
        .lower()
        .replace(".", "")
        .replace(" ", "")
        .strip()
    )


name_mapping = {
    "rohitsharma": "RG Sharma",
    "rgsharma": "RG Sharma",

    "viratkohli": "V Kohli",
    "vkohli": "V Kohli",

    "jaspritbumrah": "JJ Bumrah",
    "jjbumrah": "JJ Bumrah",
    "bumrah": "JJ Bumrah",

    "suryakumaryadav": "SA Yadav",
    "suryakumar": "SA Yadav",
    "sky": "SA Yadav",
    "sayadav": "SA Yadav",

    "msdhoni": "MS Dhoni",
    "mahendrasinghdhoni": "MS Dhoni",

    "sachintendulkar": "SR Tendulkar",
    "srtendulkar": "SR Tendulkar",

    "shubmangill": "Shubman Gill",
    "gill": "Shubman Gill",

    "abhisheksharma": "Abhishek Sharma",

    "rashidkhan": "Rashid Khan",

    "mohammedshami": "Mohammed Shami",
    "mohammadshami": "Mohammed Shami",
    "shami": "Mohammed Shami",

    "hardikpandya": "HH Pandya",
    "hhpandya": "HH Pandya",

    "ravindrajadeja": "RA Jadeja",
    "rajadeja": "RA Jadeja",

    "klrahul": "KL Rahul"
}


def mapped_name(name):
    cleaned = clean_name(name)
    return name_mapping.get(cleaned, name)


batters_df["clean_batter"] = batters_df["batter"].apply(clean_name)
bowlers_df["clean_bowler"] = bowlers_df["bowler"].apply(clean_name)

# =========================================================
# HELPERS
# =========================================================

def render_html(code):
    st.markdown(code, unsafe_allow_html=True)


def show_result_card(label, confidence):
    render_html(
        f'<div class="result-card">'
        f'<h2>{label}</h2>'
        f'<p>AI Confidence: {confidence:.2f}%</p>'
        f'</div>'
    )


def show_metric_card(title, value):
    render_html(
        f'<div class="profile-metric-card">'
        f'<p>{title}</p>'
        f'<h2>{value}</h2>'
        f'</div>'
    )


def get_batter_data(player_name):
    final_name = mapped_name(player_name)
    return batters_df[
        batters_df["clean_batter"] == clean_name(final_name)
    ]


def get_bowler_data(player_name):
    final_name = mapped_name(player_name)
    return bowlers_df[
        bowlers_df["clean_bowler"] == clean_name(final_name)
    ]


def auto_detect_player(player_name):
    mapped = mapped_name(player_name)
    cleaned = clean_name(mapped)

    specialist_bowlers = [
        "jjbumrah",
        "jaspritbumrah",
        "mohammedshami",
        "mohammadshami",
        "shami",
        "rashidkhan",
        "yuzvendrachahal",
        "yschahal",
        "ravichandranashwin",
        "rashwin",
        "trentrboult",
        "trentboult",
        "kagisorabada",
        "krabada",
        "lasithmalinga",
        "slmalinga",
        "bhuvneshwarkumar",
        "bkumarkumar",
        "umeshyadav",
        "uyadav",
        "mohammedsiraj",
        "mohammadsiraj",
        "msiraj",
        "kuldeepyadav",
        "kyadav"
    ]

    if cleaned in specialist_bowlers:
        bowler_result = get_bowler_data(player_name)
        if not bowler_result.empty:
            return "Bowler", bowler_result.iloc[[0]]

    batter_result = get_batter_data(player_name)
    bowler_result = get_bowler_data(player_name)

    if not batter_result.empty and bowler_result.empty:
        return "Batter", batter_result.iloc[[0]]

    if bowler_result.empty and not batter_result.empty:
        return "Batter", batter_result.iloc[[0]]

    if not bowler_result.empty and batter_result.empty:
        return "Bowler", bowler_result.iloc[[0]]

    if not batter_result.empty and not bowler_result.empty:
        batter_runs = batter_result["total_runs"].values[0]
        bowler_wickets = bowler_result["wickets"].values[0]

        if bowler_wickets >= 30 and batter_runs < 1000:
            return "Bowler", bowler_result.iloc[[0]]
        else:
            return "Batter", batter_result.iloc[[0]]

    return None, pd.DataFrame()


def predict_batter(input_df):
    prediction = batter_model.predict(input_df[batter_features])
    label = batter_encoder.inverse_transform(prediction)[0]
    confidence = batter_model.predict_proba(input_df[batter_features]).max() * 100
    return label, confidence


def predict_bowler(input_df):
    prediction = bowler_model.predict(input_df[bowler_features])
    label = bowler_encoder.inverse_transform(prediction)[0]
    confidence = bowler_model.predict_proba(input_df[bowler_features]).max() * 100
    return label, confidence

# =========================================================
# INSIGHTS
# =========================================================

def generate_batter_insights(row):
    strengths = []
    weaknesses = []

    if row["strike_rate"] >= 140:
        strengths.append("Explosive strike rate")
    else:
        weaknesses.append("Strike rate can improve")

    if row["batting_average"] >= 35:
        strengths.append("Strong batting average")
    else:
        weaknesses.append("Needs better batting consistency")

    if row["aggression_score"] >= 70:
        strengths.append("High aggression and attacking intent")
    else:
        weaknesses.append("Can improve attacking intent")

    if row["consistency_score"] >= 70:
        strengths.append("Reliable consistency profile")
    else:
        weaknesses.append("Consistency needs improvement")

    if row["impact_score"] >= 70:
        strengths.append("Strong match impact")
    else:
        weaknesses.append("Needs higher match impact")

    if row["talent_score"] >= 80:
        recommendation = "Recommended as a high-priority batting prospect."
    elif row["talent_score"] >= 65:
        recommendation = "Recommended as a strong future-star batting candidate."
    elif row["talent_score"] >= 45:
        recommendation = "Recommended for monitored batting development."
    else:
        recommendation = "Needs focused improvement before selection."

    return strengths, weaknesses, recommendation


def generate_bowler_insights(row):
    strengths = []
    weaknesses = []

    if row["wickets"] >= 50:
        strengths.append("Proven wicket-taking ability")
    else:
        weaknesses.append("Needs more wicket-taking impact")

    if row["economy_rate"] <= 8:
        strengths.append("Strong economy control")
    else:
        weaknesses.append("Economy rate can improve")

    if row["dot_ball_percentage"] >= 35:
        strengths.append("Excellent dot-ball pressure")
    else:
        weaknesses.append("Needs better dot-ball control")

    if row["control_score"] >= 60:
        strengths.append("Reliable bowling control")
    else:
        weaknesses.append("Control score needs improvement")

    if row["impact_score"] >= 65:
        strengths.append("Strong bowling impact profile")
    else:
        weaknesses.append("Needs higher match impact")

    if row["bowler_talent_score"] >= 80:
        recommendation = "Recommended as an elite bowling prospect."
    elif row["bowler_talent_score"] >= 65:
        recommendation = "Recommended as a strike bowler with strong potential."
    elif row["bowler_talent_score"] >= 45:
        recommendation = "Recommended for bowling development and monitoring."
    else:
        recommendation = "Needs focused bowling improvement before selection."

    return strengths, weaknesses, recommendation


def show_batter_insights(player):
    row = player.iloc[0]
    strengths, weaknesses, recommendation = generate_batter_insights(row)

    st.markdown("## AI Scout Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Strengths")
        for item in strengths:
            st.success(item)

    with col2:
        st.markdown("### Weaknesses")
        for item in weaknesses:
            st.warning(item)

    st.markdown("### Scout Recommendation")
    st.info(recommendation)


def show_bowler_insights(player):
    row = player.iloc[0]
    strengths, weaknesses, recommendation = generate_bowler_insights(row)

    st.markdown("## AI Scout Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Strengths")
        for item in strengths:
            st.success(item)

    with col2:
        st.markdown("### Weaknesses")
        for item in weaknesses:
            st.warning(item)

    st.markdown("### Scout Recommendation")
    st.info(recommendation)

# =========================================================
# PDF REPORTS
# =========================================================

def create_batter_pdf(player, player_name):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    row = player.iloc[0]
    strengths, weaknesses, recommendation = generate_batter_insights(row)

    talent_level = row["talent_level"] if "talent_level" in player.columns else predict_batter(player)[0]

    pdf.setTitle(f"{player_name} Batter Scout Report")
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(50, 800, "AthletiQ AI Batter Scout Report")

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, 760, f"Player: {player_name}")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, 730, f"Talent Level: {talent_level}")
    pdf.drawString(50, 710, f"Batting Average: {round(row['batting_average'], 2)}")
    pdf.drawString(50, 690, f"Strike Rate: {round(row['strike_rate'], 2)}")
    pdf.drawString(50, 670, f"Aggression Score: {round(row['aggression_score'], 2)}")
    pdf.drawString(50, 650, f"Consistency Score: {round(row['consistency_score'], 2)}")
    pdf.drawString(50, 630, f"Impact Score: {round(row['impact_score'], 2)}")
    pdf.drawString(50, 610, f"Talent Score: {round(row['talent_score'], 2)}")

    y = 570
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Strengths")
    y -= 25
    pdf.setFont("Helvetica", 11)
    for item in strengths:
        pdf.drawString(70, y, f"- {item}")
        y -= 18

    y -= 10
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Weaknesses")
    y -= 25
    pdf.setFont("Helvetica", 11)
    for item in weaknesses:
        pdf.drawString(70, y, f"- {item}")
        y -= 18

    y -= 10
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Recommendation")
    y -= 25
    pdf.setFont("Helvetica", 11)
    pdf.drawString(70, y, recommendation[:95])

    pdf.save()
    buffer.seek(0)
    return buffer


def create_bowler_pdf(player, player_name):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    row = player.iloc[0]
    strengths, weaknesses, recommendation = generate_bowler_insights(row)

    talent_level = row["bowler_talent_level"] if "bowler_talent_level" in player.columns else predict_bowler(player)[0]

    pdf.setTitle(f"{player_name} Bowler Scout Report")
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(50, 800, "AthletiQ AI Bowler Scout Report")

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, 760, f"Player: {player_name}")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, 730, f"Talent Level: {talent_level}")
    pdf.drawString(50, 710, f"Wickets: {int(row['wickets'])}")
    pdf.drawString(50, 690, f"Economy Rate: {round(row['economy_rate'], 2)}")
    pdf.drawString(50, 670, f"Bowling Average: {round(row['bowling_average'], 2)}")
    pdf.drawString(50, 650, f"Bowling Strike Rate: {round(row['bowling_strike_rate'], 2)}")
    pdf.drawString(50, 630, f"Dot Ball Percentage: {round(row['dot_ball_percentage'], 2)}")
    pdf.drawString(50, 610, f"Impact Score: {round(row['impact_score'], 2)}")
    pdf.drawString(50, 590, f"Talent Score: {round(row['bowler_talent_score'], 2)}")

    y = 550
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Strengths")
    y -= 25
    pdf.setFont("Helvetica", 11)
    for item in strengths:
        pdf.drawString(70, y, f"- {item}")
        y -= 18

    y -= 10
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Weaknesses")
    y -= 25
    pdf.setFont("Helvetica", 11)
    for item in weaknesses:
        pdf.drawString(70, y, f"- {item}")
        y -= 18

    y -= 10
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Recommendation")
    y -= 25
    pdf.setFont("Helvetica", 11)
    pdf.drawString(70, y, recommendation[:95])

    pdf.save()
    buffer.seek(0)
    return buffer

# =========================================================
# PROFILES
# =========================================================

def show_batter_profile(player):
    player_name = player["batter"].values[0]

    total_runs = int(player["total_runs"].values[0])
    strike_rate = round(player["strike_rate"].values[0], 2)
    batting_average = round(player["batting_average"].values[0], 2)
    talent_score = round(player["talent_score"].values[0], 2)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric_card("Total Runs", total_runs)
    with col2:
        show_metric_card("Strike Rate", strike_rate)
    with col3:
        show_metric_card("Batting Average", batting_average)
    with col4:
        show_metric_card("Talent Score", talent_score)

    label, confidence = predict_batter(player)
    show_result_card(label, confidence)

    st.markdown("## Batting Intelligence Profile")
    st.markdown(f"**Talent Level:** {player['talent_level'].values[0]}")
    st.markdown(f"**Batting Average:** {batting_average}")
    st.markdown(f"**Strike Rate:** {strike_rate}")
    st.markdown(f"**Aggression Score:** {round(player['aggression_score'].values[0], 2)}")
    st.markdown(f"**Consistency Score:** {round(player['consistency_score'].values[0], 2)}")
    st.markdown(f"**Impact Score:** {round(player['impact_score'].values[0], 2)}")
    st.markdown(f"**Talent Score:** {talent_score}")

    show_batter_insights(player)

    pdf_file = create_batter_pdf(player, player_name)

    st.download_button(
        label="Download Batter Scout Report PDF",
        data=pdf_file,
        file_name=f"{player_name}_batter_report.pdf",
        mime="application/pdf"
    )


def show_bowler_profile(player):
    player_name = player["bowler"].values[0]

    wickets = int(player["wickets"].values[0])
    economy = round(player["economy_rate"].values[0], 2)
    bowling_average = round(player["bowling_average"].values[0], 2)
    bowling_sr = round(player["bowling_strike_rate"].values[0], 2)
    dot_ball_percentage = round(player["dot_ball_percentage"].values[0], 2)
    talent_score = round(player["bowler_talent_score"].values[0], 2)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric_card("Wickets", wickets)
    with col2:
        show_metric_card("Economy Rate", economy)
    with col3:
        show_metric_card("Bowling SR", bowling_sr)
    with col4:
        show_metric_card("Talent Score", talent_score)

    label, confidence = predict_bowler(player)
    show_result_card(label, confidence)

    st.markdown("## Bowling Intelligence Profile")
    st.markdown(f"**Talent Level:** {player['bowler_talent_level'].values[0]}")
    st.markdown(f"**Wickets:** {wickets}")
    st.markdown(f"**Economy Rate:** {economy}")
    st.markdown(f"**Bowling Average:** {bowling_average}")
    st.markdown(f"**Bowling Strike Rate:** {bowling_sr}")
    st.markdown(f"**Dot Ball Percentage:** {dot_ball_percentage}")
    st.markdown(f"**Impact Score:** {round(player['impact_score'].values[0], 2)}")
    st.markdown(f"**Talent Score:** {talent_score}")

    show_bowler_insights(player)

    pdf_file = create_bowler_pdf(player, player_name)

    st.download_button(
        label="Download Bowler Scout Report PDF",
        data=pdf_file,
        file_name=f"{player_name}_bowler_report.pdf",
        mime="application/pdf"
    )

# =========================================================
# COMPARISON
# =========================================================

def show_batter_comparison(player1, player2):
    p1 = player1["batter"].values[0]
    p2 = player2["batter"].values[0]

    data = pd.DataFrame({
        "Metric": ["Batting Average", "Strike Rate", "Aggression", "Consistency", "Impact", "Talent Score"],
        p1: [
            round(player1["batting_average"].values[0], 2),
            round(player1["strike_rate"].values[0], 2),
            round(player1["aggression_score"].values[0], 2),
            round(player1["consistency_score"].values[0], 2),
            round(player1["impact_score"].values[0], 2),
            round(player1["talent_score"].values[0], 2)
        ],
        p2: [
            round(player2["batting_average"].values[0], 2),
            round(player2["strike_rate"].values[0], 2),
            round(player2["aggression_score"].values[0], 2),
            round(player2["consistency_score"].values[0], 2),
            round(player2["impact_score"].values[0], 2),
            round(player2["talent_score"].values[0], 2)
        ]
    })

    st.markdown("## Batting Performance Comparison")
    st.bar_chart(data.set_index("Metric"))
    st.dataframe(data, use_container_width=True)


def show_bowler_comparison(player1, player2):
    p1 = player1["bowler"].values[0]
    p2 = player2["bowler"].values[0]

    data = pd.DataFrame({
        "Metric": ["Wickets", "Economy Score", "Control", "Dot Ball %", "Impact", "Talent Score"],
        p1: [
            round(player1["wickets"].values[0], 2),
            round(player1["economy_score"].values[0], 2),
            round(player1["control_score"].values[0], 2),
            round(player1["dot_ball_percentage"].values[0], 2),
            round(player1["impact_score"].values[0], 2),
            round(player1["bowler_talent_score"].values[0], 2)
        ],
        p2: [
            round(player2["wickets"].values[0], 2),
            round(player2["economy_score"].values[0], 2),
            round(player2["control_score"].values[0], 2),
            round(player2["dot_ball_percentage"].values[0], 2),
            round(player2["impact_score"].values[0], 2),
            round(player2["bowler_talent_score"].values[0], 2)
        ]
    })

    st.markdown("## Bowling Performance Comparison")
    st.bar_chart(data.set_index("Metric"))
    st.dataframe(data, use_container_width=True)

# =========================================================
# OPTIONS
# =========================================================

all_batters = batters_df["batter"].dropna().unique().tolist()
all_bowlers = bowlers_df["bowler"].dropna().unique().tolist()

display_names = [
    "Rohit Sharma",
    "Virat Kohli",
    "MS Dhoni",
    "Shubman Gill",
    "Abhishek Sharma",
    "Sachin Tendulkar",
    "Jasprit Bumrah",
    "Suryakumar Yadav",
    "Rashid Khan",
    "Mohammed Shami"
]

all_players = sorted(list(set(display_names + all_batters + all_bowlers)))

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("AthletiQ AI")

page = st.sidebar.radio(
    "Navigate",
    ["Home", "Player Search", "Scout Analysis", "Player Comparison"]
)

# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    render_html(
        '<div class="premium-hero">'
        '<div class="hero-content">'
        '<p class="eyebrow">CRICKET INTELLIGENCE PLATFORM</p>'
        '<h1>The Future of Cricket Scouting.</h1>'
        '<p class="hero-subtitle">'
        'AthletiQ AI transforms raw match performance into player intelligence, '
        'scouting insights, talent evaluation, and comparison reports.'
        '</p>'
        '<div class="hero-actions">'
        '<span>Explore Players</span>'
        '<span>AI Scout Reports</span>'
        '<span>Talent Intelligence</span>'
        '</div>'
        '</div>'
        '<div class="hero-visual">🏏</div>'
        '</div>'
    )

    render_html(
        '<div class="feature-section">'
        '<h2>Built for Talent Discovery</h2>'
        '<p class="section-subtitle">Analyze players like a modern cricket scout.</p>'
        '</div>'
    )

    col1, col2 = st.columns(2)

    with col1:
        render_html(
            '<div class="feature-card">'
            '<h3>Intelligent Player Search</h3>'
            '<p>Search and analyze IPL players with batter and bowler intelligence.</p>'
            '</div>'
        )

        render_html(
            '<div class="feature-card">'
            '<h3>Performance Comparison</h3>'
            '<p>Compare players side-by-side using role-specific scouting metrics.</p>'
            '</div>'
        )

    with col2:
        render_html(
            '<div class="feature-card">'
            '<h3>AI Scout Reports</h3>'
            '<p>Generate evaluations with strengths, weaknesses, recommendations, and PDFs.</p>'
            '</div>'
        )

        render_html(
            '<div class="feature-card">'
            '<h3>Role-Based Talent Projection</h3>'
            '<p>Evaluate batters and bowlers with separate cricket intelligence engines.</p>'
            '</div>'
        )

    render_html(
        '<div class="featured-section">'
        '<h2>Featured Player Intelligence</h2>'
        '<div class="player-grid">'
        '<div class="player-card"><h3>Virat Kohli</h3><p>Elite consistency profile</p></div>'
        '<div class="player-card"><h3>Rohit Sharma</h3><p>Explosive batting intelligence</p></div>'
        '<div class="player-card"><h3>Jasprit Bumrah</h3><p>World-class bowling impact</p></div>'
        '<div class="player-card"><h3>Suryakumar Yadav</h3><p>High-aggression scoring profile</p></div>'
        '</div>'
        '</div>'
    )

    render_html(
        '<div class="quote-section">'
        '<h2>“Every stat tells a story. AthletiQ AI helps scouts read it.”</h2>'
        '</div>'
    )

    st.markdown(
        """
        <div style='text-align:center;
                    margin-top:40px;
                    color:#777;
                    font-size:14px;'>
            AthletiQ AI • Developed by Vama Parikh
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# PLAYER SEARCH
# =========================================================

elif page == "Player Search":

    st.markdown("# Player Intelligence Search")

    selected_name = st.selectbox(
        "Search player",
        options=all_players,
        index=None,
        placeholder="Start typing player name..."
    )

    role_choice = st.radio(
        "Analyze as",
        ["Auto", "Batter", "Bowler"],
        horizontal=True
    )

    if selected_name:

        if role_choice == "Auto":
            role, result = auto_detect_player(selected_name)

            if role == "Batter":
                st.success(f"{result['batter'].values[0]} auto-detected as Batter")
                show_batter_profile(result)

            elif role == "Bowler":
                st.success(f"{result['bowler'].values[0]} auto-detected as Bowler")
                show_bowler_profile(result)

            else:
                st.warning("Player not found.")

        elif role_choice == "Batter":
            result = get_batter_data(selected_name)

            if result.empty:
                st.warning("This player was not found in the batter database.")
            else:
                result = result.iloc[[0]]
                st.success(f"{result['batter'].values[0]} analyzed as Batter")
                show_batter_profile(result)

        elif role_choice == "Bowler":
            result = get_bowler_data(selected_name)

            if result.empty:
                st.warning("This player was not found in the bowler database.")
            else:
                result = result.iloc[[0]]
                st.success(f"{result['bowler'].values[0]} analyzed as Bowler")
                show_bowler_profile(result)

# =========================================================
# SCOUT ANALYSIS
# =========================================================

elif page == "Scout Analysis":

    st.markdown("# Custom Scout Analysis")

    custom_player_name = st.text_input(
        "Enter Custom Player Name",
        placeholder="Example: New Player"
    )

    analysis_type = st.radio(
        "Choose analysis type",
        ["Batter", "Bowler"],
        horizontal=True
    )

    if analysis_type == "Batter":

        col1, col2 = st.columns(2)

        with col1:
            batting_average = st.slider("Batting Average", 0.0, 100.0, 45.0)
            strike_rate = st.slider("Strike Rate", 50.0, 250.0, 135.0)
            boundary_percentage = st.slider("Boundary Percentage", 0.0, 100.0, 30.0)
            aggression_score = st.slider("Aggression Score", 0.0, 100.0, 65.0)

        with col2:
            consistency_score = st.slider("Consistency Score", 0.0, 100.0, 70.0)
            experience_score = st.slider("Experience Score", 0.0, 100.0, 60.0)
            impact_score = st.slider("Impact Score", 0.0, 100.0, 75.0)
            talent_score = st.slider("Talent Score", 0.0, 100.0, 80.0)

        input_data = pd.DataFrame({
            "batting_average": [batting_average],
            "strike_rate": [strike_rate],
            "boundary_percentage": [boundary_percentage],
            "aggression_score": [aggression_score],
            "consistency_score": [consistency_score],
            "experience_score": [experience_score],
            "impact_score": [impact_score],
            "talent_score": [talent_score]
        })

        if st.button("Analyze Batter Talent"):
            label, confidence = predict_batter(input_data)
            show_result_card(label, confidence)

            input_data["talent_level"] = label
            show_batter_insights(input_data)

            report_name = custom_player_name if custom_player_name else "Custom Batter"
            pdf_file = create_batter_pdf(input_data, report_name)

            st.download_button(
                label="Download Batter Scout Report PDF",
                data=pdf_file,
                file_name=f"{report_name}_batter_report.pdf",
                mime="application/pdf"
            )

    else:

        col1, col2 = st.columns(2)

        with col1:
            economy_rate = st.slider("Economy Rate", 0.0, 15.0, 7.5)
            bowling_average = st.slider("Bowling Average", 0.0, 80.0, 28.0)
            bowling_strike_rate = st.slider("Bowling Strike Rate", 0.0, 60.0, 22.0)
            dot_ball_percentage = st.slider("Dot Ball Percentage", 0.0, 100.0, 38.0)
            wickets = st.slider("Wickets", 0, 250, 50)

        with col2:
            wicket_taking_score = st.slider("Wicket Taking Score", 0.0, 100.0, 60.0)
            economy_score = st.slider("Economy Score", 0.0, 100.0, 70.0)
            control_score = st.slider("Control Score", 0.0, 100.0, 65.0)
            experience_score = st.slider("Experience Score", 0.0, 100.0, 60.0)
            impact_score = st.slider("Impact Score", 0.0, 100.0, 70.0)
            bowler_talent_score = st.slider("Bowler Talent Score", 0.0, 100.0, 75.0)

        input_data = pd.DataFrame({
            "economy_rate": [economy_rate],
            "bowling_average": [bowling_average],
            "bowling_strike_rate": [bowling_strike_rate],
            "dot_ball_percentage": [dot_ball_percentage],
            "wickets": [wickets],
            "wicket_taking_score": [wicket_taking_score],
            "economy_score": [economy_score],
            "control_score": [control_score],
            "experience_score": [experience_score],
            "impact_score": [impact_score],
            "bowler_talent_score": [bowler_talent_score]
        })

        if st.button("Analyze Bowler Talent"):
            label, confidence = predict_bowler(input_data)
            show_result_card(label, confidence)

            input_data["bowler_talent_level"] = label
            show_bowler_insights(input_data)

            report_name = custom_player_name if custom_player_name else "Custom Bowler"
            pdf_file = create_bowler_pdf(input_data, report_name)

            st.download_button(
                label="Download Bowler Scout Report PDF",
                data=pdf_file,
                file_name=f"{report_name}_bowler_report.pdf",
                mime="application/pdf"
            )

# =========================================================
# PLAYER COMPARISON
# =========================================================

elif page == "Player Comparison":

    st.markdown("# Player Comparison")

    comparison_type = st.radio(
        "Comparison Type",
        ["Batters", "Bowlers"],
        horizontal=True
    )

    if comparison_type == "Batters":

        col1, col2 = st.columns(2)

        with col1:
            player1_name = st.selectbox(
                "Select Batter 1",
                options=all_players,
                index=None,
                placeholder="Choose first batter",
                key="batter1"
            )

        with col2:
            player2_name = st.selectbox(
                "Select Batter 2",
                options=all_players,
                index=None,
                placeholder="Choose second batter",
                key="batter2"
            )

        if player1_name and player2_name:
            player1 = get_batter_data(player1_name)
            player2 = get_batter_data(player2_name)

            if player1.empty or player2.empty:
                st.warning("One of the selected players was not found in batter data.")
            else:
                player1 = player1.iloc[[0]]
                player2 = player2.iloc[[0]]

                show_batter_comparison(player1, player2)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader(player1["batter"].values[0])
                    show_batter_profile(player1)

                with col2:
                    st.subheader(player2["batter"].values[0])
                    show_batter_profile(player2)

    else:

        col1, col2 = st.columns(2)

        with col1:
            player1_name = st.selectbox(
                "Select Bowler 1",
                options=all_players,
                index=None,
                placeholder="Choose first bowler",
                key="bowler1"
            )

        with col2:
            player2_name = st.selectbox(
                "Select Bowler 2",
                options=all_players,
                index=None,
                placeholder="Choose second bowler",
                key="bowler2"
            )

        if player1_name and player2_name:
            player1 = get_bowler_data(player1_name)
            player2 = get_bowler_data(player2_name)

            if player1.empty or player2.empty:
                st.warning("One of the selected players was not found in bowler data.")
            else:
                player1 = player1.iloc[[0]]
                player2 = player2.iloc[[0]]

                show_bowler_comparison(player1, player2)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader(player1["bowler"].values[0])
                    show_bowler_profile(player1)

                with col2:
                    st.subheader(player2["bowler"].values[0])
                    show_bowler_profile(player2)