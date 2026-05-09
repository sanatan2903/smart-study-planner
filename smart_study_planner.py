import streamlit as st
import pandas as pd
from datetime import datetime, timedelta, date
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import numpy as np
import os
import re
import random

# --- FEATURE 4: PDF Export ---
try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ── STATIC LOGIN CREDENTIALS (change these for your project) ──
LOGIN_EMAIL    = "admin@gmail.com"
LOGIN_PASSWORD = "1234"

STOPWORDS = set([
    "the", "is", "in", "at", "to", "and", "a", "of", "on", "for", "with",
    "that", "this", "as", "it", "by", "from", "an", "be", "are", "or", "was"
])

# --- FEATURE 3 (original): Motivational Quotes ---
MOTIVATIONAL_QUOTES = [
    "🔥 Push yourself, because no one else is going to do it for you.",
    "💡 Don't watch the clock; do what it does. Keep going.",
    "📚 The secret of getting ahead is getting started.",
    "🎯 Success is the sum of small efforts, repeated day in and day out.",
    "⚡ You don't have to be great to start, but you have to start to be great.",
    "🚀 Believe you can and you're halfway there.",
    "🏆 It always seems impossible until it's done.",
    "🌟 Study hard, for the well is deep and our brains are shallow.",
    "💪 The harder you work for something, the greater you'll feel when you achieve it.",
    "🎓 Education is the most powerful weapon which you can use to change the world.",
]

# --- Configuration ---
DATABASE_FILE = 'tasks.csv'
PROCRASTINATION_KEYWORDS = ["start", "research", "plan", "think about", "figure out", "conceptualize"]

ALL_EFFORTS = ['Low', 'Medium', 'High']
ALL_TYPES = ['Reading', 'Assignment', 'Revision', 'Project', 'Other']
ALL_USER_PRIORITIES = ['Low', 'Medium', 'High']
ALL_AI_PRIORITIES = ['Low', 'Medium', 'High']

# --- NEW FEATURE 3: Dark Mode CSS ---
DARK_MODE_CSS = """
<style>
    .stApp {
        background-color: #1e1e2e;
        color: #cdd6f4;
    }
    .stSidebar {
        background-color: #181825;
    }
    .stDataFrame, .stTable {
        background-color: #313244;
    }
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stDateInput > div > div > input {
        background-color: #313244;
        color: #cdd6f4;
        border-color: #45475a;
    }
    .stButton > button {
        background-color: #89b4fa;
        color: #1e1e2e;
        border: none;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #74c7ec;
    }
    h1, h2, h3, h4, h5, h6, p, label {
        color: #cdd6f4 !important;
    }
    .stMetric {
        background-color: #313244;
        border-radius: 8px;
        padding: 10px;
    }
    .stAlert {
        background-color: #313244;
    }
    div[data-testid="stExpander"] {
        background-color: #313244;
        border-color: #45475a;
    }
</style>
"""

LIGHT_MODE_CSS = """
<style>
    .stApp { background-color: #ffffff; color: #000000; }
</style>
"""

# ─── Helper Functions ────────────────────────────────────────────────────────

def load_tasks():
    if os.path.exists(DATABASE_FILE):
        try:
            df = pd.read_csv(DATABASE_FILE)
            df['Due Date'] = pd.to_datetime(df['Due Date']).dt.date
            if 'Actual_AI_Priority' not in df.columns:
                df['Actual_AI_Priority'] = None
            if 'Actual_Effort_Rating' not in df.columns:
                df['Actual_Effort_Rating'] = None
            return df
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=[
                'Task Name', 'Course', 'Due Date', 'Effort', 'Type',
                'User Priority', 'AI Priority', 'Status', 'Keywords',
                'Days Until Due', 'Actual_AI_Priority', 'Actual_Effort_Rating'
            ])
    return pd.DataFrame(columns=[
        'Task Name', 'Course', 'Due Date', 'Effort', 'Type',
        'User Priority', 'AI Priority', 'Status', 'Keywords',
        'Days Until Due', 'Actual_AI_Priority', 'Actual_Effort_Rating'
    ])


def save_tasks(df):
    df.to_csv(DATABASE_FILE, index=False)


def calculate_days_until_due(due_date):
    if isinstance(due_date, pd.Timestamp):
        due_date = due_date.to_pydatetime()
    elif isinstance(due_date, date):
        due_date = datetime.combine(due_date, datetime.min.time())
    delta = due_date - datetime.now()
    return max(0, delta.days)


def extract_keywords(text):
    words = re.findall(r'\b[a-z]{2,}\b', text.lower())
    return ", ".join([w for w in words if w.isalnum() and w not in STOPWORDS])


def check_for_procrastination(task_name):
    task_name_lower = task_name.lower()
    for keyword in PROCRASTINATION_KEYWORDS:
        if re.search(r'\b' + re.escape(keyword) + r'\b', task_name_lower):
            return True
    return False


def train_priority_model(df_tasks):
    df_trainable = df_tasks.dropna(subset=['Actual_AI_Priority', 'Actual_Effort_Rating']).copy()
    if len(df_trainable) < 5:
        st.sidebar.info("AI model learning: Mark more tasks complete for smarter prioritization! 🧠")
        return None, None, None, None, None

    le_effort       = LabelEncoder().fit(ALL_EFFORTS)
    le_type         = LabelEncoder().fit(ALL_TYPES)
    le_user_priority = LabelEncoder().fit(ALL_USER_PRIORITIES)
    le_ai_priority  = LabelEncoder().fit(ALL_AI_PRIORITIES)

    df_encoded = df_trainable.copy()
    df_encoded['Effort_encoded']        = df_encoded['Effort'].apply(lambda x: le_effort.transform([x])[0] if x in le_effort.classes_ else -1)
    df_encoded['Type_encoded']          = df_encoded['Type'].apply(lambda x: le_type.transform([x])[0] if x in le_type.classes_ else -1)
    df_encoded['User_Priority_encoded'] = df_encoded['User Priority'].apply(lambda x: le_user_priority.transform([x])[0] if x in le_user_priority.classes_ else -1)

    df_encoded = df_encoded[(df_encoded['Effort_encoded'] != -1) &
                            (df_encoded['Type_encoded'] != -1) &
                            (df_encoded['User_Priority_encoded'] != -1)]

    if df_encoded.empty or len(df_encoded) < 2:
        return None, None, None, None, None

    X = df_encoded[['Days Until Due', 'Effort_encoded', 'Type_encoded', 'User_Priority_encoded']]
    y = df_encoded['Actual_AI_Priority']
    X = X.replace([pd.NA, pd.NaT, np.inf, -np.inf], np.nan).fillna(X.mean(numeric_only=True))
    y = y.fillna(y.mode()[0])

    try:
        y_encoded = le_ai_priority.transform(y)
    except ValueError:
        return None, None, None, None, None

    if len(np.unique(y_encoded)) < 2:
        return None, None, None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model, le_ai_priority, le_effort, le_type, le_user_priority


def predict_priority(model, task_data, le_ai_priority, le_effort, le_type, le_user_priority):
    if model is None:
        return "N/A"
    df_single = pd.DataFrame([task_data])
    try:
        df_single['Effort_encoded']        = df_single['Effort'].apply(lambda x: le_effort.transform([x])[0] if x in le_effort.classes_ else -1)
        df_single['Type_encoded']          = df_single['Type'].apply(lambda x: le_type.transform([x])[0] if x in le_type.classes_ else -1)
        df_single['User_Priority_encoded'] = df_single['User Priority'].apply(lambda x: le_user_priority.transform([x])[0] if x in le_user_priority.classes_ else -1)
    except Exception:
        return "N/A"
    if any(df_single[['Effort_encoded', 'Type_encoded', 'User_Priority_encoded']].iloc[0] == -1):
        return "N/A"
    X_predict = df_single[['Days Until Due', 'Effort_encoded', 'Type_encoded', 'User_Priority_encoded']].fillna(0)
    return le_ai_priority.inverse_transform(model.predict(X_predict))[0]


def export_to_pdf(df):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Smart Study Planner - Task Report", ln=True, align='C')
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 8, f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}", ln=True, align='C')
    pdf.ln(5)

    pdf.set_fill_color(66, 133, 244)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", 'B', 9)
    col_widths = [50, 30, 25, 20, 25, 20, 20]
    headers = ['Task Name', 'Course', 'Due Date', 'Effort', 'Type', 'Priority', 'Status']
    for i, h in enumerate(headers):
        pdf.cell(col_widths[i], 8, h, border=1, fill=True)
    pdf.ln()

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", size=8)
    display_cols = ['Task Name', 'Course', 'Due Date', 'Effort', 'Type', 'AI Priority', 'Status']
    for _, row in df.iterrows():
        if row.get('AI Priority') == 'High':
            pdf.set_fill_color(255, 224, 178)
        elif row.get('AI Priority') == 'Medium':
            pdf.set_fill_color(255, 243, 224)
        else:
            pdf.set_fill_color(255, 255, 255)
        for i, col in enumerate(display_cols):
            pdf.cell(col_widths[i], 7, str(row.get(col, ''))[:25], border=1, fill=True)
        pdf.ln()

    pdf.ln(10)
    pdf.set_font("Arial", 'I', 9)
    pdf.cell(0, 8, "Built with Smart Study Planner", ln=True, align='C')
    return pdf.output(dest='S').encode('latin-1')


def get_deadline_reminders(df):
    reminders = []
    today = date.today()
    for _, row in df[df['Status'] == 'Pending'].iterrows():
        due = row['Due Date']
        if isinstance(due, str):
            due = datetime.strptime(due, '%Y-%m-%d').date()
        days_left = (due - today).days
        if days_left < 0:
            reminders.append(('overdue', row['Task Name'], row['Course'], abs(days_left)))
        elif days_left == 0:
            reminders.append(('today', row['Task Name'], row['Course'], 0))
        elif days_left <= 3:
            reminders.append(('soon', row['Task Name'], row['Course'], days_left))
    return reminders


def priority_colour(val):
    if val == 'High':
        return 'background-color: #ffcdd2; color: #b71c1c; font-weight: bold'
    elif val == 'Medium':
        return 'background-color: #fff9c4; color: #f57f17; font-weight: bold'
    elif val == 'Low':
        return 'background-color: #c8e6c9; color: #1b5e20; font-weight: bold'
    return ''


# ═══════════════════════════════════════════════════════════
#  STREAMLIT APP
# ═══════════════════════════════════════════════════════════

st.set_page_config(page_title="Smart Study Planner", layout="wide", initial_sidebar_state="expanded")

# Global button styling — edit=blue, delete=red
st.markdown("""
<style>
/* Target all small buttons in table rows */
div[data-testid="column"] button[kind="secondary"] {
    padding: 2px 10px;
    border-radius: 8px;
    font-size: 15px;
    min-height: 32px;
    width: 100%;
}
/* Edit buttons — blue */
div[data-testid="column"]:nth-last-child(2) button {
    background-color: #e3f2fd !important;
    color: #1565c0 !important;
    border: 1px solid #90caf9 !important;
}
div[data-testid="column"]:nth-last-child(2) button:hover {
    background-color: #1565c0 !important;
    color: white !important;
}
/* Delete buttons — red */
div[data-testid="column"]:nth-last-child(1) button {
    background-color: #ffebee !important;
    color: #c62828 !important;
    border: 1px solid #ef9a9a !important;
}
div[data-testid="column"]:nth-last-child(1) button:hover {
    background-color: #c62828 !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  LOGIN GATE — nothing renders below until logged in
# ═══════════════════════════════════════════════════════════

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

def show_login_page():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown("""
            <div style="
                background: #f0f4ff;
                border-radius: 16px;
                padding: 40px 36px;
                box-shadow: 0 4px 24px rgba(0,0,0,0.10);
                margin-top: 60px;
            ">
            <h2 style="text-align:center; color:#1a73e8;">📚 Smart Study Planner</h2>
            <p style="text-align:center; color:#666; margin-bottom:24px;">Please login to continue</p>
            </div>
        """, unsafe_allow_html=True)

        with st.form("login_form"):
            email     = st.text_input("📧 Email", placeholder="admin@gmail.com")
            password  = st.text_input("🔑 Password", type="password", placeholder="Enter password")
            login_btn = st.form_submit_button("Login →", use_container_width=True)

            if login_btn:
                if email == LOGIN_EMAIL and password == LOGIN_PASSWORD:
                    st.session_state.logged_in = True
                    st.success("✅ Login successful! Redirecting...")
                    st.rerun()
                elif email == "" or password == "":
                    st.error("⚠️ Please enter both email and password.")
                else:
                    st.error("❌ Invalid email or password. Try again.")

        st.markdown("""
            <p style="text-align:center; color:#aaa; font-size:12px; margin-top:8px;">
            Demo credentials: admin@gmail.com / 1234
            </p>
        """, unsafe_allow_html=True)

if not st.session_state.logged_in:
    show_login_page()
    st.stop()  # blocks ALL code below from running until logged in

# ── NEW FEATURE 3: Dark Mode Toggle ─────────────────────────
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False

# Apply CSS based on mode
if st.session_state.dark_mode:
    st.markdown(DARK_MODE_CSS, unsafe_allow_html=True)

# Dark mode button top-right
col_title, col_dark, col_logout = st.columns([8, 1, 1])
with col_title:
    st.title("📚 Smart Study Planner & Procrastination Nudge")
    st.markdown("Your AI-powered assistant to manage tasks and stay on track!")
with col_dark:
    st.markdown("<br>", unsafe_allow_html=True)
    dark_label = "☀️ Light" if st.session_state.dark_mode else "🌙 Dark"
    if st.button(dark_label):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()
with col_logout:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚪 Logout"):
        st.session_state.logged_in = False
        st.rerun()

# Motivational Quote
quote_of_day = random.choice(MOTIVATIONAL_QUOTES)
st.info(f"**Quote of the Day:** {quote_of_day}")

# Load tasks
with st.spinner('Loading your tasks...'):
    df_tasks = load_tasks()

# Deadline Reminders
if not df_tasks.empty:
    reminders = get_deadline_reminders(df_tasks)
    if reminders:
        st.markdown("### ⏰ Deadline Reminders")
        for rtype, task, course, days in reminders:
            if rtype == 'overdue':
                st.error(f"🚨 **OVERDUE** — *{task}* ({course}) was due **{days} day(s) ago!**")
            elif rtype == 'today':
                st.warning(f"⚠️ **DUE TODAY** — *{task}* ({course}) is due **today!**")
            elif rtype == 'soon':
                st.warning(f"📅 **Coming Soon** — *{task}* ({course}) is due in **{days} day(s)**")
        st.markdown("---")

# ── Sidebar: Add Task ────────────────────────────────────────
with st.sidebar:
    st.header("✨ Add New Study Task")
    with st.expander("Click to add a task!", expanded=False):
        with st.form("task_form"):
            task_name    = st.text_input("Task Name")
            course       = st.text_input("Course/Subject")
            due_date     = st.date_input("Due Date", min_value=datetime.now().date())
            effort       = st.selectbox("Estimated Effort", ALL_EFFORTS)
            task_type    = st.selectbox("Task Type", ALL_TYPES)
            user_priority = st.selectbox("Your Priority", ALL_USER_PRIORITIES)
            submitted    = st.form_submit_button("Add Task")

            if submitted:
                if task_name and course and due_date:
                    new_task = {
                        'Task Name': task_name, 'Course': course,
                        'Due Date': due_date, 'Effort': effort,
                        'Type': task_type, 'User Priority': user_priority,
                        'AI Priority': user_priority, 'Status': 'Pending',
                        'Keywords': extract_keywords(task_name),
                        'Days Until Due': calculate_days_until_due(due_date),
                        'Actual_AI_Priority': None, 'Actual_Effort_Rating': None
                    }
                    if check_for_procrastination(task_name):
                        st.warning("⚠️ Procrastination alert! Break this into smaller steps.")
                    df_tasks = pd.concat([df_tasks, pd.DataFrame([new_task])], ignore_index=True)
                    save_tasks(df_tasks)
                    st.success("Task added! 🎉")
                    st.rerun()
                else:
                    st.error("Please fill in all details!")

# ── Main Content ─────────────────────────────────────────────
st.subheader("📋 My Study Tasks")

if df_tasks.empty:
    st.info("No tasks yet. Add one from the sidebar! 🚀")
else:
    # AI Model
    model, le_ai_priority, le_effort, le_type, le_user_priority = None, None, None, None, None
    with st.spinner('AI learning...'):
        if len(df_tasks.dropna(subset=['Actual_AI_Priority', 'Actual_Effort_Rating'])) >= 5:
            model, le_ai_priority, le_effort, le_type, le_user_priority = train_priority_model(df_tasks)
        elif len(df_tasks) >= 5:
            st.info("💡 Mark 5+ tasks complete with feedback to activate AI prioritization!")

    if model:
        df_copy = df_tasks.copy()
        for idx, row in df_copy.iterrows():
            if row['Status'] == 'Pending':
                predicted = predict_priority(model, {
                    'Days Until Due': row['Days Until Due'],
                    'Effort': row['Effort'], 'Type': row['Type'],
                    'User Priority': row['User Priority']
                }, le_ai_priority, le_effort, le_type, le_user_priority)
                df_copy.loc[idx, 'AI Priority'] = predicted
        df_tasks = df_copy
        save_tasks(df_tasks)

    # Sort
    priority_order = {'High': 2, 'Medium': 1, 'Low': 0, 'N/A': -1}
    df_tasks['AI Priority Value'] = df_tasks['AI Priority'].map(priority_order)
    df_tasks_sorted = df_tasks.sort_values(
        by=['Status', 'AI Priority Value', 'Due Date'],
        ascending=[True, False, True]
    ).drop(columns=['AI Priority Value'])

    # ── NEW FEATURE 2: Search & Filter ──────────────────────
    st.markdown("### 🔍 Search & Filter")
    f1, f2, f3, f4 = st.columns(4)

    with f1:
        search_query = st.text_input("🔎 Search task name", placeholder="e.g. Chapter 5")
    with f2:
        all_courses = ['All'] + sorted(df_tasks['Course'].dropna().unique().tolist())
        filter_course = st.selectbox("📘 Course", all_courses)
    with f3:
        filter_status = st.selectbox("📌 Status", ['All', 'Pending', 'Working', 'Completed'])
    with f4:
        filter_priority = st.selectbox("🎯 Priority", ['All', 'High', 'Medium', 'Low'])

    df_display = df_tasks_sorted.copy()

    if search_query:
        df_display = df_display[df_display['Task Name'].str.contains(search_query, case=False, na=False)]
    if filter_course != 'All':
        df_display = df_display[df_display['Course'] == filter_course]
    if filter_status != 'All':
        df_display = df_display[df_display['Status'] == filter_status]
    if filter_priority != 'All':
        df_display = df_display[df_display['AI Priority'] == filter_priority]

    st.caption(f"Showing **{len(df_display)}** of **{len(df_tasks)}** tasks")

    # ── Inline Table with Edit / Delete buttons ──────────────
    ALL_STATUSES = ['Pending', 'Working', 'Completed']

    # HTML badge helpers — clean colour only, no dot icons
    def priority_badge(val):
        colours = {
            'High':   ('#ffcdd2', '#c62828'),
            'Medium': ('#fff9c4', '#f57f17'),
            'Low':    ('#c8e6c9', '#2e7d32'),
            'N/A':    ('#eeeeee', '#757575'),
        }
        bg, fg = colours.get(val, ('#eeeeee', '#757575'))
        return (f'<span style="background:{bg};color:{fg};padding:4px 12px;'
                f'border-radius:12px;font-weight:bold;font-size:13px;'
                f'display:inline-block">{val}</span>')

    def status_badge(val):
        colours = {
            'Pending':   ('#fff3e0', '#e65100'),
            'Working':   ('#e3f2fd', '#1565c0'),
            'Completed': ('#e8f5e9', '#2e7d32'),
        }
        bg, fg = colours.get(val, ('#eeeeee', '#757575'))
        return (f'<span style="background:{bg};color:{fg};padding:4px 12px;'
                f'border-radius:12px;font-weight:bold;font-size:13px;'
                f'display:inline-block">{val}</span>')

    # Session state to track which row is being edited
    if 'editing_idx' not in st.session_state:
        st.session_state.editing_idx = None

    # Table header
    h0, h1, h2, h3, h4, h5, h6, h7, h8, h9 = st.columns([3, 2, 1.5, 1.2, 1.5, 1.5, 1.5, 1.8, 0.7, 0.7])
    for col, label in zip([h0,h1,h2,h3,h4,h5,h6,h7,h8,h9],
                          ["Task Name","Course","Due Date","Effort","Type","Priority","AI Priority","Status","✏️","🗑️"]):
        col.markdown(f"<span style='font-weight:700;font-size:13px;color:#555'>{label}</span>",
                     unsafe_allow_html=True)
    st.markdown("<hr style='margin:4px 0 8px 0; border-color:#ddd'>", unsafe_allow_html=True)

    for row_num, (_, row) in enumerate(df_display.iterrows()):
        real_idx_list = df_tasks[df_tasks['Task Name'] == row['Task Name']].index
        if len(real_idx_list) == 0:
            continue
        real_idx   = real_idx_list[0]
        unique_key = f"{row_num}_{real_idx}"

        is_completed = row['Status'] == 'Completed'
        is_editing   = st.session_state.editing_idx == real_idx

        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = st.columns([3, 2, 1.5, 1.2, 1.5, 1.5, 1.5, 1.8, 0.7, 0.7])

        # Task name — strikethrough if completed
        name_html = (f'<span style="text-decoration:line-through;color:#aaa">{row["Task Name"]}</span>'
                     if is_completed else f'<span style="font-weight:500">{row["Task Name"]}</span>')
        c0.markdown(name_html, unsafe_allow_html=True)
        c1.markdown(f'<span style="font-size:13px">{row["Course"]}</span>', unsafe_allow_html=True)
        c2.markdown(f'<span style="font-size:13px">{row["Due Date"]}</span>', unsafe_allow_html=True)
        c3.markdown(f'<span style="font-size:13px">{row["Effort"]}</span>',  unsafe_allow_html=True)
        c4.markdown(f'<span style="font-size:13px">{row["Type"]}</span>',    unsafe_allow_html=True)
        c5.markdown(priority_badge(str(row['User Priority'])), unsafe_allow_html=True)
        c6.markdown(priority_badge(str(row['AI Priority'])),   unsafe_allow_html=True)
        c7.markdown(status_badge(str(row['Status'])),          unsafe_allow_html=True)

        # ✏️ Edit button — blue pencil, hidden for Completed
        if not is_completed:
            if c8.button("✏", key=f"edit_btn_{unique_key}", help="Edit this task"):
                st.session_state.editing_idx = real_idx if not is_editing else None
                st.rerun()
        else:
            c8.markdown('<span style="color:#ccc;font-size:16px;padding-left:8px">—</span>',
                        unsafe_allow_html=True)

        # 🗑 Delete button — red trash
        if c9.button("🗑", key=f"del_btn_{unique_key}", help="Delete this task"):
            df_tasks = df_tasks.drop(index=real_idx).reset_index(drop=True)
            save_tasks(df_tasks)
            if st.session_state.editing_idx == real_idx:
                st.session_state.editing_idx = None
            st.rerun()

        st.markdown("<hr style='margin:2px 0;border-color:#f0f0f0'>", unsafe_allow_html=True)

        # ── Inline Edit Form ──────────────────────────────────
        if is_editing:
            with st.container():
                st.markdown("---")
                st.markdown(f"##### ✏️ Editing: *{row['Task Name']}*")
                ef1, ef2, ef3 = st.columns(3)
                with ef1:
                    new_name     = st.text_input("Task Name", value=row['Task Name'],   key=f"en_{unique_key}")
                    new_course   = st.text_input("Course",    value=row['Course'],       key=f"ec_{unique_key}")
                    new_due_date = st.date_input(
                        "Due Date",
                        value=row['Due Date'] if isinstance(row['Due Date'], date) else datetime.now().date(),
                        key=f"ed_{unique_key}"
                    )
                with ef2:
                    new_effort   = st.selectbox("Effort", ALL_EFFORTS,
                        index=ALL_EFFORTS.index(row['Effort']) if row['Effort'] in ALL_EFFORTS else 0,
                        key=f"ee_{unique_key}")
                    new_type     = st.selectbox("Type", ALL_TYPES,
                        index=ALL_TYPES.index(row['Type']) if row['Type'] in ALL_TYPES else 0,
                        key=f"et_{unique_key}")
                    new_priority = st.selectbox("Your Priority", ALL_USER_PRIORITIES,
                        index=ALL_USER_PRIORITIES.index(row['User Priority']) if row['User Priority'] in ALL_USER_PRIORITIES else 0,
                        key=f"ep_{unique_key}")
                with ef3:
                    st.markdown("**Status**")
                    current_status = row['Status'] if row['Status'] in ALL_STATUSES else 'Pending'
                    new_status = st.radio(
                        "Update Status",
                        ALL_STATUSES,
                        index=ALL_STATUSES.index(current_status),
                        key=f"es_{unique_key}",
                        label_visibility="collapsed"
                    )

                scol1, scol2 = st.columns([1, 5])
                with scol1:
                    if st.button("💾 Save", key=f"save_{unique_key}"):
                        if new_name and new_course:
                            df_tasks.loc[real_idx, 'Task Name']      = new_name
                            df_tasks.loc[real_idx, 'Course']         = new_course
                            df_tasks.loc[real_idx, 'Due Date']       = new_due_date
                            df_tasks.loc[real_idx, 'Effort']         = new_effort
                            df_tasks.loc[real_idx, 'Type']           = new_type
                            df_tasks.loc[real_idx, 'User Priority']  = new_priority
                            df_tasks.loc[real_idx, 'Status']         = new_status
                            df_tasks.loc[real_idx, 'Days Until Due'] = calculate_days_until_due(new_due_date)
                            df_tasks.loc[real_idx, 'Keywords']       = extract_keywords(new_name)
                            save_tasks(df_tasks)
                            st.session_state.editing_idx = None
                            st.success(f"✅ '{new_name}' updated!")
                            st.rerun()
                        else:
                            st.error("Task Name and Course cannot be empty.")
                with scol2:
                    if st.button("❌ Cancel", key=f"cancel_{unique_key}"):
                        st.session_state.editing_idx = None
                        st.rerun()

                st.markdown("---")

    # ── Progress Bar (Overall) ───────────────────────────────
    st.markdown("### 📊 Overall Progress")
    total_tasks     = len(df_tasks)
    completed_tasks = len(df_tasks[df_tasks['Status'] == 'Completed'])
    pending_tasks   = total_tasks - completed_tasks
    progress_pct    = completed_tasks / total_tasks if total_tasks > 0 else 0

    cp1, cp2, cp3 = st.columns(3)
    cp1.metric("📝 Total", total_tasks)
    cp2.metric("✅ Completed", completed_tasks)
    cp3.metric("⏳ Pending", pending_tasks)

    st.progress(progress_pct)
    st.caption(f"Completed **{completed_tasks}/{total_tasks}** tasks ({progress_pct*100:.0f}%)")

    if progress_pct == 1.0:
        st.balloons()
        st.success("🎉 All tasks completed!")
    elif progress_pct >= 0.7:
        st.success("🔥 Almost there!")
    elif progress_pct >= 0.4:
        st.warning("💪 Keep going!")
    else:
        st.info("🚀 Just getting started — you've got this!")

    # ── NEW FEATURE 5: Course-wise Progress ─────────────────
    st.markdown("### 📈 Course-wise Progress")

    courses = df_tasks['Course'].dropna().unique()
    if len(courses) > 0:
        num_cols = min(3, len(courses))
        course_cols = st.columns(num_cols)

        for i, course_name in enumerate(sorted(courses)):
            course_df        = df_tasks[df_tasks['Course'] == course_name]
            course_total     = len(course_df)
            course_completed = len(course_df[course_df['Status'] == 'Completed'])
            course_pct       = course_completed / course_total if course_total > 0 else 0

            with course_cols[i % num_cols]:
                st.markdown(f"**📘 {course_name}**")
                st.progress(course_pct)
                st.caption(f"{course_completed}/{course_total} done ({course_pct*100:.0f}%)")

                # Colour indicator
                if course_pct == 1.0:
                    st.success("✅ Complete!")
                elif course_pct >= 0.5:
                    st.warning("⏳ In Progress")
                else:
                    st.error("🔴 Needs Attention")
    else:
        st.info("Add tasks with different courses to see course-wise progress.")

    # PDF Export
    st.markdown("### 📄 Export Tasks")
    if PDF_AVAILABLE:
        if st.button("📥 Download Task Report as PDF"):
            with st.spinner("Generating PDF..."):
                pdf_bytes = export_to_pdf(df_tasks_sorted)
                st.download_button(
                    label="⬇️ Click here to download PDF",
                    data=pdf_bytes,
                    file_name=f"study_planner_{datetime.now().strftime('%d%m%Y')}.pdf",
                    mime="application/pdf"
                )
    else:
        st.warning("Install `fpdf`: `pip install fpdf`")

st.markdown("---")

# ── Action Centre ────────────────────────────────────────────
st.subheader("Action Center")
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### ✅ Mark Task as Complete")
    tasks_pending = df_tasks[df_tasks['Status'].isin(['Pending', 'Working'])].copy() if not df_tasks.empty else pd.DataFrame()

    if not tasks_pending.empty:
        selected_complete = st.selectbox("Which task did you finish?",
                                         tasks_pending['Task Name'].tolist(),
                                         key="complete_task_select")
        with st.form("feedback_form"):
            st.markdown(f"*Feedback for: '{selected_complete}'*")
            actual_priority = st.selectbox("Actual importance?", ALL_AI_PRIORITIES)
            actual_effort   = st.selectbox("Actual effort?", ['Shorter', 'As Estimated', 'Longer'])
            if st.form_submit_button("Submit Feedback & Complete ✅"):
                idx = df_tasks[df_tasks['Task Name'] == selected_complete].index[0]
                df_tasks.loc[idx, 'Status']              = 'Completed'
                df_tasks.loc[idx, 'Actual_AI_Priority']  = actual_priority
                df_tasks.loc[idx, 'Actual_Effort_Rating'] = actual_effort
                save_tasks(df_tasks)
                st.success(f"'{selected_complete}' marked complete! 🥳")
                st.rerun()
    else:
        st.info("No pending tasks to complete! ✨")

with col2:
    st.markdown("#### 🗑 Delete Task")
    if not df_tasks.empty and len(df_tasks) > 0:
        task_to_delete = st.selectbox("Which task to remove?",
                                      df_tasks['Task Name'].tolist(),
                                      key="delete_task")
        if st.button("Delete Selected Task 🗑"):
            df_tasks = df_tasks[df_tasks['Task Name'] != task_to_delete].reset_index(drop=True)
            save_tasks(df_tasks)
            st.success(f"'{task_to_delete}' deleted!")
            st.rerun()
    else:
        st.info("No tasks to delete.")

st.markdown("---")
st.caption("Built with ❤ and AI for productive studying.")