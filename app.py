import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import IsolationForest

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Quantum Edge Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DARK THEME CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background: #172235;
    border: 1px solid #293950;
    padding: 18px;
    border-radius: 12px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #293950;
    border-radius: 10px;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}

</style>
""", unsafe_allow_html=True)
# ==========================================
# RANDOM FOREST MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def train_rul_model():

    np.random.seed(42)

    # Generate demonstration sensor training data
    n = 1500

    temperature = np.random.uniform(60, 115, n)
    vibration = np.random.uniform(0.5, 8, n)
    pressure = np.random.uniform(15, 40, n)

    # Synthetic relationship used to generate demonstration labels
    rul = (
        150
        - 1.3 * (temperature - 60)
        - 12 * (vibration - 0.5)
        + 1.2 * (pressure - 15)
        + np.random.normal(0, 5, n)
    )

    rul = np.clip(rul, 5, 150)

    X = pd.DataFrame({
        "Temperature": temperature,
        "Vibration": vibration,
        "Pressure": pressure
    })

    y = rul

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return model, mae, r2


# Train and cache the model
rul_model, model_mae, model_r2 = train_rul_model()

# ==========================================
# ISOLATION FOREST ANOMALY DETECTION MODEL
# ==========================================

@st.cache_resource
def train_anomaly_model():

    np.random.seed(42)

    # Generate normal demonstration sensor readings
    normal_data = pd.DataFrame({
        "Temperature": np.random.normal(78, 7, 1000),
        "Vibration": np.random.normal(2.5, 0.8, 1000),
        "Pressure": np.random.normal(30, 3, 1000)
    })

    model = IsolationForest(
        n_estimators=100,
        contamination=0.08,
        random_state=42
    )

    model.fit(normal_data)

    return model


anomaly_model = train_anomaly_model()


def detect_anomaly(temp, vibration, pressure):

    sensor_input = pd.DataFrame({
        "Temperature": [temp],
        "Vibration": [vibration],
        "Pressure": [pressure]
    })

    result = anomaly_model.predict(sensor_input)[0]
    score = anomaly_model.decision_function(sensor_input)[0]

    if result == -1:
        return "Anomaly", score

    return "Normal", score
# ==========================================
# SIMULATED EQUIPMENT DATA
# ==========================================

np.random.seed(42)

equipment = pd.DataFrame({
    "Equipment": [
        "Engine 01", "Engine 02", "Engine 03",
        "Engine 04", "Engine 05", "Engine 06",
        "Engine 07", "Engine 08"
    ],
    "Temperature": [75, 92, 68, 105, 80, 95, 72, 110],
    "Vibration": [2.1, 4.8, 1.5, 6.2, 2.8, 5.1, 1.9, 7.0],
    "Pressure": [32, 28, 35, 22, 31, 25, 34, 19],
    "RUL": [85, 28, 120, 12, 70, 22, 105, 8]
})

def status(rul):
    if rul <= 20:
        return "Critical"
    elif rul <= 50:
        return "Warning"
    return "Healthy"

equipment["Status"] = equipment["RUL"].apply(status)

# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

# Generate synthetic sensor training data
np.random.seed(42)

number_of_samples = 1500

training_data = pd.DataFrame({
    "Temperature": np.random.uniform(60, 115, number_of_samples),
    "Vibration": np.random.uniform(0.5, 7, number_of_samples),
    "Pressure": np.random.uniform(18, 40, number_of_samples)
})

# Create illustrative RUL target values
noise = np.random.normal(0, 5, number_of_samples)

training_data["RUL"] = np.clip(
    150
    - (training_data["Temperature"] - 60) * 1.5
    - training_data["Vibration"] * 10
    + (training_data["Pressure"] - 18) * 1.0
    + noise,
    1,
    150
)

# Prepare features and target
X = training_data[
    ["Temperature", "Vibration", "Pressure"]
]

y = training_data["RUL"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Random Forest model
rul_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rul_model.fit(X_train, y_train)

# Evaluate the model
test_predictions = rul_model.predict(X_test)

model_mae = mean_absolute_error(y_test, test_predictions)
model_r2 = r2_score(y_test, test_predictions)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("# ⚙️ Quantum Edge AI")
st.sidebar.caption("Intelligent Predictive Maintenance")

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Equipment Monitoring",
        "RUL Prediction",
        "Anomaly Detection",
        "Maintenance Scheduling",
        "Quantum Optimization",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("Prototype Status: Running")

st.sidebar.markdown("""
**Project Technologies**

- Python
- Streamlit
- Machine Learning (planned)
- Edge Intelligence (proposed)
- Quantum Computing (proposed)
""")

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("⚙️ Quantum-Assisted Edge Intelligence")
    st.caption("Predictive Maintenance and Intelligent Maintenance Scheduling")

    st.warning(
        "DEMO MODE: Equipment readings and RUL values are simulated "
        "for prototype demonstration. They are not trained-model predictions."
    )

    total = len(equipment)
    healthy = len(equipment[equipment["Status"] == "Healthy"])
    warning = len(equipment[equipment["Status"] == "Warning"])
    critical = len(equipment[equipment["Status"] == "Critical"])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Equipment", total)
    c2.metric("Healthy", healthy)
    c3.metric("Warning", warning)
    c4.metric("Critical", critical)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Equipment Remaining Useful Life")
        st.bar_chart(
            equipment.set_index("Equipment")[["RUL"]],
            color="#3B82F6"
        )

    with right:
        st.subheader("Equipment Health Distribution")
        health_counts = equipment["Status"].value_counts()
        st.bar_chart(health_counts, color="#14B8A6")

    st.subheader("Equipment Overview")

    st.dataframe(
        equipment,
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# EQUIPMENT MONITORING
# ==========================================

# ==========================================
# EQUIPMENT MONITORING
# ==========================================

elif page == "Equipment Monitoring":

    st.title("🏭 Equipment Monitoring")
    st.write(
        "Monitor individual equipment sensor readings "
        "and track machine health."
    )

    st.warning(
        "Demonstration mode: sensor readings are simulated."
    )

    st.divider()

    st.subheader("Select Equipment")

    selected_equipment = st.selectbox(
        "Choose an equipment unit",
        equipment["Equipment"].tolist()
    )

    machine = equipment[
        equipment["Equipment"] == selected_equipment
    ].iloc[0]

    st.subheader(f"Live Monitoring: {selected_equipment}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Temperature",
        f"{machine['Temperature']} °C"
    )

    col2.metric(
        "Vibration",
        f"{machine['Vibration']} mm/s"
    )

    col3.metric(
        "Pressure",
        f"{machine['Pressure']} psi"
    )

    col4.metric(
        "Remaining Useful Life",
        f"{machine['RUL']} cycles"
    )

    st.divider()

    st.subheader("Equipment Health Status")

    if machine["Status"] == "Critical":
        st.error("CRITICAL: Immediate maintenance recommended.")
    elif machine["Status"] == "Warning":
        st.warning("WARNING: Maintenance should be scheduled soon.")
    else:
        st.success("HEALTHY: Equipment is operating normally in this demo.")

    st.divider()

    st.subheader("Sensor Reading Analysis")

    sensor_data = pd.DataFrame({
        "Temperature": np.random.normal(
            machine["Temperature"], 2, 20
        ),
        "Vibration": np.random.normal(
            machine["Vibration"], 0.2, 20
        ),
        "Pressure": np.random.normal(
            machine["Pressure"], 1, 20
        )
    })

    st.line_chart(
        sensor_data[["Temperature", "Vibration", "Pressure"]]
    )

    st.caption(
        "Illustrative sensor history generated for demonstration. "
        "These are not live sensor measurements."
    )

    st.divider()

    st.subheader("All Equipment Overview")

    st.dataframe(
        equipment,
        use_container_width=True,
        hide_index=True
    )




# ==========================================
# RUL PREDICTION
# ==========================================


# ==========================================
# RUL PREDICTION - RANDOM FOREST ML
# ==========================================

elif page == "RUL Prediction":

    st.title("🧠 AI-Based Remaining Useful Life Prediction")

    st.write(
        "Enter equipment sensor measurements to estimate "
        "the remaining useful life using a trained Random Forest model."
    )

    st.success("Random Forest model trained successfully!")

    st.warning(
        "Demonstration model: trained on synthetic sensor data, "
        "not on the NASA C-MAPSS dataset."
    )

    st.divider()

    st.subheader("Enter Equipment Sensor Values")

    col1, col2, col3 = st.columns(3)

    with col1:
        temperature = st.slider(
            "Temperature (°C)",
            min_value=60,
            max_value=115,
            value=80
        )

    with col2:
        vibration = st.slider(
            "Vibration (mm/s)",
            min_value=0.5,
            max_value=8.0,
            value=2.5,
            step=0.1
        )

    with col3:
        pressure = st.slider(
            "Pressure (psi)",
            min_value=15,
            max_value=40,
            value=30
        )

    st.divider()

    if st.button("Predict Remaining Useful Life", use_container_width=True):

        input_data = pd.DataFrame({
            "Temperature": [temperature],
            "Vibration": [vibration],
            "Pressure": [pressure]
        })

        prediction = rul_model.predict(input_data)[0]

        st.subheader("Prediction Result")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Estimated RUL",
            f"{prediction:.1f} cycles"
        )

        c2.metric(
            "Model MAE",
            f"{model_mae:.2f} cycles"
        )

        c3.metric(
            "Model R² Score",
            f"{model_r2:.3f}"
        )

        if prediction <= 20:
            st.error("Critical: Immediate maintenance attention recommended.")

        elif prediction <= 50:
            st.warning("Warning: Schedule maintenance soon.")

        else:
            st.success("Healthy range in this demonstration.")

        st.progress(
            float(np.clip(prediction / 150, 0, 1)),
            text="Predicted remaining useful life indicator"
        )

        st.write("### Input Sensor Measurements")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Machine Learning Model Information")

    st.write("**Algorithm:** Random Forest Regression")
    st.write("**Training samples:** 1,200")
    st.write("**Testing samples:** 300")
    st.write("**Number of decision trees:** 100")
    st.write("**Features:** Temperature, Vibration and Pressure")

    st.info(
        "The model is trained and evaluated using a synthetic "
        "demonstration dataset. NASA C-MAPSS integration is a future step."
    )



# ==========================================
# ANOMALY DETECTION
# ==========================================


# ==========================================
# ANOMALY DETECTION - ISOLATION FOREST
# ==========================================

elif page == "Anomaly Detection":

    st.title("🚨 AI-Based Anomaly Detection")

    st.write(
        "Isolation Forest identifies unusual patterns "
        "in equipment sensor measurements."
    )

    st.warning(
        "Demonstration model: trained on synthetic normal sensor data. "
        "Results are illustrative, not validated against real equipment."
    )

    st.divider()

    st.subheader("Equipment Anomaly Analysis")

    results = []

    for _, row in equipment.iterrows():

        result, score = detect_anomaly(
            row["Temperature"],
            row["Vibration"],
            row["Pressure"]
        )

        results.append({
            "Equipment": row["Equipment"],
            "Temperature": row["Temperature"],
            "Vibration": row["Vibration"],
            "Pressure": row["Pressure"],
            "Detection": result,
            "Anomaly Score": round(score, 4)
        })

    anomaly_results = pd.DataFrame(results)

    anomalies = anomaly_results[
        anomaly_results["Detection"] == "Anomaly"
    ]

    normal = anomaly_results[
        anomaly_results["Detection"] == "Normal"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Equipment Scanned", len(anomaly_results))
    c2.metric("Potential Anomalies", len(anomalies))
    c3.metric("Normal Readings", len(normal))

    st.divider()

    st.subheader("Detection Results")

    st.dataframe(
        anomaly_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Anomaly Detection Summary")

    if len(anomalies) > 0:

        for _, row in anomalies.iterrows():

            st.error(
                f"Potential anomaly: {row['Equipment']} | "
                f"Temperature: {row['Temperature']} °C | "
                f"Vibration: {row['Vibration']} mm/s"
            )

    else:

        st.success("No anomalies detected in the current demonstration data.")

    st.divider()

    st.subheader("Anomaly Detection Model")

    st.write("**Algorithm:** Isolation Forest")
    st.write("**Number of estimators:** 100")
    st.write("**Contamination setting:** 8%")
    st.write("**Input features:** Temperature, Vibration and Pressure")

    st.info(
        "Isolation Forest identifies unusual sensor combinations "
        "by isolating observations that differ from normal patterns."
    )


# ==========================================
# MAINTENANCE SCHEDULING
# ==========================================


elif page == "Maintenance Scheduling":
    st.title("🗓️ Predictive Maintenance Scheduling")
    st.write(
        "Prioritize equipment maintenance using Remaining Useful Life (RUL) "
        "and equipment condition."
    )

    st.warning(
        "Scheduling recommendations are based on simulated equipment data "
        "and a rule-based priority score."
    )

    st.divider()

    st.subheader("Maintenance Capacity")

    available_slots = st.slider(
        "How many machines can be maintained?",
        min_value=1,
        max_value=len(equipment),
        value=3
    )

    schedule = equipment.copy()

    def get_risk(rul):
        if rul <= 20:
            return "Critical"
        elif rul <= 50:
            return "High"
        elif rul <= 80:
            return "Medium"
        else:
            return "Low"

    schedule["Risk Level"] = schedule["RUL"].apply(get_risk)

    schedule["Priority Score"] = (
        100 - (schedule["RUL"] / 150 * 100)
    ).round(1)

    schedule = schedule.sort_values(
        by="Priority Score",
        ascending=False
    ).reset_index(drop=True)

    schedule["Maintenance Priority"] = range(1, len(schedule) + 1)

    recommended = schedule.head(available_slots)

    c1, c2, c3 = st.columns(3)
    c1.metric("Available Slots", available_slots)
    c2.metric("Machines Recommended", len(recommended))
    c3.metric(
        "Critical Machines",
        len(schedule[schedule["Risk Level"] == "Critical"])
    )

    st.divider()

    st.subheader("Recommended Maintenance Schedule")

    st.dataframe(
        recommended[
            [
                "Maintenance Priority",
                "Equipment",
                "RUL",
                "Risk Level",
                "Priority Score"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Maintenance Priority Analysis")

    chart_data = recommended.set_index("Equipment")[
        "Priority Score"
    ]

    st.bar_chart(chart_data)

    st.divider()

    st.subheader("Maintenance Action")

    for _, row in recommended.iterrows():
        st.warning(
            f"Priority {row['Maintenance Priority']}: "
            f"{row['Equipment']} — {row['Risk Level']} Risk "
            f"(RUL: {row['RUL']} cycles)"
        )

    st.success(
        f"Maintenance plan generated for {len(recommended)} machines."
    )

    st.info(
        "The system ranks machines by lower Remaining Useful Life. "
        "A higher priority score indicates more urgent maintenance."
    )


# ==========================================
# QUANTUM OPTIMIZATION
# ==========================================

elif page == "Quantum Optimization":

    st.title("⚛️ Quantum-Assisted Maintenance Optimization")

    st.write(
        "The proposed quantum optimization module aims to select "
        "maintenance activities while considering limited resources."
    )

    st.subheader("Proposed Optimization Workflow")

    st.markdown("""
    **Step 1:** Collect equipment health and RUL information.

    **Step 2:** Calculate maintenance priority and cost.

    **Step 3:** Formulate a Quadratic Unconstrained Binary Optimization (QUBO) problem.

    **Step 4:** Explore the Quantum Approximate Optimization Algorithm (QAOA).

    **Step 5:** Evaluate the selected maintenance schedule.
    """)

    st.divider()

    st.subheader("Illustrative Maintenance Selection")

    selected_count = st.slider(
        "Available maintenance slots",
        min_value=1,
        max_value=8,
        value=3
    )

    demo_schedule = equipment.sort_values(
        "RUL",
        ascending=True
    ).head(selected_count)

    st.write("Illustrative selected equipment:")

    st.dataframe(
        demo_schedule[["Equipment", "RUL", "Status"]],
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "This selection is a classical lowest-RUL ranking demonstration. "
        "QUBO/QAOA has not yet been implemented or executed."
    )

    st.success(
        "Quantum optimization integration is part of the proposed "
        "next development stage."
    )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("📘 About the Project")

    st.subheader(
        "Quantum-Assisted Edge Intelligence for "
        "Predictive Maintenance and Maintenance Scheduling"
    )

    st.write("""
    **Objective**

    To develop an intelligent predictive maintenance framework
    combining machine learning, edge intelligence and quantum
    optimization concepts to support equipment maintenance decisions.
    """)

    st.subheader("Core Objectives")

    st.markdown("""
    1. Monitor equipment using sensor measurements.
    2. Estimate Remaining Useful Life (RUL).
    3. Identify potentially abnormal equipment behaviour.
    4. Prioritize maintenance operations.
    5. Explore quantum-assisted optimization for maintenance scheduling.
    """)

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Streamlit",
            "Pandas and NumPy",
            "Scikit-learn",
            "Qiskit",
            "NASA C-MAPSS"
        ],
        "Purpose": [
            "Core programming",
            "Interactive dashboard",
            "Data processing",
            "Machine learning - planned",
            "Quantum optimization - planned",
            "Proposed engine degradation dataset"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Expected Outcome")

    st.write(
        "A prototype framework for intelligent equipment health "
        "monitoring, maintenance prioritization and future quantum-assisted "
        "maintenance optimization."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Quantum Edge Intelligence | College Project Prototype | "
    "Simulated Demonstration Data"
)
