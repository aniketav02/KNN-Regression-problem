
from pathlib import Path
import os
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

model = joblib.load(Path(__file__).with_name("knn_model.pkl"))

CURRENCY = "$"

FIELDS = [
    ("Square_Footage", "Living Area", 503, 4999, 1, 2850, "maximize", "sq. ft."),
    ("Lot_Size", "Lot Size", 0.5, 5, 0.01, 2.8, "map", "acres"),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3, "bed-double", "rooms"),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2, "bath", "rooms"),
    ("Year_Built", "Year Built", 1950, 2022, 1, 1987, "calendar-days", "year"),
    ("Garage_Size", "Garage Capacity", 0, 2, 1, 1, "car-front", "cars"),
    ("Neighborhood_Quality", "Neighbourhood Quality", 1, 10, 1, 6, "map-pin", "/ 10"),
]

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>EstateIQ | Intelligent House Price Prediction</title>

    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">

    <script src="https://unpkg.com/lucide@0.468.0/dist/umd/lucide.min.js"></script>

    <style>

        :root {
            --bg: #080f1e;
            --surface: #101b2d;
            --surface-light: #162338;
            --border: #243349;
            --primary: #34d399;
            --primary-dark: #059669;
            --text: #f8fafc;
            --muted: #94a3b8;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background:
                radial-gradient(ellipse at top right,
                #12352f 0%, transparent 35%),
                var(--bg);
            color: var(--text);
            min-height: 100vh;
        }

        nav {
            border-bottom: 1px solid var(--border);
            background: rgba(8, 15, 30, 0.85);
            backdrop-filter: blur(15px);
            padding: 18px 6%;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 12px;
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -1px;
        }

        .brand-icon {
            width: 43px;
            height: 43px;
            background: var(--primary);
            color: var(--bg);
            border-radius: 12px;
            display: grid;
            place-items: center;
        }

        .brand span {
            color: var(--primary);
        }

        .status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            color: var(--primary);
            background: #34d39912;
            border: 1px solid #34d39930;
            padding: 9px 14px;
            border-radius: 30px;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            background: var(--primary);
            border-radius: 50%;
            box-shadow: 0 0 12px var(--primary);
        }

        .container {
            max-width: 1280px;
            margin: auto;
            padding: 48px 24px;
        }

        .hero {
            margin-bottom: 36px;
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            color: var(--primary);
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 16px;
        }

        h1 {
            font-size: clamp(32px, 5vw, 52px);
            line-height: 1.2;
            letter-spacing: -2px;
            font-weight: 800;
        }

        h1 span {
            color: var(--primary);
        }

        .hero p {
            color: var(--muted);
            font-size: 15px;
            line-height: 1.8;
            margin-top: 14px;
            max-width: 720px;
        }

        .dashboard {
            display: grid;
            grid-template-columns: 1.4fr 1fr;
            gap: 24px;
            align-items: start;
        }

        .card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 22px;
            overflow: hidden;
            box-shadow: 0 15px 40px #00000020;
        }

        .form-card {
            padding: 30px;
        }

        .card-heading {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 28px;
        }

        .heading-icon {
            background: #34d39915;
            color: var(--primary);
            border-radius: 12px;
            width: 48px;
            height: 48px;
            display: grid;
            place-items: center;
            flex-shrink: 0;
        }

        h2 {
            font-size: 20px;
            font-weight: 700;
        }

        .subtitle {
            color: var(--muted);
            font-size: 12px;
            margin-top: 5px;
            line-height: 1.6;
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px 20px;
        }

        .wide {
            grid-column: 1 / -1;
        }

        label {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 10px;
        }

        label svg {
            width: 17px;
            height: 17px;
            color: var(--primary);
        }

        .input-wrapper {
            position: relative;
        }

        input[type="number"] {
            width: 100%;
            height: 52px;
            background: var(--surface-light);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0 75px 0 15px;
            font-family: inherit;
            font-size: 15px;
            font-weight: 600;
            transition: 0.2s;
            appearance: textfield;
        }

        input::-webkit-inner-spin-button,
        input::-webkit-outer-spin-button {
            appearance: none;
        }

        input:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px #34d39915;
        }

        .unit {
            position: absolute;
            right: 14px;
            top: 50%;
            transform: translateY(-50%);
            color: var(--muted);
            font-size: 11px;
            pointer-events: none;
        }

        .hint {
            font-size: 11px;
            color: var(--muted);
            margin-top: 7px;
        }

        .range-box {
            background: var(--surface-light);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 18px;
        }

        .range-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 14px;
            font-size: 13px;
        }

        .range-value {
            color: var(--primary);
            font-size: 20px;
            font-weight: 800;
        }

        input[type="range"] {
            width: 100%;
            accent-color: var(--primary);
            cursor: pointer;
        }

        .range-labels {
            display: flex;
            justify-content: space-between;
            color: var(--muted);
            font-size: 11px;
            margin-top: 10px;
        }

        .actions {
            display: flex;
            gap: 12px;
            margin-top: 28px;
        }

        .predict-btn {
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            padding: 16px;
            border: none;
            border-radius: 12px;
            background: linear-gradient(135deg, #34d399, #10b981);
            color: #04251b;
            font: 800 14px 'Plus Jakarta Sans', sans-serif;
            cursor: pointer;
            transition: 0.25s;
        }

        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 30px #34d39935;
        }

        .reset-btn {
            display: grid;
            place-items: center;
            width: 54px;
            border-radius: 12px;
            background: var(--surface-light);
            border: 1px solid var(--border);
            color: var(--muted);
            text-decoration: none;
            transition: 0.2s;
        }

        .reset-btn:hover {
            color: var(--primary);
            border-color: var(--primary);
        }

        .property-image {
            height: 220px;
            position: relative;
            background:
                linear-gradient(to top, #101b2d, transparent 85%),
                url('https://images.unsplash.com/photo-1600596542815-ffad4c1539a9?auto=format&fit=crop&w=1000&q=85')
                center / cover;
        }

        .image-tag {
            position: absolute;
            top: 16px;
            left: 16px;
            background: #080f1ecc;
            backdrop-filter: blur(10px);
            padding: 9px 12px;
            border-radius: 8px;
            font-size: 11px;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 7px;
        }

        .image-tag svg {
            width: 15px;
            color: var(--primary);
        }

        .result-content {
            padding: 26px;
        }

        .result-label {
            color: var(--muted);
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 1.5px;
            text-transform: uppercase;
        }

        .price {
            color: var(--primary);
            font-size: clamp(34px, 4vw, 48px);
            font-weight: 800;
            letter-spacing: -2px;
            margin: 14px 0;
            overflow-wrap: anywhere;
        }

        .animate {
            animation: reveal 0.7s ease-out;
        }

        @keyframes reveal {
            from {
                opacity: 0;
                transform: translateY(15px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .result-description {
            color: var(--muted);
            font-size: 13px;
            line-height: 1.7;
        }

        .divider {
            height: 1px;
            background: var(--border);
            margin: 24px 0;
        }

        .model-info {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 18px;
        }

        .model-icon {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background: #34d39912;
            color: var(--primary);
            display: grid;
            place-items: center;
            flex-shrink: 0;
        }

        .model-info h3 {
            font-size: 13px;
            font-weight: 700;
        }

        .model-info p {
            color: var(--muted);
            font-size: 11px;
            margin-top: 5px;
        }

        .note {
            background: #34d39908;
            border: 1px solid #34d39920;
            border-radius: 10px;
            padding: 14px;
            font-size: 11px;
            color: var(--muted);
            line-height: 1.7;
        }

        .error {
            padding: 14px;
            background: #ef444415;
            color: #fca5a5;
            border: 1px solid #ef444440;
            border-radius: 10px;
            font-size: 13px;
            margin-bottom: 20px;
        }

        .stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-top: 24px;
        }

        .stat-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 22px;
            display: flex;
            align-items: center;
            gap: 15px;
        }

        .stat-card svg {
            color: var(--primary);
            flex-shrink: 0;
        }

        .stat-card h3 {
            font-size: 20px;
            font-weight: 800;
        }

        .stat-card p {
            font-size: 11px;
            color: var(--muted);
            margin-top: 5px;
        }

        footer {
            text-align: center;
            border-top: 1px solid var(--border);
            padding: 25px 20px;
            color: var(--muted);
            font-size: 12px;
            line-height: 2;
        }

        footer strong {
            color: var(--primary);
        }

        button:focus-visible,
        a:focus-visible {
            outline: 2px solid var(--primary);
            outline-offset: 4px;
        }

        @media (max-width: 900px) {
            .dashboard {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 600px) {
            nav {
                padding: 15px;
            }

            .container {
                padding: 30px 15px;
            }

            .form-card {
                padding: 20px;
            }

            .form-grid {
                grid-template-columns: 1fr;
            }

            .stats {
                grid-template-columns: 1fr;
                gap: 12px;
            }

            .brand {
                font-size: 20px;
            }

            .status {
                font-size: 10px;
            }

            .property-image {
                height: 190px;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            * {
                animation: none !important;
                transition: none !important;
            }
        }

    </style>
</head>

<body>

<nav>
    <div class="brand">
        <div class="brand-icon">
            <i data-lucide="house"></i>
        </div>
        Estate<span>IQ</span>
    </div>

    <div class="status">
        <span class="status-dot"></span>
        ML Model Active
    </div>
</nav>

<main class="container">

    <section class="hero">

        <div class="eyebrow">
            <i data-lucide="sparkles" width="16"></i>
            Machine Learning Powered
        </div>

        <h1>Intelligent House<br><span>Price Prediction.</span></h1>

        <p>
            Discover the estimated value of a property using
            Machine Learning. Enter the property specifications
            below to generate a data-driven price prediction.
        </p>

    </section>

    <div class="dashboard">

        <section class="card form-card">

            <div class="card-heading">

                <div class="heading-icon">
                    <i data-lucide="sliders-horizontal"></i>
                </div>

                <div>
                    <h2>Property Details</h2>
                    <p class="subtitle">
                        Enter the specifications of your property.
                    </p>
                </div>

            </div>

            {% if error %}
                <div class="error" role="alert">{{ error }}</div>
            {% endif %}

            <form method="POST" id="predictionForm">

                <div class="form-grid">

                    {% for name, label, low, high, step, default, icon, unit in fields %}

                    {% if name != "Neighborhood_Quality" %}

                    <div class="field">

                        <label for="{{ name }}">
                            <i data-lucide="{{ icon }}"></i>
                            {{ label }}
                        </label>

                        <div class="input-wrapper">

                            <input
                                type="number"
                                id="{{ name }}"
                                name="{{ name }}"
                                min="{{ low }}"
                                max="{{ high }}"
                                step="{{ 'any' if step != 1 else 1 }}"
                                value="{{ values[name] }}"
                                required
                            >

                            <span class="unit">{{ unit }}</span>

                        </div>

                        <p class="hint">
                            Range: {{ low }} – {{ high }}
                        </p>

                    </div>

                    {% else %}

                    <div class="field wide">

                        <label for="{{ name }}">
                            <i data-lucide="{{ icon }}"></i>
                            {{ label }}
                        </label>

                        <div class="range-box">

                            <div class="range-header">
                                <span id="qualityLabel">Good</span>

                                <span class="range-value">
                                    <span id="qualityValue">
                                        {{ values[name] }}
                                    </span>/10
                                </span>
                            </div>

                            <input
                                type="range"
                                id="{{ name }}"
                                name="{{ name }}"
                                min="{{ low }}"
                                max="{{ high }}"
                                step="1"
                                value="{{ values[name] }}"
                                oninput="updateQuality(this.value)"
                            >

                            <div class="range-labels">
                                <span>Poor</span>
                                <span>Average</span>
                                <span>Excellent</span>
                            </div>

                        </div>

                    </div>

                    {% endif %}
                    {% endfor %}

                </div>

                <div class="actions">

                    <button type="submit"
                            class="predict-btn"
                            id="predictButton">

                        <i data-lucide="sparkles" width="19"></i>
                        <span>Predict Property Price</span>

                    </button>

                    <a href="/"
                       class="reset-btn"
                       title="Reset all fields"
                       aria-label="Reset all fields">

                        <i data-lucide="rotate-ccw"></i>

                    </a>

                </div>

            </form>

        </section>

        <section class="card">

            <div class="property-image">

                <div class="image-tag">
                    <i data-lucide="building-2"></i>
                    Real Estate Analytics
                </div>

            </div>

            <div class="result-content" aria-live="polite">

                <p class="result-label">Estimated Property Value</p>

                {% if price %}

                    <div class="price animate">
                        {{ price }}
                    </div>

                    <p class="result-description">
                        Prediction successfully generated based
                        on the provided property specifications.
                    </p>

                {% else %}

                    <div class="price">{{ currency }} —</div>

                    <p class="result-description">
                        Complete the property details and click
                        Predict Property Price to generate your estimate.
                    </p>

                {% endif %}

                <div class="divider"></div>

                <div class="model-info">

                    <div class="model-icon">
                        <i data-lucide="brain-circuit"></i>
                    </div>

                    <div>
                        <h3>K-Nearest Neighbors</h3>
                        <p>Supervised Machine Learning</p>
                    </div>

                </div>

                <div class="model-info">

                    <div class="model-icon">
                        <i data-lucide="chart-no-axes-combined"></i>
                    </div>

                    <div>
                        <h3>Regression Analysis</h3>
                        <p>Data-driven property valuation</p>
                    </div>

                </div>

                <div class="model-info">

                    <div class="model-icon">
                        <i data-lucide="database"></i>
                    </div>

                    <div>
                        <h3>Historical Property Data</h3>
                        <p>Prediction using learned property patterns</p>
                    </div>

                </div>

                <div class="note">
                    Predictions are estimates generated by a
                    Machine Learning model and should not be
                    considered official property valuations.
                </div>

            </div>

        </section>

    </div>

    <section class="stats">

        <div class="stat-card">
            <i data-lucide="layers" width="32" height="32"></i>
            <div>
                <h3>7</h3>
                <p>Input Features</p>
            </div>
        </div>

        <div class="stat-card">
            <i data-lucide="network" width="32" height="32"></i>
            <div>
                <h3>KNN</h3>
                <p>ML Algorithm</p>
            </div>
        </div>

        <div class="stat-card">
            <i data-lucide="activity" width="32" height="32"></i>
            <div>
                <h3>Regression</h3>
                <p>Prediction Type</p>
            </div>
        </div>

    </section>

</main>

<footer>

    Designed & Developed by <strong>Aniket Varape</strong>

    <br>

    Data Science Project | Python · Flask · Scikit-learn

    <br>

    &copy; 2026 EstateIQ

</footer>

<script>

    if (window.lucide) {
        lucide.createIcons();
    }

    function updateQuality(value) {

        document.getElementById("qualityValue").textContent = value;

        let quality;

        if (value <= 3) {
            quality = "Poor";
        } else if (value <= 5) {
            quality = "Average";
        } else if (value <= 7) {
            quality = "Good";
        } else if (value <= 9) {
            quality = "Very Good";
        } else {
            quality = "Excellent";
        }

        document.getElementById("qualityLabel").textContent = quality;
    }

    updateQuality(
        document.getElementById("Neighborhood_Quality").value
    );

    document.getElementById("predictionForm")
        .addEventListener("submit", function () {

            const button = document.getElementById("predictButton");

            button.disabled = true;
            button.style.opacity = "0.75";
            button.querySelector("span").textContent = "Generating Prediction...";

        });

</script>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    values = {field[0]: field[5] for field in FIELDS}

    price = None
    error = None

    if request.method == "POST":

        values = {
            field[0]: request.form.get(field[0], "")
            for field in FIELDS
        }

        row = {}

        for name, label, low, high, step, default, icon, unit in FIELDS:

            try:

                number = float(values[name])

                if not low <= number <= high:
                    raise ValueError

                if step == 1 and not number.is_integer():
                    raise ValueError

                row[name] = number

            except (ValueError, TypeError):

                error = f"{label}: Please enter a valid value between {low} and {high}."

                break

        else:

            try:

                feature_names = getattr(
                    model,
                    "feature_names_in_",
                    [field[0] for field in FIELDS]
                )

                X = pd.DataFrame(
                    [row],
                    columns=feature_names
                )

                prediction = float(model.predict(X)[0])

                price = f"{CURRENCY}{prediction:,.0f}"

            except Exception:

                app.logger.exception("Prediction failed")

                error = (
                    "Unable to generate the prediction. "
                    "Please check the model and input features."
                )

    return render_template_string(
        PAGE,
        fields=FIELDS,
        values=values,
        price=price,
        error=error,
        currency=CURRENCY
    )


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
