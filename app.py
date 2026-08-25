from flask import Flask, render_template, request, jsonify, make_response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, current_user, login_required
from datetime import datetime
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///statistical_platform.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


# Модели
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    analysis_type = db.Column(db.String(50), nullable=False)
    input_data = db.Column(db.Text)
    results = db.Column(db.Text)
    plots = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Dataset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    column_names = db.Column(db.Text)
    data_preview = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


def parse_input_data(input_str):
    """Parse comma-separated input string into numeric array"""
    try:
        return [float(x.strip()) for x in input_str.split(',') if x.strip()]
    except:
        return []


# Базовые маршруты
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/anova', methods=['GET', 'POST'])
def anova():
    if request.method == 'POST':
        # Обработка ANOVA анализа
        groups = []
        i = 1
        while f'group{i}' in request.form:
            group_data = request.form[f'group{i}']
            if group_data.strip():
                groups.append(parse_input_data(group_data))
            i += 1

        if len(groups) >= 2:
            # Выполнение ANOVA
            f_value, p_value = stats.f_oneway(*groups)

            # Создание визуализаций
            fig = go.Figure()
            for i, group in enumerate(groups):
                fig.add_trace(go.Box(y=group, name=f'Group {i + 1}'))

            plot_html = fig.to_html(full_html=False)

            return render_template('anova_results.html',
                                   f_value=f_value,
                                   p_value=p_value,
                                   plot_html=plot_html)

    return render_template('anova.html')


@app.route('/ttest', methods=['GET', 'POST'])
def ttest():
    if request.method == 'POST':
        group1 = parse_input_data(request.form.get('group1', ''))
        group2 = parse_input_data(request.form.get('group2', ''))

        if group1 and group2:
            stat, p_value = stats.ttest_ind(group1, group2)

            # Создание визуализации
            fig = go.Figure()
            fig.add_trace(go.Box(y=group1, name='Group 1'))
            fig.add_trace(go.Box(y=group2, name='Group 2'))
            plot_html = fig.to_html(full_html=False)

            return render_template('ttest_results.html',
                                   statistic=stat,
                                   p_value=p_value,
                                   plot_html=plot_html)

    return render_template('ttest.html')


@app.route('/correlation', methods=['GET', 'POST'])
def correlation():
    if request.method == 'POST':
        var1 = parse_input_data(request.form.get('var1', ''))
        var2 = parse_input_data(request.form.get('var2', ''))

        if len(var1) == len(var2) and len(var1) > 1:
            corr, p_value = stats.pearsonr(var1, var2)

            # Scatter plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=var1, y=var2, mode='markers', name='Data'))

            # Regression line
            slope, intercept, _, _, _ = stats.linregress(var1, var2)
            fig.add_trace(go.Scatter(x=var1, y=slope * np.array(var1) + intercept,
                                     mode='lines', name='Regression Line'))

            plot_html = fig.to_html(full_html=False)

            return render_template('correlation_results.html',
                                   correlation=corr,
                                   p_value=p_value,
                                   plot_html=plot_html)

    return render_template('correlation.html')


# API endpoints
@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    data = request.json
    analysis_type = data.get('type')

    if analysis_type == 'anova':
        groups = data.get('groups', [])
        if len(groups) >= 2:
            f_value, p_value = stats.f_oneway(*groups)
            return jsonify({'f_value': f_value, 'p_value': p_value})

    return jsonify({'error': 'Invalid analysis type'})


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)

