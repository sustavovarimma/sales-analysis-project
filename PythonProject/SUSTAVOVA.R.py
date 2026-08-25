from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import requests
import json
from datetime import datetime, timedelta
import time
from functools import lru_cache
import sqlite3
import os
from bs4 import BeautifulSoup
import aiohttp
import asyncio
import jwt
from functools import wraps
import logging
import warnings
import io
import base64

warnings.filterwarnings('ignore')

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Инициализация Flask приложения
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///real_estate.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Инициализация расширений
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


class AdvancedVisualizer:
    def __init__(self):
        self.color_palette = px.colors.qualitative.Bold
        self.sequential_palette = px.colors.sequential.Viridis

    def create_3d_price_surface(self, df):
        """3D поверхность цен по районам и типам недвижимости"""
        try:
            pivot_data = df.pivot_table(
                values='price_per_sqm',
                index='district',
                columns='property_type',
                aggfunc='mean'
            ).fillna(0)

            fig = go.Figure(data=[go.Surface(z=pivot_data.values)])

            fig.update_layout(
                title='3D Анализ цен за м² по районам и типам недвижимости',
                scene=dict(
                    xaxis_title='Тип недвижимости',
                    yaxis_title='Район',
                    zaxis_title='Цена за м² (руб)',
                    camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
                ),
                width=1000,
                height=700
            )

            return fig
        except Exception as e:
            logger.error(f"Error creating 3D surface: {str(e)}")
            return self._create_error_plot("Ошибка создания 3D графика")

    def create_interactive_dashboard(self, df):
        """Интерактивная дашборд-панель"""
        try:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Распределение цен по районам',
                    'Динамика цен по времени',
                    'Соотношение цена/площадь',
                    'Тепловая карта корреляций'
                ),
                specs=[
                    [{"type": "box"}, {"type": "scatter"}],
                    [{"type": "scatter"}, {"type": "heatmap"}]
                ]
            )

            # Боксплот по районам
            for i, district in enumerate(df['district'].unique()[:5]):  # Ограничим количество районов
                district_data = df[df['district'] == district]['price_per_sqm']
                fig.add_trace(
                    go.Box(y=district_data, name=district, marker_color=self.color_palette[i]),
                    row=1, col=1
                )

            # Линейный график динамики (если есть данные по времени)
            if 'completion_year' in df.columns:
                timeline_data = df.groupby(['completion_year', 'district'])['price_per_sqm'].mean().reset_index()
                for i, district in enumerate(df['district'].unique()[:3]):
                    district_timeline = timeline_data[timeline_data['district'] == district]
                    fig.add_trace(
                        go.Scatter(
                            x=district_timeline['completion_year'],
                            y=district_timeline['price_per_sqm'],
                            name=district, mode='lines+markers'
                        ),
                        row=1, col=2
                    )

            # Scatter plot цена/площадь
            fig.add_trace(
                go.Scatter(
                    x=df['total_area'],
                    y=df['price'],
                    mode='markers',
                    marker=dict(
                        color=df['price_per_sqm'],
                        colorscale='Viridis',
                        showscale=True,
                        size=8,
                        opacity=0.7
                    ),
                    text=df['district'],
                    hovertemplate=(
                        "<b>Площадь:</b> %{x} м²<br>"
                        "<b>Цена:</b> %{y:,.0f} руб<br>"
                        "<b>Район:</b> %{text}<br>"
                        "<b>Цена за м²:</b> %{marker.color:,.0f} руб"
                    )
                ),
                row=2, col=1
            )

            # Тепловая карта корреляций
            numeric_cols = ['price', 'price_per_sqm', 'total_area', 'rooms', 'floor', 'total_floors']
            numeric_cols = [col for col in numeric_cols if col in df.columns]

            if len(numeric_cols) > 1:
                correlation_matrix = df[numeric_cols].corr()
                fig.add_trace(
                    go.Heatmap(
                        z=correlation_matrix.values,
                        x=correlation_matrix.columns,
                        y=correlation_matrix.columns,
                        colorscale='RdBu',
                        zmid=0
                    ),
                    row=2, col=2
                )

            fig.update_layout(height=800, showlegend=True, title_text="Комплексный анализ недвижимости")
            return fig
        except Exception as e:
            logger.error(f"Error creating dashboard: {str(e)}")
            return self._create_error_plot("Ошибка создания дашборда")

    def create_sunburst_chart(self, df):
        """Sunburst chart для иерархического отображения"""
        try:
            # Проверяем наличие необходимых колонок
            required_columns = ['district', 'property_class', 'house_type', 'price', 'price_per_sqm']
            if not all(col in df.columns for col in required_columns):
                return self._create_error_plot("Недостаточно данных для Sunburst диаграммы")

            fig = px.sunburst(
                df,
                path=['district', 'property_class', 'house_type'],
                values='price',
                color='price_per_sqm',
                color_continuous_scale='thermal',
                title='Иерархия недвижимости по цене'
            )
            fig.update_layout(width=800, height=600)
            return fig
        except Exception as e:
            logger.error(f"Error creating sunburst: {str(e)}")
            return self._create_error_plot("Ошибка создания Sunburst диаграммы")

    def create_animated_timeline(self, df):
        """Анимированная временная шкала"""
        try:
            if 'completion_year' not in df.columns:
                return self._create_error_plot("Нет данных по годам для анимации")

            fig = px.scatter(
                df,
                x="total_area",
                y="price",
                animation_frame="completion_year",
                animation_group="district",
                size="price_per_sqm",
                color="district",
                hover_name="developer",
                size_max=55,
                range_x=[df['total_area'].min(), df['total_area'].max()],
                range_y=[df['price'].min(), df['price'].max()],
                title="Эволюция рынка недвижимости по годам"
            )
            return fig
        except Exception as e:
            logger.error(f"Error creating animated timeline: {str(e)}")
            return self._create_error_plot("Ошибка создания анимированного графика")

    def _create_error_plot(self, message):
        """Создает график с сообщением об ошибке"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16, color="red")
        )
        fig.update_layout(
            title="Ошибка визуализации",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        return fig


# Инициализируем визуализатор
advanced_visualizer = AdvancedVisualizer()


def create_interactive_dashboard(df):
    """Создание комплексного интерактивного дашборда"""
    try:
        # 1. Основные метрики
        metrics_fig = go.Figure()

        metrics_fig.add_trace(go.Indicator(
            mode="number+delta",
            value=df['price_per_sqm'].mean(),
            title={"text": "Средняя цена м²"},
            delta={'reference': df['price_per_sqm'].median(), 'relative': True},
            domain={'row': 0, 'column': 0}
        ))

        metrics_fig.add_trace(go.Indicator(
            mode="number",
            value=len(df),
            title={"text": "Всего объектов"},
            domain={'row': 0, 'column': 1}
        ))

        metrics_fig.add_trace(go.Indicator(
            mode="number",
            value=df['developer'].nunique(),
            title={"text": "Застройщиков"},
            domain={'row': 0, 'column': 2}
        ))

        metrics_fig.update_layout(
            grid={'rows': 1, 'columns': 3, 'pattern': "independent"},
            height=200
        )

        # 2. Распределение цен с violin plot
        violin_fig = px.violin(
            df,
            y='price_per_sqm',
            x='district',
            color='district',
            box=True,
            points="all",
            title="Распределение цен по районам"
        )

        # 3. Трехмерный scatter plot
        scatter_3d = px.scatter_3d(
            df.head(100),  # Ограничиваем для производительности
            x='total_area',
            y='price_per_sqm',
            z='rooms',
            color='district',
            size='price',
            hover_name='developer',
            title="3D Анализ: Площадь-Цена-Комнаты"
        )

        # 4. Sunburst chart
        sunburst_fig = px.sunburst(
            df,
            path=['district', 'property_class', 'house_type'],
            values='price',
            color='price_per_sqm',
            title="Иерархия недвижимости"
        )

        return {
            'metrics': metrics_fig.to_html(full_html=False),
            'violin': violin_fig.to_html(full_html=False),
            'scatter_3d': scatter_3d.to_html(full_html=False),
            'sunburst': sunburst_fig.to_html(full_html=False)
        }
    except Exception as e:
        logger.error(f"Error creating interactive dashboard: {str(e)}")
        return {
            'metrics': '<div class="alert alert-danger">Ошибка создания метрик</div>',
            'violin': '<div class="alert alert-danger">Ошибка создания violin plot</div>',
            'scatter_3d': '<div class="alert alert-danger">Ошибка создания 3D графика</div>',
            'sunburst': '<div class="alert alert-danger">Ошибка создания sunburst</div>'
        }


@app.route('/advanced_dashboard')
def advanced_dashboard():
    """Продвинутый дашборд с улучшенной визуализацией"""
    try:
        # Получаем данные (замените на ваш реальный источник данных)
        df = generate_khanty_mansiysk_real_estate_data(500)  # Пример данных

        # Создаем все типы визуализаций
        dashboard_plots = create_interactive_dashboard(df)
        sunburst_chart = advanced_visualizer.create_sunburst_chart(df)
        surface_3d = advanced_visualizer.create_3d_price_surface(df)

        dashboard_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Продвинутая аналитика недвижимости</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <style>
                .dashboard-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
                    gap: 20px;
                    padding: 20px;
                }
                .chart-container {
                    background: white;
                    border-radius: 10px;
                    padding: 15px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                    margin-bottom: 20px;
                }
                .dark-theme {
                    background: #1e1e1e;
                    color: white;
                }
                .metric-card {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    border-radius: 10px;
                    padding: 20px;
                    margin: 10px;
                    text-align: center;
                }
                .navbar-brand {
                    font-weight: bold;
                    font-size: 1.5rem;
                }
            </style>
        </head>
        <body class="dark-theme">
            <nav class="navbar navbar-dark bg-dark">
                <div class="container-fluid">
                    <span class="navbar-brand mb-0 h1">🏠 Продвинутая аналитика недвижимости</span>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">← На главную</a>
                    </div>
                </div>
            </nav>

            <div class="container-fluid mt-3">
                <!-- Быстрые метрики -->
                <div class="row mb-4">
                    <div class="col-md-3">
                        <div class="metric-card">
                            <h5>📊 Средняя цена</h5>
                            <h3>{{ "%.0f"|format(avg_price) }} ₽/м²</h3>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="metric-card">
                            <h5>🏘️ Объектов</h5>
                            <h3>{{ total_properties }}</h3>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="metric-card">
                            <h5>🏢 Застройщиков</h5>
                            <h3>{{ developers_count }}</h3>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="metric-card">
                            <h5>📈 Рост цен</h5>
                            <h3>+{{ growth_rate }}%</h3>
                        </div>
                    </div>
                </div>

                <!-- Основные графики -->
                <div class="dashboard-grid">
                    <div class="chart-container">
                        <h5>📈 Ключевые метрики</h5>
                        {{ dashboard_plots.metrics|safe }}
                    </div>
                    <div class="chart-container">
                        <h5>🎻 Распределение цен</h5>
                        {{ dashboard_plots.violin|safe }}
                    </div>
                    <div class="chart-container">
                        <h5>🔮 3D Анализ</h5>
                        {{ dashboard_plots.scatter_3d|safe }}
                    </div>
                    <div class="chart-container">
                        <h5>📊 Иерархия объектов</h5>
                        {{ dashboard_plots.sunburst|safe }}
                    </div>
                    {% if surface_3d %}
                    <div class="chart-container">
                        <h5>🌋 3D Поверхность цен</h5>
                        {{ surface_3d|safe }}
                    </div>
                    {% endif %}
                </div>

                <!-- Дополнительная информация -->
                <div class="row mt-4">
                    <div class="col-12">
                        <div class="chart-container">
                            <h5>📋 Статистика по данным</h5>
                            <div class="table-responsive">
                                {{ stats_table|safe }}
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <script>
                // Автоматическое обновление размеров графиков при изменении окна
                window.addEventListener('resize', function() {
                    Plotly.Plots.resize(document.getElementById('metrics'));
                });
            </script>
        </body>
        </html>
        """

        # Статистика для таблицы
        stats_table = df.describe().round(2).to_html(classes='table table-striped table-dark')

        return render_template_string(
            dashboard_html,
            dashboard_plots=dashboard_plots,
            surface_3d=surface_3d.to_html(full_html=False) if hasattr(surface_3d, 'to_html') else None,
            avg_price=df['price_per_sqm'].mean(),
            total_properties=len(df),
            developers_count=df['developer'].nunique(),
            growth_rate=12.5,
            stats_table=stats_table
        )

    except Exception as e:
        logger.error(f"Error in advanced_dashboard: {str(e)}")
        return f"<h1>Ошибка при создании дашборда: {str(e)}</h1>"


@app.route('/advanced_visualizations')
def advanced_visualizations():
    """Страница с расширенными визуализациями"""
    try:
        df = generate_khanty_mansiysk_real_estate_data(300)

        # Создаем различные визуализации
        sunburst = advanced_visualizer.create_sunburst_chart(df)
        animated = advanced_visualizer.create_animated_timeline(df)
        dashboard = advanced_visualizer.create_interactive_dashboard(df)

        visualizations_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Расширенные визуализации</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-dark bg-dark">
                <div class="container-fluid">
                    <span class="navbar-brand">📊 Расширенные визуализации</span>
                    <a href="/advanced_dashboard" class="btn btn-outline-light">Дашборд</a>
                </div>
            </nav>

            <div class="container mt-4">
                <div class="row">
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h5>Sunburst Диаграмма</h5>
                            </div>
                            <div class="card-body">
                                {{ sunburst|safe }}
                            </div>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h5>Анимированная шкала</h5>
                            </div>
                            <div class="card-body">
                                {{ animated|safe }}
                            </div>
                        </div>
                    </div>
                </div>
                <div class="row mt-4">
                    <div class="col-12">
                        <div class="card">
                            <div class="card-header">
                                <h5>Интерактивный дашборд</h5>
                            </div>
                            <div class="card-body">
                                {{ dashboard|safe }}
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """

        return render_template_string(
            visualizations_html,
            sunburst=sunburst.to_html(full_html=False),
            animated=animated.to_html(full_html=False),
            dashboard=dashboard.to_html(full_html=False)
        )

    except Exception as e:
        return f"<h1>Ошибка: {str(e)}</h1>"

    def generate_khanty_mansiysk_real_estate_data(num_samples=500):
        """Генерация тестовых данных"""
        np.random.seed(42)

        developers = ['Сибнефтестрой', 'Югра-Дом', 'Северный Город', 'Тюменьстрой']
        districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
        property_classes = ['Эконом', 'Комфорт', 'Бизнес']
        house_types = ['Монолитный', 'Панельный', 'Кирпичный']

        data = []
        for i in range(num_samples):
            data.append({
                'id': i,
                'developer': np.random.choice(developers),
                'district': np.random.choice(districts),
                'property_class': np.random.choice(property_classes),
                'house_type': np.random.choice(house_types),
                'completion_year': np.random.randint(2023, 2027),
                'total_area': np.random.uniform(30, 120),
                'rooms': np.random.choice([1, 2, 3, 4]),
                'floor': np.random.randint(1, 25),
                'total_floors': np.random.randint(5, 25),
                'price': np.random.uniform(2000000, 15000000),
                'price_per_sqm': np.random.uniform(50000, 150000)
            })

        return pd.DataFrame(data)

    @app.route('/')
    def main():
        """Главная страница с ссылками на визуализации"""
        main_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Анализ недвижимости</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-dark bg-dark">
                <div class="container-fluid">
                    <span class="navbar-brand mb-0 h1">🏠 Анализ недвижимости Ханты-Мансийска</span>
                </div>
            </nav>

            <div class="container mt-5">
                <div class="row">
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-body text-center">
                                <h5 class="card-title">📊 Продвинутый дашборд</h5>
                                <p class="card-text">Комплексная аналитика с интерактивными графиками</p>
                                <a href="/advanced_dashboard" class="btn btn-primary">Открыть дашборд</a>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-body text-center">
                                <h5 class="card-title">🎨 Расширенные визуализации</h5>
                                <p class="card-text">3D графики, анимации и интерактивные диаграммы</p>
                                <a href="/advanced_visualizations" class="btn btn-success">Смотреть визуализации</a>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
        return render_template_string(main_html)

    if __name__ == '__main__':
        app.run(debug=True, host='0.0.0.0', port=5000)
