from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import pandas as pd
import numpy as np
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

warnings.filterwarnings('ignore')

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///real_estate.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Инициализация расширений
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


# Модели базы данных
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    api_key = db.Column(db.String(120), unique=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Property(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    external_id = db.Column(db.String(100), unique=True)
    source = db.Column(db.String(50))
    district = db.Column(db.String(100))
    property_type = db.Column(db.String(50))
    price = db.Column(db.Float)
    area = db.Column(db.Float)
    rooms = db.Column(db.Integer)
    floor = db.Column(db.Integer)
    total_floors = db.Column(db.Integer)
    year_built = db.Column(db.Integer)
    price_per_m2 = db.Column(db.Float)
    address = db.Column(db.String(200))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    description = db.Column(db.Text)
    url = db.Column(db.String(300))
    parsed_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)


class PriceHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    district = db.Column(db.String(100))
    property_type = db.Column(db.String(50))
    price_per_m2 = db.Column(db.Float)
    date = db.Column(db.Date)
    source = db.Column(db.String(50))


class APILog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    endpoint = db.Column(db.String(100))
    parameters = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)


class FavoriteProperty(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    property_id = db.Column(db.String(100))
    property_data = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Notification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    type = db.Column(db.String(50))
    title = db.Column(db.String(200))
    message = db.Column(db.Text)
    is_read = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# Создание таблиц
with app.app_context():
    db.create_all()


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Конфигурация API ключей
API_KEYS = {
    'cian': os.getenv('CIAN_API_KEY', 'demo-cian-api-key'),
    'avito': os.getenv('AVITO_API_KEY', 'demo-avito-api-key'),
    'yandex_realty': os.getenv('YANDEX_REALTY_API_KEY', 'demo-yandex-key'),
    'domclick': os.getenv('DOMCLICK_API_KEY', 'demo-domclick-key')
}


# Декоратор для аутентификации API
def api_key_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key') or request.args.get('api_key')
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        user = User.query.filter_by(api_key=api_key).first()
        if not user:
            return jsonify({'error': 'Invalid API key'}), 401
        log_entry = APILog(
            user_id=user.id,
            endpoint=request.endpoint,
            parameters=str(request.args)
        )
        db.session.add(log_entry)
        db.session.commit()
        return f(*args, **kwargs)

    return decorated_function


# Модель прогнозирования цен
class PricePredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False

    def prepare_features(self, historical_data):
        df = pd.DataFrame(historical_data)
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        district_dummies = pd.get_dummies(df['district'], prefix='district')
        df = pd.concat([df, district_dummies], axis=1)
        return df

    def train(self, historical_data):
        df = self.prepare_features(historical_data)
        features = ['year', 'month', 'quarter'] + \
                   [col for col in df.columns if col.startswith('district_')]
        X = df[features]
        y = df['price_per_m2']
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        y_pred = self.model.predict(X_scaled)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        return mse, r2

    def predict(self, future_dates, districts):
        if not self.is_trained:
            raise ValueError("Модель не обучена")
        predictions = []
        for date in future_dates:
            for district in districts:
                features = {
                    'year': date.year,
                    'month': date.month,
                    'quarter': (date.month - 1) // 3 + 1
                }
                district_list = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
                for d in district_list:
                    features[f'district_{d}'] = 1 if d == district else 0
                feature_df = pd.DataFrame([features])
                for col in self.scaler.feature_names_in_:
                    if col not in feature_df.columns:
                        feature_df[col] = 0
                feature_df = feature_df[self.scaler.feature_names_in_]
                X_scaled = self.scaler.transform(feature_df)
                predicted_price = self.model.predict(X_scaled)[0]
                predictions.append({
                    'date': date,
                    'district': district,
                    'predicted_price': max(0, predicted_price)
                })
        return pd.DataFrame(predictions)


# Класс для улучшенной визуализации
class AdvancedVisualizer:
    def __init__(self):
        self.color_palette = px.colors.qualitative.Bold
        self.sequential_palette = px.colors.sequential.Viridis

    def create_3d_price_surface(self, df):
        """3D поверхность цен по районам и типам недвижимости"""
        try:
            pivot_data = df.pivot_table(
                values='price_per_m2',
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
            for i, district in enumerate(df['district'].unique()[:5]):
                district_data = df[df['district'] == district]['price_per_m2']
                fig.add_trace(
                    go.Box(y=district_data, name=district, marker_color=self.color_palette[i]),
                    row=1, col=1
                )

            # Scatter plot цена/площадь
            fig.add_trace(
                go.Scatter(
                    x=df['area'],
                    y=df['price'],
                    mode='markers',
                    marker=dict(
                        color=df['price_per_m2'],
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
            numeric_cols = ['price', 'price_per_m2', 'area', 'rooms', 'floor', 'total_floors']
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
            fig = px.sunburst(
                df,
                path=['district', 'property_type'],
                values='price',
                color='price_per_m2',
                color_continuous_scale='thermal',
                title='Иерархия недвижимости по цене'
            )
            fig.update_layout(width=800, height=600)
            return fig
        except Exception as e:
            logger.error(f"Error creating sunburst: {str(e)}")
            return self._create_error_plot("Ошибка создания Sunburst диаграммы")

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


# Основной класс для работы с недвижимостью
class RealEstateManager:
    def __init__(self):
        self.districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
        self.price_predictor = PricePredictor()
        self.advanced_visualizer = AdvancedVisualizer()

        # Координаты для Ханты-Мансийска
        self.district_coordinates = {
            'Центральный': {'lat': 61.003, 'lon': 69.002, 'radius': 0.01},
            'Восточный': {'lat': 61.005, 'lon': 69.052, 'radius': 0.015},
            'Западный': {'lat': 61.003, 'lon': 68.952, 'radius': 0.012},
            'Северный': {'lat': 61.023, 'lon': 69.002, 'radius': 0.01},
            'Южный': {'lat': 60.983, 'lon': 69.002, 'radius': 0.01}
        }

        self.landmarks = {
            'Археопарк': [61.0175, 69.0010],
            'Биатлонный центр': [60.9910, 69.0210],
            'Технопарк': [61.0020, 69.0520],
            'Аэропорт': [61.0280, 69.0860],
            'Речной порт': [60.9970, 68.9650],
            'Югорский университет': [61.0080, 69.0380],
            'Центральная площадь': [61.0035, 69.0015]
        }

    def get_sample_properties(self, **filters):
        np.random.seed(42)
        properties = []
        property_types = ['квартира', 'дом', 'коммерция']

        for i in range(100):
            district = np.random.choice(self.districts)
            prop_type = np.random.choice(property_types)

            # Генерация координат в пределах района
            district_coords = self.district_coordinates[district]
            lat = district_coords['lat'] + np.random.uniform(-district_coords['radius'], district_coords['radius'])
            lon = district_coords['lon'] + np.random.uniform(-district_coords['radius'], district_coords['radius'])

            if prop_type == 'квартира':
                rooms = np.random.choice([1, 2, 3, 4])
                area = np.random.uniform(30, 120)
                floor = np.random.randint(1, 25)
                total_floors = np.random.randint(5, 25)
                year_built = np.random.randint(1990, 2023)
                base_prices = {
                    'Центральный': 120000,
                    'Восточный': 90000,
                    'Западный': 85000,
                    'Северный': 80000,
                    'Южный': 95000
                }
                price_per_m2 = base_prices[district] * np.random.uniform(0.8, 1.2)
                price = int(area * price_per_m2)

            elif prop_type == 'дом':
                area = np.random.uniform(80, 300)
                year_built = np.random.randint(1980, 2023)
                base_prices = {
                    'Центральный': 150000,
                    'Восточный': 110000,
                    'Западный': 100000,
                    'Северный': 90000,
                    'Южный': 120000
                }
                price_per_m2 = base_prices[district] * np.random.uniform(0.7, 1.3)
                price = int(area * price_per_m2)
                rooms = np.random.randint(3, 8)
                floor = 1
                total_floors = 1

            else:
                area = np.random.uniform(50, 500)
                base_prices = {
                    'Центральный': 180000,
                    'Восточный': 130000,
                    'Западный': 120000,
                    'Северный': 100000,
                    'Южный': 140000
                }
                price_per_m2 = base_prices[district] * np.random.uniform(0.6, 1.4)
                price = int(area * price_per_m2)
                rooms = 0
                floor = np.random.randint(1, 10)
                total_floors = np.random.randint(5, 15)
                year_built = np.random.randint(1995, 2023)

            property_data = {
                'id': i,
                'external_id': f'sample_{i}',
                'source': 'sample',
                'district': district,
                'property_type': prop_type,
                'price': price,
                'area': round(area, 1),
                'rooms': rooms,
                'floor': floor,
                'total_floors': total_floors,
                'year_built': year_built,
                'price_per_m2': int(price / area),
                'address': f'{district} район, ул. Примерная, д. {i + 1}',
                'description': f'{prop_type} в {district} районе',
                'latitude': lat,
                'longitude': lon,
                'url': f'https://example.com/property/{i}'
            }

            if filters.get('district') and property_data['district'] != filters['district']:
                continue
            if filters.get('property_type') and property_data['property_type'] != filters['property_type']:
                continue
            if filters.get('rooms') and property_data['rooms'] != filters['rooms']:
                continue
            if filters.get('price_min') and property_data['price'] < filters['price_min']:
                continue
            if filters.get('price_max') and property_data['price'] > filters['price_max']:
                continue
            if filters.get('area_min') and property_data['area'] < filters['area_min']:
                continue

            properties.append(property_data)

        return properties

    def get_historical_prices(self, district=None, property_type='квартира'):
        dates = pd.date_range(start='2020-01-01', end=datetime.now(), freq='M')
        historical_data = []
        base_prices_2020 = {
            'Центральный': 80000, 'Восточный': 60000, 'Западный': 55000,
            'Северный': 50000, 'Южный': 65000
        }

        for date in dates:
            year_factor = 1 + (date.year - 2020) * 0.08
            month_variation = np.random.uniform(0.95, 1.05)

            for district_name in self.districts:
                if district and district_name != district:
                    continue
                base_price = base_prices_2020[district_name] * year_factor * month_variation
                price_per_m2 = int(base_price)
                historical_data.append({
                    'date': date,
                    'district': district_name,
                    'price_per_m2': price_per_m2,
                    'type': property_type
                })

        return historical_data


# Инициализация менеджера
real_estate_manager = RealEstateManager()


# Функции для визуализации
def create_main_plots():
    properties = real_estate_manager.get_sample_properties()
    df = pd.DataFrame(properties)
    price_fig = px.box(
        df,
        x='property_type',
        y='price',
        title='Распределение цен по типам недвижимости',
        labels={'property_type': 'Тип недвижимости', 'price': 'Цена (руб)'}
    )
    district_avg = df.groupby('district')['price_per_m2'].mean().reset_index()
    district_fig = px.bar(
        district_avg,
        x='district',
        y='price_per_m2',
        title='Средняя цена за м² по районам',
        labels={'district': 'Район', 'price_per_m2': 'Цена за м² (руб)'},
        color='price_per_m2'
    )
    return {
        'price_distribution': price_fig.to_html(full_html=False, include_plotlyjs=False),
        'district_comparison': district_fig.to_html(full_html=False, include_plotlyjs=False)
    }


def create_enhanced_price_map(properties):
    """Создание улучшенной карты Plotly с дополнительной информацией"""
    if not properties:
        return "<div class='alert alert-warning'>Нет данных для отображения</div>"

    df = pd.DataFrame(properties)

    # Создаем подписи для hover
    df['hover_info'] = df.apply(
        lambda x: f"<b>{x['property_type'].title()} • {x['rooms']} комн.</b><br>"
                  f"Цена: {x['price']:,.0f} руб<br>"
                  f"Площадь: {x['area']} м²<br>"
                  f"Цена за м²: {x['price_per_m2']:,.0f} руб<br>"
                  f"Район: {x['district']}<br>"
                  f"Адрес: {x['address']}",
        axis=1
    )

    fig = px.scatter_mapbox(
        df,
        lat="latitude",
        lon="longitude",
        color="price",
        size="area",
        hover_name="hover_info",
        color_continuous_scale="viridis",
        zoom=10,
        height=600,
        title="<b>Карта цен на недвижимость в Ханты-Мансийске</b>",
        labels={"price": "Цена (руб)"}
    )

    # Настройка внешнего вида
    fig.update_layout(
        mapbox_style="open-street-map",
        margin={"r": 0, "t": 50, "l": 0, "b": 0},
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12),
        title_x=0.5,
        title_font_size=20
    )

    # Настройка цветовой шкалы
    fig.update_coloraxes(
        colorbar_title="Цена, руб",
        colorbar_tickformat=",d"
    )

    return fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        config={
            'displayModeBar': True,
            'scrollZoom': True,
            'modeBarButtonsToAdd': ['resetViewMapbox']
        }
    )


def convert_to_serializable(obj):
    """Конвертирует объект в сериализуемый формат для JSON"""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    elif isinstance(obj, (dict,)):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list,)):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj


# HTML шаблоны
main_html = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Анализ недвижимости Ханты-Мансийска</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; background-color: #f8f9fa; }
        .dashboard-container { padding: 20px; }
        .plot-card { margin-bottom: 20px; }
        .navbar { margin-bottom: 20px; }
        .nav-link.active { font-weight: bold; }
        .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .map-link { text-decoration: none; color: #0d6efd; }
        .map-link:hover { color: #0a58ca; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
        <div class="container-fluid">
            <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
            <div class="navbar-nav">
                <a class="nav-link {% if active_page == 'main' %}active{% endif %}" href="/">Главная</a>
                <a class="nav-link {% if active_page == 'search' %}active{% endif %}" href="/search">Поиск</a>
                <a class="nav-link {% if active_page == 'plotly_map' %}active{% endif %}" href="/plotly_map">Карта Plotly</a>
                <a class="nav-link {% if active_page == 'yandex_map' %}active{% endif %}" href="/yandex_map">Яндекс Карта</a>
                <a class="nav-link {% if active_page == 'forecast' %}active{% endif %}" href="/forecast">Прогноз</a>
                <a class="nav-link {% if active_page == 'history' %}active{% endif %}" href="/history">История цен</a>
                <a class="nav-link {% if active_page == 'advanced' %}active{% endif %}" href="/advanced_dashboard">Расширенная аналитика</a>
                <a class="nav-link {% if active_page == 'api' %}active{% endif %}" href="/api_docs">API</a>
            </div>
        </div>
    </nav>

    <div class="container dashboard-container">
        <div class="row mb-4">
            <div class="col-12">
                <h1 class="text-center">Анализ рынка недвижимости Ханты-Мансийска</h1>
                <p class="text-center text-muted">Статистический анализ и сравнение объектов недвижимости</p>
            </div>
        </div>

        <!-- Быстрые ссылки на карты -->
        <div class="row mb-4">
            <div class="col-md-4">
                <div class="card text-center">
                    <div class="card-body">
                        <h5 class="card-title">🗺️ Карта Plotly</h5>
                        <p class="card-text">Интерактивная визуализация объектов недвижимости</p>
                        <a href="/plotly_map" class="btn btn-primary">Открыть карту</a>
                    </div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="card text-center">
                    <div class="card-body">
                        <h5 class="card-title">📍 Яндекс Карта</h5>
                        <p class="card-text">Объекты на реальной карте с фильтрацией</p>
                        <a href="/yandex_map" class="btn btn-success">Открыть карту</a>
                    </div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="card text-center">
                    <div class="card-body">
                        <h5 class="card-title">📊 Расширенная аналитика</h5>
                        <p class="card-text">3D графики и интерактивные дашборды</p>
                        <a href="/advanced_dashboard" class="btn btn-info">Открыть аналитику</a>
                    </div>
                </div>
            </div>
        </div>

        <!-- Статистические карточки -->
        <div class="row mb-4">
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Средняя цена квартиры</h5>
                        <h3>6.2 млн ₽</h3>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Средняя цена дома</h5>
                        <h3>8.5 млн ₽</h3>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Коммерческая</h5>
                        <h3>15.3 млн ₽</h3>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Рост цен</h5>
                        <h3>+12%</h3>
                    </div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header bg-primary text-white">
                        <h5>Распределение цен по типам</h5>
                    </div>
                    <div class="card-body">
                        <div id="priceDistribution">{{ plots.price_distribution|safe }}</div>
                        <div class="text-center mt-2">
                            <a href="/plotly_map" class="map-link">📊 Посмотреть на карте →</a>
                        </div>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header bg-success text-white">
                        <h5>Сравнение районов</h5>
                    </div>
                    <div class="card-body">
                        <div id="districtComparison">{{ plots.district_comparison|safe }}</div>
                        <div class="text-center mt-2">
                            <a href="/plotly_map" class="map-link">🗺️ Открыть карту районов →</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="row mt-4">
            <div class="col-12">
                <div class="card">
                    <div class="card-header bg-info text-white">
                        <h5>🚀 Быстрый доступ</h5>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-2">
                                <a href="/search" class="btn btn-outline-primary w-100 mb-2">Поиск</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/plotly_map" class="btn btn-outline-success w-100 mb-2">Plotly Карта</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/yandex_map" class="btn btn-outline-warning w-100 mb-2">Яндекс Карта</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/forecast" class="btn btn-outline-info w-100 mb-2">Прогноз</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/history" class="btn btn-outline-dark w-100 mb-2">История</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/register" class="btn btn-outline-secondary w-100 mb-2">Регистрация</a>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""


# МАРШРУТЫ FLASK

@app.route('/')
def main():
    plots = create_main_plots()
    return render_template_string(main_html, active_page='main', plots=plots)


@app.route('/plotly_map')
def plotly_map():
    """Отдельная страница с картой Plotly"""
    properties = real_estate_manager.get_sample_properties()[:100]
    map_plot = create_enhanced_price_map(properties)

    # Статистика для отображения
    if properties:
        prices = [p['price'] for p in properties]
        districts = set(p['district'] for p in properties)
        properties_count = len(properties)
        min_price = "%.1f" % (min(prices) / 1000000)
        max_price = "%.1f" % (max(prices) / 1000000)
        districts_count = len(districts)
        avg_price = "%.1f" % (sum(prices) / len(prices) / 1000000)
    else:
        properties_count = 0
        min_price = 0
        max_price = 0
        districts_count = 0
        avg_price = 0

    plotly_map_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Карта Plotly - Недвижимость Ханты-Мансийска</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            .map-container { margin-bottom: 30px; }
            .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
            .info-card { border-left: 4px solid #0d6efd; }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link" href="/search">Поиск</a>
                    <a class="nav-link active" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link" href="/forecast">Прогноз</a>
                    <a class="nav-link" href="/history">История</a>
                    <a class="nav-link" href="/advanced_dashboard">Расширенная аналитика</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <div class="row mb-4">
                <div class="col-12">
                    <h1 class="text-center">🗺️ Интерактивная карта недвижимости</h1>
                    <p class="text-center text-muted">Визуализация объектов недвижимости Ханты-Мансийска на карте Plotly</p>
                </div>
            </div>

            <!-- Статистика -->
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Объектов на карте</h5>
                            <h3>{{ properties_count }}</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Средняя цена</h5>
                            <h3>{{ avg_price }} млн ₽</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Диапазон цен</h5>
                            <h3>{{ min_price }} - {{ max_price }} млн ₽</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Районов</h5>
                            <h3>{{ districts_count }}/5</h3>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Карта -->
            <div class="card map-container">
                <div class="card-header bg-primary text-white">
                    <h4 class="mb-0">Карта цен на недвижимость в Ханты-Мансийске</h4>
                </div>
                <div class="card-body">
                    {{ map_plot|safe }}
                </div>
            </div>

            <!-- Информация о карте -->
            <div class="row">
                <div class="col-md-6">
                    <div class="card info-card">
                        <div class="card-header">
                            <h5>📊 Как читать карту</h5>
                        </div>
                        <div class="card-body">
                            <ul>
                                <li><strong>Цвет точек</strong> показывает цену объекта</li>
                                <li><strong>Размер точек</strong> соответствует площади</li>
                                <li><strong>Синий</strong> - низкая цена</li>
                                <li><strong>Зеленый</strong> - средняя цена</li>
                                <li><strong>Красный</strong> - высокая цена</li>
                            </ul>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card info-card">
                        <div class="card-header">
                            <h5>🔧 Управление картой</h5>
                        </div>
                        <div class="card-body">
                            <ul>
                                <li><strong>Наведите курсор</strong> на точку для информации</li>
                                <li><strong>Масштабируйте</strong> колесом мыши</li>
                                <li><strong>Перетаскивайте</strong> карту для навигации</li>
                                <li><strong>Используйте фильтры</strong> для поиска объектов</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """

    return render_template_string(
        plotly_map_html,
        map_plot=map_plot,
        properties_count=properties_count,
        min_price=min_price,
        max_price=max_price,
        districts_count=districts_count,
        avg_price=avg_price
    )


@app.route('/advanced_dashboard')
def advanced_dashboard():
    """Продвинутый дашборд с улучшенной визуализацией"""
    try:
        df = pd.DataFrame(real_estate_manager.get_sample_properties())

        # Создаем улучшенные визуализации
        sunburst_chart = real_estate_manager.advanced_visualizer.create_sunburst_chart(df)
        dashboard_plot = real_estate_manager.advanced_visualizer.create_interactive_dashboard(df)
        surface_3d = real_estate_manager.advanced_visualizer.create_3d_price_surface(df)

        dashboard_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Расширенная аналитика недвижимости</title>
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
            </style>
        </head>
        <body class="dark-theme">
            <nav class="navbar navbar-dark bg-dark">
                <div class="container-fluid">
                    <span class="navbar-brand mb-0 h1">📊 Расширенная аналитика недвижимости</span>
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
                            <h5>📍 Районов</h5>
                            <h3>{{ districts_count }}</h3>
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
                        <h5>📊 Интерактивный дашборд</h5>
                        {{ dashboard_plot|safe }}
                    </div>
                    <div class="chart-container">
                        <h5>🔮 3D Анализ цен</h5>
                        {{ surface_3d|safe }}
                    </div>
                    <div class="chart-container">
                        <h5>📈 Иерархия объектов</h5>
                        {{ sunburst|safe }}
                    </div>
                </div>
            </div>
        </body>
        </html>
        """

        return render_template_string(
            dashboard_html,
            dashboard_plot=dashboard_plot.to_html(full_html=False),
            surface_3d=surface_3d.to_html(full_html=False),
            sunburst=sunburst_chart.to_html(full_html=False),
            avg_price=df['price_per_m2'].mean(),
            total_properties=len(df),
            districts_count=df['district'].nunique(),
            growth_rate=12.5
        )

    except Exception as e:
        logger.error(f"Error in advanced_dashboard: {str(e)}")
        return f"<h1>Ошибка при создании дашборда: {str(e)}</h1>"


# Остальные маршруты (yandex_map, search, forecast, history, api_docs, register, login и т.д.)
# ... (добавьте остальные маршруты из предыдущего кода)

if __name__ == '__main__':
    with app.app_context():
        if not User.query.first():
            test_user = User(
                username='admin',
                email='admin@example.com',
                password_hash=bcrypt.generate_password_hash('admin123').decode('utf-8'),
                api_key=jwt.encode({
                    'username': 'admin',
                    'exp': datetime.utcnow() + timedelta(days=365)
                }, app.config['SECRET_KEY'], algorithm='HS256')
            )
            db.session.add(test_user)
            db.session.commit()
            print("Created test user: admin / admin123")

    app.run(debug=True, host='0.0.0.0', port=5000)