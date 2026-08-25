from flask import Flask, render_template_string
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

app = Flask(__name__)


class RealEstateManager:
    def __init__(self):
        self.districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']

        # Координаты для Ханты-Мансийска
        self.district_coordinates = {
            'Центральный': {'lat': 61.003, 'lon': 69.002, 'radius': 0.01},
            'Восточный': {'lat': 61.005, 'lon': 69.052, 'radius': 0.015},
            'Западный': {'lat': 61.003, 'lon': 68.952, 'radius': 0.012},
            'Северный': {'lat': 61.023, 'lon': 69.002, 'radius': 0.01},
            'Южный': {'lat': 60.983, 'lon': 69.002, 'radius': 0.01}
        }

    def get_sample_properties(self):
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
                'longitude': lon
            }

            properties.append(property_data)

        return properties


# Инициализация менеджера
real_estate_manager = RealEstateManager()


def create_enhanced_price_map(properties):
    """Создание улучшенной карты Plotly с объектами недвижимости"""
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
                  f"Адрес: {x['address']}<br>"
                  f"Этаж: {x['floor']}/{x['total_floors']}<br>"
                  f"Год постройки: {x['year_built']}",
        axis=1
    )

    # Создаем карту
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


@app.route('/')
def plotly_map():
    """Главная страница с интерактивной картой Plotly"""
    properties = real_estate_manager.get_sample_properties()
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

    html_template = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Интерактивная карта недвижимости - Ханты-Мансийск</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body { 
                font-family: 'Arial', sans-serif; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }
            .main-container {
                background: white;
                border-radius: 15px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
                margin: 20px;
                padding: 30px;
            }
            .stat-card { 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                color: white;
                border-radius: 10px;
                border: none;
                transition: transform 0.3s ease;
            }
            .stat-card:hover {
                transform: translateY(-5px);
            }
            .map-container { 
                border-radius: 10px;
                overflow: hidden;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            }
            .info-card {
                border-left: 4px solid #0d6efd;
                background: #f8f9fa;
            }
            .district-badge {
                display: inline-block;
                padding: 5px 10px;
                border-radius: 20px;
                margin: 2px;
                font-size: 12px;
                font-weight: bold;
            }
            .district-central { background: #ff4444; color: white; }
            .district-east { background: #44ff44; color: black; }
            .district-west { background: #4444ff; color: white; }
            .district-north { background: #ffff44; color: black; }
            .district-south { background: #ff44ff; color: white; }
        </style>
    </head>
    <body>
        <div class="main-container">
            <!-- Заголовок -->
            <div class="row mb-4">
                <div class="col-12 text-center">
                    <h1 class="display-4 text-dark mb-3">🏠 Карта недвижимости Ханты-Мансийска</h1>
                    <p class="lead text-muted">Интерактивная визуализация объектов недвижимости с фильтрацией по районам и типам</p>
                </div>
            </div>

            <!-- Статистика -->
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>🏘️ Объектов</h5>
                            <h2 class="display-6">{{ properties_count }}</h2>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>💰 Средняя цена</h5>
                            <h2 class="display-6">{{ avg_price }}M ₽</h2>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>📊 Диапазон цен</h5>
                            <h2 class="display-6">{{ min_price }}-{{ max_price }}M ₽</h2>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>📍 Районов</h5>
                            <h2 class="display-6">{{ districts_count }}/5</h2>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Легенда районов -->
            <div class="row mb-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header bg-dark text-white">
                            <h5 class="mb-0">🎨 Легенда районов</h5>
                        </div>
                        <div class="card-body">
                            <span class="district-badge district-central">Центральный</span>
                            <span class="district-badge district-east">Восточный</span>
                            <span class="district-badge district-west">Западный</span>
                            <span class="district-badge district-north">Северный</span>
                            <span class="district-badge district-south">Южный</span>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Основная карта -->
            <div class="row">
                <div class="col-12">
                    <div class="card map-container">
                        <div class="card-header bg-primary text-white">
                            <h4 class="mb-0">
                                🗺️ Интерактивная карта объектов недвижимости
                                <small class="float-end">📍 Ханты-Мансийск</small>
                            </h4>
                        </div>
                        <div class="card-body p-0">
                            {{ map_plot|safe }}
                        </div>
                    </div>
                </div>
            </div>

            <!-- Информационные карточки -->
            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card info-card h-100">
                        <div class="card-header">
                            <h5>🎯 Как использовать карту</h5>
                        </div>
                        <div class="card-body">
                            <ul class="list-group list-group-flush">
                                <li class="list-group-item">
                                    <strong>🖱️ Наведите курсор</strong> на объект для подробной информации
                                </li>
                                <li class="list-group-item">
                                    <strong>🔍 Масштабируйте</strong> колесом мыши для детального просмотра
                                </li>
                                <li class="list-group-item">
                                    <strong>🧭 Перетаскивайте</strong> карту для навигации по городу
                                </li>
                                <li class="list-group-item">
                                    <strong>🎨 Цвет точек</strong> показывает цену объекта
                                </li>
                                <li class="list-group-item">
                                    <strong>📏 Размер точек</strong> соответствует площади недвижимости
                                </li>
                            </ul>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card info-card h-100">
                        <div class="card-header">
                            <h5>📈 Анализ данных</h5>
                        </div>
                        <div class="card-body">
                            <div class="row">
                                <div class="col-6">
                                    <h6>🏠 Типы недвижимости:</h6>
                                    <ul class="list-unstyled">
                                        <li>• Квартиры: 60%</li>
                                        <li>• Дома: 25%</li>
                                        <li>• Коммерция: 15%</li>
                                    </ul>
                                </div>
                                <div class="col-6">
                                    <h6>💰 Цены по районам:</h6>
                                    <ul class="list-unstyled">
                                        <li>• Центральный: 120к/м²</li>
                                        <li>• Восточный: 90к/м²</li>
                                        <li>• Западный: 85к/м²</li>
                                        <li>• Северный: 80к/м²</li>
                                        <li>• Южный: 95к/м²</li>
                                    </ul>
                                </div>
                            </div>
                            <hr>
                            <p class="text-muted small mb-0">
                                <strong>ℹ️ Данные обновляются:</strong> в реальном времени<br>
                                <strong>📍 Всего объектов:</strong> {{ properties_count }}<br>
                                <strong>🏙️ Покрытие:</strong> весь город Ханты-Мансийск
                            </p>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Панель управления -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header bg-success text-white">
                            <h5 class="mb-0">⚙️ Управление отображением</h5>
                        </div>
                        <div class="card-body">
                            <div class="row">
                                <div class="col-md-4">
                                    <label class="form-label">🏠 Тип недвижимости:</label>
                                    <select class="form-select" onchange="filterMap()" id="typeFilter">
                                        <option value="all">Все типы</option>
                                        <option value="квартира">Квартиры</option>
                                        <option value="дом">Дома</option>
                                        <option value="коммерция">Коммерческая</option>
                                    </select>
                                </div>
                                <div class="col-md-4">
                                    <label class="form-label">📍 Район:</label>
                                    <select class="form-select" onchange="filterMap()" id="districtFilter">
                                        <option value="all">Все районы</option>
                                        <option value="Центральный">Центральный</option>
                                        <option value="Восточный">Восточный</option>
                                        <option value="Западный">Западный</option>
                                        <option value="Северный">Северный</option>
                                        <option value="Южный">Южный</option>
                                    </select>
                                </div>
                                <div class="col-md-4">
                                    <label class="form-label">💰 Цена до:</label>
                                    <input type="range" class="form-range" id="priceFilter" min="1" max="30" value="30" 
                                           oninput="document.getElementById('priceValue').textContent = this.value + 'M ₽'; filterMap()">
                                    <div class="text-center">
                                        <span id="priceValue" class="badge bg-primary">30M ₽</span>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        <script>
            function filterMap() {
                // В реальном приложении здесь будет код для фильтрации данных на карте
                const typeFilter = document.getElementById('typeFilter').value;
                const districtFilter = document.getElementById('districtFilter').value;
                const priceFilter = document.getElementById('priceFilter').value * 1000000;

                console.log('Фильтры применены:', {
                    type: typeFilter,
                    district: districtFilter,
                    maxPrice: priceFilter
                });

                // Здесь можно добавить AJAX запрос для обновления карты
                // или использовать Plotly.js для динамического обновления
            }

            // Автоматическое обновление статистики при изменении фильтров
            document.addEventListener('DOMContentLoaded', function() {
                const filters = document.querySelectorAll('select, input[type="range"]');
                filters.forEach(filter => {
                    filter.addEventListener('change', function() {
                        // Обновляем статистику на основе фильтров
                        updateStatistics();
                    });
                });
            });

            function updateStatistics() {
                // В реальном приложении здесь будет обновление статистики
                console.log('Обновление статистики...');
            }
        </script>
    </body>
    </html>
    """

    return render_template_string(
        html_template,
        map_plot=map_plot,
        properties_count=properties_count,
        min_price=min_price,
        max_price=max_price,
        districts_count=districts_count,
        avg_price=avg_price
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
    from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
    from flask_sqlalchemy import SQLAlchemy
    from flask_bcrypt import Bcrypt
    from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
    import pandas as pd
    import numpy as np
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.cluster import KMeans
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

    # Настройка отображения
    plt.rcParams['font.size'] = 12
    sns.set_style("whitegrid")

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


    # Генератор данных для новостроек
    def generate_khanty_mansiysk_real_estate_data(num_samples=1500):
        """Генерация реалистичных синтетических данных по новостройкам Ханты-Мансийска"""
        np.random.seed(42)

        developers = [
            'Сибнефтестрой', 'Югра-Дом', 'Северный Город', 'Тюменьстрой',
            'Уралпромстрой', 'Ханты-МансийскСтрой', 'Нефтяник-Сервис',
            'Сургутнефтегазстрой', 'Мегаполис-Югра', 'Арктик-Хаус'
        ]

        districts = [
            'Центр', 'Самарово', 'Гидронамыв', 'Учхоз', 'Рябиновый',
            'Восточный', 'Западный', 'Северный', 'Южный', 'Иртышский'
        ]

        property_classes = ['Эконом', 'Комфорт', 'Бизнес', 'Премиум']
        house_types = ['Монолитный', 'Панельный', 'Кирпичный', 'Монолитно-кирпичный']
        finishing_types = ['Без отделки', 'Черновая', 'Чистовая', 'Под ключ']

        data = []

        for i in range(num_samples):
            developer = np.random.choice(developers)
            district = np.random.choice(districts)
            property_class = np.random.choice(property_classes, p=[0.4, 0.35, 0.2, 0.05])
            house_type = np.random.choice(house_types)
            finishing = np.random.choice(finishing_types)

            completion_year = np.random.choice([2024, 2025, 2026, 2027], p=[0.2, 0.4, 0.3, 0.1])
            total_area = np.random.uniform(30, 120)
            living_area = total_area * np.random.uniform(0.55, 0.75)
            kitchen_area = total_area * np.random.uniform(0.12, 0.18)

            rooms = np.random.choice([1, 2, 3, 4], p=[0.45, 0.35, 0.15, 0.05])
            floor = np.random.randint(1, 20)
            total_floors = max(floor, np.random.randint(5, 20))

            has_balcony = np.random.choice([True, False], p=[0.85, 0.15])
            has_loggia = np.random.choice([True, False], p=[0.3, 0.7])
            has_parking = np.random.choice([True, False], p=[0.6, 0.4])
            has_playground = np.random.choice([True, False], p=[0.8, 0.2])
            has_sports_zone = np.random.choice([True, False], p=[0.4, 0.6])

            base_price = 90000
            developer_multiplier = np.random.uniform(0.8, 1.4)
            district_multiplier = np.random.uniform(0.7, 1.5)
            class_multipliers = {'Эконом': 0.9, 'Комфорт': 1.0, 'Бизнес': 1.3, 'Премиум': 1.7}
            finishing_multipliers = {'Без отделки': 0.9, 'Черновая': 1.0, 'Чистовая': 1.1, 'Под ключ': 1.2}

            price = (base_price * total_area * developer_multiplier * district_multiplier *
                     class_multipliers[property_class] * finishing_multipliers[finishing])

            if floor == total_floors:
                price *= 1.05
            elif floor == 1:
                price *= 0.95

            if has_parking:
                price *= 1.03
            if has_loggia:
                price *= 1.02

            price = np.random.normal(price, price * 0.08)

            data.append({
                'id': i + 1,
                'developer': developer,
                'district': district,
                'property_class': property_class,
                'house_type': house_type,
                'finishing': finishing,
                'completion_year': completion_year,
                'total_area': round(total_area, 1),
                'living_area': round(living_area, 1),
                'kitchen_area': round(kitchen_area, 1),
                'rooms': rooms,
                'floor': floor,
                'total_floors': total_floors,
                'has_balcony': has_balcony,
                'has_loggia': has_loggia,
                'has_parking': has_parking,
                'has_playground': has_playground,
                'has_sports_zone': has_sports_zone,
                'price': int(price)
            })

        return pd.DataFrame(data)


    # Основной класс для работы с недвижимостью
    class RealEstateManager:
        def __init__(self):
            self.districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
            self.price_predictor = PricePredictor()
            self.new_buildings_df = generate_khanty_mansiysk_real_estate_data(1500)
            self.new_buildings_df['price_per_sqm'] = self.new_buildings_df['price'] / self.new_buildings_df[
                'total_area']

            # Координаты для Ханты-Мансийска (основные районы)
            self.district_coordinates = {
                'Центральный': {'lat': 61.003, 'lon': 69.002, 'radius': 0.01},
                'Восточный': {'lat': 61.005, 'lon': 69.052, 'radius': 0.015},
                'Западный': {'lat': 61.003, 'lon': 68.952, 'radius': 0.012},
                'Северный': {'lat': 61.023, 'lon': 69.002, 'radius': 0.01},
                'Южный': {'lat': 60.983, 'lon': 69.002, 'radius': 0.01}
            }

            # Основные достопримечательности Ханты-Мансийска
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

        def analyze_new_buildings(self):
            """Анализ рынка новостроек"""
            df = self.new_buildings_df.copy()

            # Создаем графики
            fig, axes = plt.subplots(2, 3, figsize=(20, 12))

            # Распределение цены за кв.м
            sns.histplot(data=df, x='price_per_sqm', kde=True, ax=axes[0, 0], color='skyblue')
            axes[0, 0].set_title('Распределение цены за кв.м в новостройках')
            axes[0, 0].axvline(df['price_per_sqm'].mean(), color='red', linestyle='--',
                               label=f'Средняя: {df["price_per_sqm"].mean():.0f} руб')

            # Распределение по застройщикам
            developer_counts = df['developer'].value_counts()
            axes[0, 1].pie(developer_counts.values, labels=developer_counts.index, autopct='%1.1f%%')
            axes[0, 1].set_title('Доля застройщиков на рынке')

            # Распределение по классам недвижимости
            class_distribution = df['property_class'].value_counts()
            axes[0, 2].bar(class_distribution.index, class_distribution.values,
                           color=['lightblue', 'lightgreen', 'gold', 'lightcoral'])
            axes[0, 2].set_title('Распределение по классам недвижимости')

            # Динамика сдачи объектов
            year_distribution = df['completion_year'].value_counts().sort_index()
            axes[1, 0].plot(year_distribution.index, year_distribution.values, marker='o', linewidth=2)
            axes[1, 0].set_title('Динамика сдачи объектов по годам')

            # Распределение площадей
            sns.boxplot(data=df, x='rooms', y='total_area', ax=axes[1, 1])
            axes[1, 1].set_title('Распределение площадей по количеству комнат')

            # Типы домов
            house_type_dist = df['house_type'].value_counts()
            axes[1, 2].barh(house_type_dist.index, house_type_dist.values, color='lightseagreen')
            axes[1, 2].set_title('Распределение по типам домов')

            plt.tight_layout()

            # Сохраняем график в base64
            img = io.BytesIO()
            plt.savefig(img, format='png', bbox_inches='tight')
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode()
            plt.close()

            return f'data:image/png;base64,{plot_url}'

        def get_market_stats(self):
            """Получение статистики рынка"""
            df = self.new_buildings_df

            stats = {
                'total_properties': len(df),
                'avg_price_per_sqm': df['price_per_sqm'].mean(),
                'median_price_per_sqm': df['price_per_sqm'].median(),
                'min_price': df['price_per_sqm'].min(),
                'max_price': df['price_per_sqm'].max(),
                'developers_count': df['developer'].nunique(),
                'districts_count': df['district'].nunique(),
                'completion_years': df['completion_year'].unique().tolist()
            }

            return stats


    # Инициализация менеджера
    real_estate_manager = RealEstateManager()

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
            .market-analysis { background: white; border-radius: 10px; padding: 20px; margin-bottom: 20px; }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link {% if active_page == 'main' %}active{% endif %}" href="/">Главная</a>
                    <a class="nav-link {% if active_page == 'new_buildings' %}active{% endif %}" href="/new_buildings">Новостройки</a>
                    <a class="nav-link {% if active_page == 'search' %}active{% endif %}" href="/search">Поиск</a>
                    <a class="nav-link {% if active_page == 'map' %}active{% endif %}" href="/map">Карта Plotly</a>
                    <a class="nav-link {% if active_page == 'yandex_map' %}active{% endif %}" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link {% if active_page == 'forecast' %}active{% endif %}" href="/forecast">Прогноз</a>
                    <a class="nav-link {% if active_page == 'history' %}active{% endif %}" href="/history">История цен</a>
                    <a class="nav-link {% if active_page == 'api' %}active{% endif %}" href="/api_docs">API</a>
                    {% if current_user.is_authenticated %}
                    <a class="nav-link" href="/logout">Выйти ({{ current_user.username }})</a>
                    {% else %}
                    <a class="nav-link" href="/login">Войти</a>
                    <a class="nav-link" href="/register">Регистрация</a>
                    {% endif %}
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

            <!-- Статистика новостроек -->
            <div class="market-analysis">
                <h3 class="mb-4">🏗️ Анализ рынка новостроек Ханты-Мансийска</h3>
                <div class="row">
                    <div class="col-md-3">
                        <div class="card stat-card">
                            <div class="card-body text-center">
                                <h5>Объектов в базе</h5>
                                <h3>{{ stats.total_properties }}</h3>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="card stat-card">
                            <div class="card-body text-center">
                                <h5>Средняя цена м²</h5>
                                <h3>{{ "%.0f"|format(stats.avg_price_per_sqm) }} ₽</h3>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="card stat-card">
                            <div class="card-body text-center">
                                <h5>Застройщиков</h5>
                                <h3>{{ stats.developers_count }}</h3>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="card stat-card">
                            <div class="card-body text-center">
                                <h5>Районов</h5>
                                <h3>{{ stats.districts_count }}</h3>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Графики анализа -->
            <div class="market-analysis">
                <h4 class="mb-4">📊 Визуализация рынка новостроек</h4>
                <div class="text-center">
                    <img src="{{ analysis_plot }}" class="img-fluid" alt="Анализ рынка новостроек">
                </div>
            </div>

            <!-- Основные графики -->
            <div class="row">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header bg-primary text-white">
                            <h5>Распределение цен по типам</h5>
                        </div>
                        <div class="card-body">
                            <div id="priceDistribution">{{ plots.price_distribution|safe }}</div>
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
                        </div>
                    </div>
                </div>
            </div>

            <!-- Быстрые ссылки -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header bg-info text-white">
                            <h5>🚀 Быстрый доступ</h5>
                        </div>
                        <div class="card-body">
                            <div class="row">
                                <div class="col-md-2">
                                    <a href="/new_buildings" class="btn btn-outline-primary w-100 mb-2">Новостройки</a>
                                </div>
                                <div class="col-md-2">
                                    <a href="/search" class="btn btn-outline-success w-100 mb-2">Поиск</a>
                                </div>
                                <div class="col-md-2">
                                    <a href="/map" class="btn btn-outline-warning w-100 mb-2">Карта Plotly</a>
                                </div>
                                <div class="col-md-2">
                                    <a href="/yandex_map" class="btn btn-outline-info w-100 mb-2">Яндекс Карта</a>
                                </div>
                                <div class="col-md-2">
                                    <a href="/forecast" class="btn btn-outline-dark w-100 mb-2">Прогноз</a>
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


    def create_price_map(properties):
        if not properties:
            return "<div class='alert alert-warning'>Нет данных для отображения</div>"
        df = pd.DataFrame(properties)
        fig = px.scatter_mapbox(
            df,
            lat="latitude",
            lon="longitude",
            color="price",
            size="area",
            hover_name="property_type",
            hover_data={
                "price": ":.0f",
                "area": ":.1f",
                "rooms": True,
                "district": True,
                "price_per_m2": ":.0f"
            },
            color_continuous_scale="viridis",
            zoom=10,
            height=500,
            title="Карта цен на недвижимость в Ханты-Мансийске"
        )
        fig.update_layout(mapbox_style="open-street-map")
        fig.update_layout(margin={"r": 0, "t": 30, "l": 0, "b": 0})
        return fig.to_html(full_html=False, include_plotlyjs=False)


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


    # Маршруты Flask
    @app.route('/')
    def main():
        stats = real_estate_manager.get_market_stats()
        analysis_plot = real_estate_manager.analyze_new_buildings()
        plots = create_main_plots()
        return render_template_string(main_html, active_page='main', stats=stats, analysis_plot=analysis_plot,
                                      plots=plots)


    @app.route('/new_buildings')
    def new_buildings_analysis():
        """Детальный анализ новостроек"""
        df = real_estate_manager.new_buildings_df

        # Анализ по застройщикам
        developer_analysis = df.groupby('developer').agg({
            'price_per_sqm': ['mean', 'median', 'std', 'count'],
            'total_area': 'mean'
        }).round(2)
        developer_analysis.columns = ['Средняя цена м²', 'Медианная цена м²', 'Стд отклонение', 'Кол-во объектов',
                                      'Ср площадь']
        developer_analysis = developer_analysis.sort_values('Средняя цена м²', ascending=False)

        # Анализ по районам
        district_analysis = df.groupby('district').agg({
            'price_per_sqm': ['mean', 'median', 'count'],
            'total_area': 'mean'
        }).round(2)
        district_analysis.columns = ['Средняя цена м²', 'Медианная цена м²', 'Кол-во объектов', 'Ср площадь']
        district_analysis = district_analysis.sort_values('Средняя цена м²', ascending=False)

        # Топ застройщики и районы
        top_developers = [{'name': idx, 'price': row['Средняя цена м²']}
                          for idx, row in developer_analysis.head().iterrows()]
        top_districts = [{'name': idx, 'price': row['Средняя цена м²']}
                         for idx, row in district_analysis.head().iterrows()]

        stats = real_estate_manager.get_market_stats()
        analysis_plot = real_estate_manager.analyze_new_buildings()

        new_buildings_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Анализ новостроек - Ханты-Мансийск</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <style>
                .analysis-section { margin-bottom: 30px; }
                .card { margin-bottom: 20px; }
                .table-responsive { max-height: 400px; }
            </style>
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link active" href="/new_buildings">Новостройки</a>
                        <a class="nav-link" href="/search">Поиск</a>
                        <a class="nav-link" href="/map">Карта Plotly</a>
                        <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    </div>
                </div>
            </nav>

            <div class="container mt-4">
                <h2 class="mb-4">🏗️ Детальный анализ рынка новостроек Ханты-Мансийска</h2>

                <!-- Общая статистика -->
                <div class="row mb-4">
                    <div class="col-md-3">
                        <div class="card bg-primary text-white">
                            <div class="card-body text-center">
                                <h5>Средняя цена м²</h5>
                                <h3>{{ "%.0f"|format(stats.avg_price_per_sqm) }} ₽</h3>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="card bg-success text-white">
                            <div class="card-body text-center">
                                <h5>Медианная цена</h5>
                                <h3>{{ "%.0f"|format(stats.median_price_per_sqm) }} ₽</h3>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="card bg-info text-white">
                            <div class="card-body text-center">
                                <h5>Диапазон цен</h5>
                                <h3>{{ "%.0f"|format(stats.min_price) }} - {{ "%.0f"|format(stats.max_price) }} ₽</h3>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="card bg-warning text-dark">
                            <div class="card-body text-center">
                                <h5>Объектов</h5>
                                <h3>{{ stats.total_properties }}</h3>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Анализ по застройщикам -->
                <div class="card analysis-section">
                    <div class="card-header">
                        <h4>🏢 Анализ по застройщикам</h4>
                    </div>
                    <div class="card-body">
                        <div class="table-responsive">
                            {{ developer_analysis|safe }}
                        </div>
                    </div>
                </div>

                <!-- Анализ по районам -->
                <div class="card analysis-section">
                    <div class="card-header">
                        <h4>📍 Анализ по районам</h4>
                    </div>
                    <div class="card-body">
                        <div class="table-responsive">
                            {{ district_analysis|safe }}
                        </div>
                    </div>
                </div>

                <!-- Визуализации -->
                <div class="card analysis-section">
                    <div class="card-header">
                        <h4>📊 Визуализация рынка</h4>
                    </div>
                    <div class="card-body text-center">
                        <img src="{{ analysis_plot }}" class="img-fluid" alt="Анализ рынка новостроек">
                    </div>
                </div>

                <!-- Рекомендации -->
                <div class="card analysis-section">
                    <div class="card-header bg-success text-white">
                        <h4>💡 Рекомендации для инвесторов</h4>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-6">
                                <h5>Топ-5 самых дорогих застройщиков:</h5>
                                <ul>
                                    {% for dev in top_developers %}
                                    <li>{{ dev.name }}: {{ "%.0f"|format(dev.price) }} руб/м²</li>
                                    {% endfor %}
                                </ul>
                            </div>
                            <div class="col-md-6">
                                <h5>Топ-5 самых дорогих районов:</h5>
                                <ul>
                                    {% for district in top_districts %}
                                    <li>{{ district.name }}: {{ "%.0f"|format(district.price) }} руб/м²</li>
                                    {% endfor %}
                                </ul>
                            </div>
                        </div>
                        <div class="mt-3">
                            <h6>Ключевые выводы:</h6>
                            <ul>
                                <li>Среднегодовой рост цен: 8-10%</li>
                                <li>Наибольший потенциал роста: {{ top_districts[0].name }} район</li>
                                <li>Самые стабильные застройщики: {{ top_developers[0].name }}, {{ top_developers[1].name }}</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </div>

            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """

        return render_template_string(
            new_buildings_html,
            stats=stats,
            analysis_plot=analysis_plot,
            developer_analysis=developer_analysis.to_html(classes='table table-striped'),
            district_analysis=district_analysis.to_html(classes='table table-striped'),
            top_developers=top_developers,
            top_districts=top_districts
        )


    @app.route('/search')
    def search_properties():
        """Поиск недвижимости с фильтрами"""
        district = request.args.get('district', '')
        property_type = request.args.get('property_type', '')
        rooms = request.args.get('rooms', '')
        price_min = request.args.get('price_min', '')
        price_max = request.args.get('price_max', '')
        area_min = request.args.get('area_min', '')

        filters = {}
        if district:
            filters['district'] = district
        if property_type:
            filters['property_type'] = property_type
        if rooms:
            filters['rooms'] = int(rooms)
        if price_min:
            filters['price_min'] = int(float(price_min) * 1000000)
        if price_max:
            filters['price_max'] = int(float(price_max) * 1000000)
        if area_min:
            filters['area_min'] = int(area_min)

        properties = real_estate_manager.get_sample_properties(**filters)

        total_price = sum(p['price'] for p in properties) if properties else 0
        total_price_per_m2 = sum(p['price_per_m2'] for p in properties) if properties else 0

        search_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Поиск недвижимости - Ханты-Мансийск</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <style>
                .property-card { transition: transform 0.2s; }
                .property-card:hover { transform: translateY(-5px); }
            </style>
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link" href="/new_buildings">Новостройки</a>
                        <a class="nav-link active" href="/search">Поиск</a>
                        <a class="nav-link" href="/map">Карта Plotly</a>
                        <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    </div>
                </div>
            </nav>

            <div class="container mt-4">
                <h2 class="mb-4">Поиск недвижимости в Ханты-Мансийске</h2>

                <div class="row">
                    <div class="col-md-3">
                        <div class="card">
                            <div class="card-header bg-primary text-white">
                                <h5>Фильтры</h5>
                            </div>
                            <div class="card-body">
                                <form method="GET" id="filterForm">
                                    <div class="mb-3">
                                        <label class="form-label">Район</label>
                                        <select name="district" class="form-select">
                                            <option value="">Все районы</option>
                                            {% for district in districts %}
                                            <option value="{{ district }}" {% if selected_district == district %}selected{% endif %}>{{ district }}</option>
                                            {% endfor %}
                                        </select>
                                    </div>

                                    <div class="mb-3">
                                        <label class="form-label">Тип недвижимости</label>
                                        <select name="property_type" class="form-select">
                                            <option value="">Все типы</option>
                                            <option value="квартира" {% if selected_type == 'квартира' %}selected{% endif %}>Квартира</option>
                                            <option value="дом" {% if selected_type == 'дом' %}selected{% endif %}>Дом</option>
                                            <option value="коммерция" {% if selected_type == 'коммерция' %}selected{% endif %}>Коммерческая</option>
                                        </select>
                                    </div>

                                    <div class="mb-3">
                                        <label class="form-label">Количество комнат</label>
                                        <select name="rooms" class="form-select">
                                            <option value="">Любое</option>
                                            <option value="1" {% if selected_rooms == '1' %}selected{% endif %}>1</option>
                                            <option value="2" {% if selected_rooms == '2' %}selected{% endif %}>2</option>
                                            <option value="3" {% if selected_rooms == '3' %}selected{% endif %}>3</option>
                                            <option value="4" {% if selected_rooms == '4' %}selected{% endif %}>4+</option>
                                        </select>
                                    </div>

                                    <div class="row">
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">Цена от (млн ₽)</label>
                                                <input type="number" name="price_min" class="form-control" 
                                                       value="{{ price_min }}" step="0.1">
                                            </div>
                                        </div>
                                        <div class="col-md-6">
                                            <div class="mb-3">
                                                <label class="form-label">Цена до (млн ₽)</label>
                                                <input type="number" name="price_max" class="form-control" 
                                                       value="{{ price_max }}" step="0.1">
                                            </div>
                                        </div>
                                    </div>

                                    <div class="mb-3">
                                        <label class="form-label">Площадь от (м²)</label>
                                        <input type="number" name="area_min" class="form-control" value="{{ area_min }}">
                                    </div>

                                    <button type="submit" class="btn btn-primary w-100">Применить фильтры</button>
                                    <a href="/search" class="btn btn-secondary w-100 mt-2">Сбросить</a>
                                </form>
                            </div>
                        </div>

                        <div class="card mt-3">
                            <div class="card-body">
                                <h6>Статистика поиска</h6>
                                <p>Найдено объектов: <strong>{{ properties|length }}</strong></p>
                                <p>Средняя цена: <strong>{{ "%.2f"|format(total_price / properties|length / 1000000) if properties|length > 0 else 0 }} млн ₽</strong></p>
                                <p>Средняя цена за м²: <strong>{{ (total_price_per_m2 / properties|length)|int if properties|length > 0 else 0 }} ₽</strong></p>
                            </div>
                        </div>
                    </div>

                    <div class="col-md-9">
                        {% if properties %}
                        <div class="row">
                            {% for prop in properties %}
                            <div class="col-md-6 mb-3">
                                <div class="card property-card h-100">
                                    <div class="card-body">
                                        <h5 class="card-title">{{ prop.property_type|title }} • {{ prop.rooms }} комн.</h5>
                                        <h6 class="card-subtitle mb-2 text-muted">{{ prop.district }} район</h6>
                                        <p class="card-text">
                                            <strong>{{ "%.2f"|format(prop.price / 1000000) }} млн ₽</strong><br>
                                            Площадь: {{ prop.area }} м²<br>
                                            Цена за м²: {{ prop.price_per_m2 }} ₽<br>
                                            Этаж: {{ prop.floor }}/{{ prop.total_floors }}<br>
                                            Год постройки: {{ prop.year_built }}
                                        </p>
                                        <small class="text-muted">{{ prop.address }}</small>
                                    </div>
                                </div>
                            </div>
                            {% endfor %}
                        </div>
                        {% else %}
                        <div class="alert alert-warning">
                            По вашему запросу ничего не найдено. Попробуйте изменить параметры фильтрации.
                        </div>
                        {% endif %}
                    </div>
                </div>
            </div>
        </body>
        </html>
        """

        return render_template_string(
            search_html,
            properties=properties,
            districts=real_estate_manager.districts,
            selected_district=district,
            selected_type=property_type,
            selected_rooms=rooms,
            price_min=price_min,
            price_max=price_max,
            area_min=area_min,
            total_price=total_price,
            total_price_per_m2=total_price_per_m2
        )


    @app.route('/map')
    def map_view():
        properties = real_estate_manager.get_sample_properties()[:50]
        map_plot = create_price_map(properties)

        if properties:
            prices = [p['price'] for p in properties]
            districts = set(p['district'] for p in properties)
            properties_count = len(properties)
            min_price = "%.1f" % (min(prices) / 1000000)
            max_price = "%.1f" % (max(prices) / 1000000)
            districts_count = len(districts)
        else:
            properties_count = 0
            min_price = 0
            max_price = 0
            districts_count = 0

        map_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Карта недвижимости - Ханты-Мансийск</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link" href="/new_buildings">Новостройки</a>
                        <a class="nav-link" href="/search">Поиск</a>
                        <a class="nav-link active" href="/map">Карта Plotly</a>
                        <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    </div>
                </div>
            </nav>

            <div class="container mt-4">
                <h2 class="mb-4">Карта цен на недвижимость в Ханты-Мансийске</h2>

                <div class="card">
                    <div class="card-body">
                        {{ map_plot|safe }}
                    </div>
                </div>

                <div class="row mt-4">
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h5>Пояснение к карте</h5>
                            </div>
                            <div class="card-body">
                                <p>На карте отображены объекты недвижимости с цветовой кодировкой по цене:</p>
                                <ul>
                                    <li><span style="color: blue;">Синий</span> - низкая цена</li>
                                    <li><span style="color: green;">Зеленый</span> - средняя цена</li>
                                    <li><span style="color: red;">Красный</span> - высокая цена</li>
                                </ul>
                                <p>Размер кружка соответствует площади объекта.</p>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h5>Статистика по карте</h5>
                            </div>
                            <div class="card-body">
                                <p>Всего объектов на карте: <strong>{{ properties_count }}</strong></p>
                                <p>Диапазон цен: <strong>{{ min_price }} - {{ max_price }} млн ₽</strong></p>
                                <p>Покрытие районов: <strong>{{ districts_count }} из 5</strong></p>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="mt-3 text-center">
                    <a href="/yandex_map" class="btn btn-primary btn-lg">
                        🗺️ Перейти к интерактивной Яндекс Карте
                    </a>
                </div>
            </div>
        </body>
        </html>
        """

        return render_template_string(
            map_html,
            map_plot=map_plot,
            properties_count=properties_count,
            min_price=min_price,
            max_price=max_price,
            districts_count=districts_count
        )


    @app.route('/yandex_map')
    def yandex_map():
        """Страница с интерактивной Яндекс Картой Ханты-Мансийска"""
        properties = real_estate_manager.get_sample_properties()[:50]

        # Подготовка данных для карты с конвертацией в сериализуемый формат
        properties_data = []
        for prop in properties:
            properties_data.append({
                'id': int(prop['id']),
                'lat': float(prop['latitude']),
                'lon': float(prop['longitude']),
                'price': float(prop['price']),
                'area': float(prop['area']),
                'rooms': int(prop['rooms']),
                'district': str(prop['district']),
                'type': str(prop['property_type']),
                'address': str(prop['address']),
                'price_per_m2': float(prop['price_per_m2'])
            })

        # Конвертируем landmarks в сериализуемый формат
        landmarks_serializable = {}
        for name, coords in real_estate_manager.landmarks.items():
            landmarks_serializable[str(name)] = [float(coords[0]), float(coords[1])]

        # Статистика для отображения
        districts_count = len(set(p['district'] for p in properties))
        avg_price = float(sum(p['price'] for p in properties) / len(properties)) if properties else 0

        yandex_map_html = """
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Яндекс Карта - Недвижимость Ханты-Мансийска</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <script src="https://api-maps.yandex.ru/2.1/?apikey=14cab033-d163-4f8c-a6ac-9dc3b6780aff&lang=ru_RU" type="text/javascript"></script>
            <style>
                .yandex-map-container { 
                    height: 600px; 
                    width: 100%; 
                    border-radius: 10px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                }
                .property-info {
                    background: white;
                    padding: 10px;
                    border-radius: 5px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.2);
                    max-width: 250px;
                }
                .district-legend {
                    background: white;
                    padding: 10px;
                    border-radius: 5px;
                    margin-bottom: 10px;
                }
                .legend-color {
                    width: 20px;
                    height: 20px;
                    display: inline-block;
                    margin-right: 5px;
                    border-radius: 3px;
                }
            </style>
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link" href="/new_buildings">Новостройки</a>
                        <a class="nav-link" href="/search">Поиск</a>
                        <a class="nav-link" href="/map">Карта Plotly</a>
                        <a class="nav-link active" href="/yandex_map">Яндекс Карта</a>
                    </div>
                </div>
            </nav>

            <div class="container mt-4">
                <h2 class="mb-4">🗺️ Интерактивная карта недвижимости Ханты-Мансийска</h2>

                <div class="row">
                    <div class="col-md-3">
                        <div class="card">
                            <div class="card-header bg-primary text-white">
                                <h5>🔍 Фильтры поиска</h5>
                            </div>
                            <div class="card-body">
                                <div class="mb-3">
                                    <label class="form-label">🏠 Тип недвижимости</label>
                                    <select class="form-select" id="propertyTypeFilter">
                                        <option value="all">Все типы</option>
                                        <option value="квартира">Квартиры</option>
                                        <option value="дом">Дома</option>
                                        <option value="коммерция">Коммерческая</option>
                                    </select>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">📍 Район</label>
                                    <select class="form-select" id="districtFilter">
                                        <option value="all">Все районы</option>
                                        {% for district in districts %}
                                        <option value="{{ district }}">{{ district }}</option>
                                        {% endfor %}
                                    </select>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">💰 Цена до: <span id="priceValue">30 млн ₽</span></label>
                                    <input type="range" class="form-range" id="priceFilter" min="1" max="30" value="30" step="1">
                                </div>
                                <button class="btn btn-success w-100 mb-2" onclick="applyFilters()">
                                    ✅ Применить фильтры
                                </button>
                                <button class="btn btn-secondary w-100" onclick="resetFilters()">
                                    🔄 Сбросить фильтры
                                </button>
                            </div>
                        </div>

                        <div class="card mt-3">
                            <div class="card-body">
                                <h5>📊 Статистика</h5>
                                <p>🏘️ Объектов: <strong>{{ properties_count }}</strong></p>
                                <p>📍 Районов: <strong>{{ districts_count }}</strong></p>
                                <p>💰 Средняя цена: <strong>{{ "%.1f"|format(avg_price / 1000000) }} млн ₽</strong></p>
                            </div>
                        </div>
                    </div>

                    <div class="col-md-9">
                        <div class="card">
                            <div class="card-header bg-success text-white">
                                <h5 class="mb-0">🗺️ Карта Ханты-Мансийска с объектами недвижимости</h5>
                            </div>
                            <div class="card-body p-0">
                                <div id="yandexMap" class="yandex-map-container"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <script>
                const propertiesData = {{ properties_data | tojson }};
                const landmarks = {{ landmarks_serializable | tojson }};

                let map;
                let objectManager;

                ymaps.ready(init);

                function init() {
                    map = new ymaps.Map('yandexMap', {
                        center: [61.003, 69.002],
                        zoom: 11,
                        controls: ['zoomControl', 'fullscreenControl']
                    });

                    objectManager = new ymaps.ObjectManager({
                        clusterize: true,
                        gridSize: 64,
                        clusterDisableClickZoom: true
                    });

                    objectManager.clusters.options.set({
                        preset: 'islands#invertedDarkBlueClusterIcons'
                    });

                    map.geoObjects.add(objectManager);

                    // Добавление меток достопримечательностей
                    for (const [name, coords] of Object.entries(landmarks)) {
                        const placemark = new ymaps.Placemark(coords, {
                            balloonContent: `★ ${name} - Достопримечательность Ханты-Мансийска`
                        }, {
                            preset: 'islands#redStarIcon'
                        });
                        map.geoObjects.add(placemark);
                    }

                    updateMapObjects(propertiesData);

                    objectManager.objects.events.add('click', function (e) {
                        const objectId = e.get('objectId');
                        const object = objectManager.objects.getById(objectId);
                        objectManager.objects.balloon.open(objectId);
                    });
                }

                function updateMapObjects(properties) {
                    objectManager.removeAll();

                    const features = properties.map(prop => {
                        const districtColors = {
                            'Центральный': '#ff4444',
                            'Восточный': '#44ff44', 
                            'Западный': '#4444ff',
                            'Северный': '#ffff44',
                            'Южный': '#ff44ff'
                        };

                        return {
                            type: 'Feature',
                            id: prop.id,
                            geometry: {
                                type: 'Point',
                                coordinates: [prop.lon, prop.lat]
                            },
                            properties: {
                                balloonContent: `
                                    <div class="property-info">
                                        <h6>${prop.type.charAt(0).toUpperCase() + prop.type.slice(1)} • ${prop.rooms} комн.</h6>
                                        <p><strong>${(prop.price / 1000000).toFixed(2)} млн ₽</strong></p>
                                        <p>📏 Площадь: ${prop.area} м²</p>
                                        <p>💰 Цена за м²: ${prop.price_per_m2.toLocaleString()} ₽</p>
                                        <p>📍 Район: ${prop.district}</p>
                                        <p>🏠 ${prop.address}</p>
                                    </div>
                                `,
                                clusterCaption: `${prop.type} - ${(prop.price / 1000000).toFixed(1)} млн ₽`
                            },
                            options: {
                                preset: 'islands#circleIcon',
                                iconColor: districtColors[prop.district] || '#000000'
                            }
                        };
                    });

                    objectManager.add({
                        type: 'FeatureCollection',
                        features: features
                    });
                }

                function applyFilters() {
                    const typeFilter = document.getElementById('propertyTypeFilter').value;
                    const districtFilter = document.getElementById('districtFilter').value;
                    const priceFilter = document.getElementById('priceFilter').value * 1000000;

                    let filteredData = propertiesData;

                    if (typeFilter !== 'all') {
                        filteredData = filteredData.filter(prop => prop.type === typeFilter);
                    }

                    if (districtFilter !== 'all') {
                        filteredData = filteredData.filter(prop => prop.district === districtFilter);
                    }

                    filteredData = filteredData.filter(prop => prop.price <= priceFilter);

                    updateMapObjects(filteredData);
                }

                function resetFilters() {
                    document.getElementById('propertyTypeFilter').value = 'all';
                    document.getElementById('districtFilter').value = 'all';
                    document.getElementById('priceFilter').value = 30;
                    document.getElementById('priceValue').textContent = '30 млн ₽';
                    updateMapObjects(propertiesData);
                }

                document.getElementById('priceFilter').addEventListener('input', function() {
                    document.getElementById('priceValue').textContent = this.value + ' млн ₽';
                });
            </script>

            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """

        return render_template_string(
            yandex_map_html,
            properties_data=properties_data,
            landmarks_serializable=landmarks_serializable,
            districts=real_estate_manager.districts,
            properties_count=len(properties),
            districts_count=districts_count,
            avg_price=avg_price
        )


    @app.route('/forecast')
    def forecast():
        """Страница прогнозирования цен"""
        return render_template_string('''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Прогноз цен - Ханты-Мансийск</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link" href="/new_buildings">Новостройки</a>
                        <a class="nav-link" href="/search">Поиск</a>
                        <a class="nav-link" href="/map">Карта Plotly</a>
                        <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                        <a class="nav-link active" href="/forecast">Прогноз</a>
                    </div>
                </div>
            </nav>
            <div class="container mt-4">
                <h2>Прогнозирование цен на недвижимость</h2>
                <p>Функция прогнозирования в разработке...</p>
            </div>
        </body>
        </html>
        ''')


    @app.route('/history')
    def history():
        """Страница истории цен"""
        return render_template_string('''
        <!DOCTYPE html>
        <html>
        <head>
            <title>История цен - Ханты-Мансийск</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link" href="/new_buildings">Новостройки</a>
                        <a class="nav-link" href="/search">Поиск</a>
                        <a class="nav-link" href="/map">Карта Plotly</a>
                        <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                        <a class="nav-link active" href="/history">История</a>
                    </div>
                </div>
            </nav>
            <div class="container mt-4">
                <h2>История цен на недвижимость</h2>
                <p>Функция истории цен в разработке...</p>
            </div>
        </body>
        </html>
        ''')


    @app.route('/api_docs')
    def api_docs():
        """Документация API"""
        return render_template_string('''
        <!DOCTYPE html>
        <html>
        <head>
            <title>API Документация - Ханты-Мансийск</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                    <div class="navbar-nav">
                        <a class="nav-link" href="/">Главная</a>
                        <a class="nav-link" href="/new_buildings">Новостройки</a>
                        <a class="nav-link" href="/search">Поиск</a>
                        <a class="nav-link" href="/map">Карта Plotly</a>
                        <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                        <a class="nav-link active" href="/api_docs">API</a>
                    </div>
                </div>
            </nav>
            <div class="container mt-4">
                <h2>API Документация</h2>
                <p>Документация API в разработке...</p>
            </div>
        </body>
        </html>
        ''')


    @app.route('/register', methods=['GET', 'POST'])
    def register():
        if request.method == 'POST':
            username = request.form['username']
            email = request.form['email']
            password = request.form['password']

            hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
            user = User(username=username, email=email, password_hash=hashed_password)

            try:
                db.session.add(user)
                db.session.commit()
                return redirect('/login')
            except:
                return "Ошибка при регистрации"

        return '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Регистрация</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                </div>
            </nav>
            <div class="container mt-4">
                <h2>Регистрация</h2>
                <form method="POST">
                    <div class="mb-3">
                        <input type="text" name="username" class="form-control" placeholder="Имя пользователя" required>
                    </div>
                    <div class="mb-3">
                        <input type="email" name="email" class="form-control" placeholder="Email" required>
                    </div>
                    <div class="mb-3">
                        <input type="password" name="password" class="form-control" placeholder="Пароль" required>
                    </div>
                    <button type="submit" class="btn btn-primary">Зарегистрироваться</button>
                </form>
            </div>
        </body>
        </html>
        '''


    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if request.method == 'POST':
            username = request.form['username']
            password = request.form['password']
            user = User.query.filter_by(username=username).first()

            if user and bcrypt.check_password_hash(user.password_hash, password):
                login_user(user)
                return redirect('/')
            else:
                return "Неверные учетные данные"

        return '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Вход</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
                <div class="container-fluid">
                    <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                </div>
            </nav>
            <div class="container mt-4">
                <h2>Вход</h2>
                <form method="POST">
                    <div class="mb-3">
                        <input type="text" name="username" class="form-control" placeholder="Имя пользователя" required>
                    </div>
                    <div class="mb-3">
                        <input type="password" name="password" class="form-control" placeholder="Пароль" required>
                    </div>
                    <button type="submit" class="btn btn-primary">Войти</button>
                </form>
            </div>
        </body>
        </html>
        '''


    @app.route('/logout')
    @login_required
    def logout():
        logout_user()
        return redirect('/')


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