# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import warnings
from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import jwt
from functools import wraps
import logging
from datetime import datetime, timedelta
import io
import base64

warnings.filterwarnings('ignore')

# Настройка отображения
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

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

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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


class RealEstateAnalyzer:
    def __init__(self):
        self.df = None
        self.models = {}
        self.feature_importance = None

    def generate_khanty_mansiysk_real_estate_data(self, num_samples=1500):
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

            # Генерация цены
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

        self.df = pd.DataFrame(data)
        self.df['price_per_sqm'] = self.df['price'] / self.df['total_area']
        self.df['room_category'] = self.df['rooms'].apply(lambda x: 'Студия' if x == 1 else f'{x}-комнатная')
        self.df['completion_period'] = self.df['completion_year'].apply(
            lambda x: '2024' if x == 2024 else '2025-2026' if x <= 2026 else '2027+')

        return self.df

    def create_comprehensive_dashboard(self):
        """Создание комплексного дашборда с Plotly"""
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                'Распределение цен за кв.м', 'Доля застройщиков', 'Классы недвижимости',
                'Динамика сдачи по годам', 'Площади по комнатам', 'Типы домов',
                'Цены по районам', 'Премиум опции', 'Качество моделей'
            ),
            specs=[
                [{"type": "histogram"}, {"type": "pie"}, {"type": "bar"}],
                [{"type": "scatter"}, {"type": "box"}, {"type": "bar"}],
                [{"type": "box"}, {"type": "bar"}, {"type": "bar"}]
            ]
        )

        # 1. Распределение цен
        fig.add_trace(go.Histogram(x=self.df['price_per_sqm'], nbinsx=30, name='Цены'), row=1, col=1)

        # 2. Доля застройщиков
        developer_counts = self.df['developer'].value_counts()
        fig.add_trace(go.Pie(labels=developer_counts.index, values=developer_counts.values, name='Застройщики'), row=1,
                      col=2)

        # 3. Классы недвижимости
        class_dist = self.df['property_class'].value_counts()
        fig.add_trace(go.Bar(x=class_dist.index, y=class_dist.values, name='Классы'), row=1, col=3)

        # 4. Динамика по годам
        year_dist = self.df['completion_year'].value_counts().sort_index()
        fig.add_trace(go.Scatter(x=year_dist.index, y=year_dist.values, mode='lines+markers', name='Годы'), row=2,
                      col=1)

        # 5. Площади по комнатам
        for rooms in sorted(self.df['rooms'].unique()):
            room_data = self.df[self.df['rooms'] == rooms]['total_area']
            fig.add_trace(go.Box(y=room_data, name=f'{rooms} комн.', showlegend=False), row=2, col=2)

        # 6. Типы домов
        house_dist = self.df['house_type'].value_counts()
        fig.add_trace(go.Bar(x=house_dist.values, y=house_dist.index, orientation='h', name='Типы домов'), row=2, col=3)

        # 7. Цены по районам
        for district in self.df['district'].unique():
            district_data = self.df[self.df['district'] == district]['price_per_sqm']
            fig.add_trace(go.Box(x=district_data, name=district, showlegend=False), row=3, col=1)

        # 8. Премиум опции
        premium_features = self.df.groupby('property_class')[
            ['has_parking', 'has_playground', 'has_sports_zone']].mean()
        for i, feature in enumerate(premium_features.columns):
            fig.add_trace(go.Bar(x=premium_features.index, y=premium_features[feature], name=feature), row=3, col=2)

        fig.update_layout(height=1200, title_text="Комплексный анализ новостроек Ханты-Мансийска", showlegend=True)
        return fig

    def train_models(self):
        """Обучение моделей машинного обучения"""
        model_df = self.df.copy()

        # Кодирование категориальных переменных
        categorical_columns = ['developer', 'district', 'property_class', 'house_type', 'finishing']
        for col in categorical_columns:
            le = LabelEncoder()
            model_df[f'{col}_encoded'] = le.fit_transform(model_df[col])

        # Кодирование булевых переменных
        bool_columns = ['has_balcony', 'has_loggia', 'has_parking', 'has_playground', 'has_sports_zone']
        for col in bool_columns:
            model_df[f'{col}_encoded'] = model_df[col].astype(int)

        features = [
            'developer_encoded', 'district_encoded', 'property_class_encoded',
            'house_type_encoded', 'finishing_encoded', 'completion_year',
            'total_area', 'rooms', 'floor', 'total_floors',
            'has_balcony_encoded', 'has_loggia_encoded', 'has_parking_encoded',
            'has_playground_encoded', 'has_sports_zone_encoded'
        ]

        X = model_df[features]
        y = model_df['price_per_sqm']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=6),
            'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100, max_depth=8)
        }

        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            results[name] = {
                'MAE': mean_absolute_error(y_test, y_pred),
                'MSE': mean_squared_error(y_test, y_pred),
                'R2': r2_score(y_test, y_pred),
                'model': model
            }

        self.models = results

        # Важность признаков
        best_model = models['Random Forest']
        self.feature_importance = pd.DataFrame({
            'feature': features,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)

        return results

    def create_cluster_analysis(self):
        """Кластерный анализ застройщиков"""
        developer_segmentation = self.df.groupby('developer').agg({
            'price_per_sqm': 'mean',
            'total_area': 'mean',
            'rooms': 'mean',
            'has_parking': 'mean',
            'property_class': lambda x: (x == 'Бизнес').mean() + (x == 'Премиум').mean() * 2
        }).round(3)

        developer_segmentation.columns = ['Средняя_цена', 'Средняя_площадь', 'Ср_комнаты', 'Доля_паркинга',
                                          'Индекс_премиальности']

        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(developer_segmentation)

        kmeans = KMeans(n_clusters=3, random_state=42)
        developer_segmentation['cluster'] = kmeans.fit_predict(scaled_data)

        # Визуализация кластеров
        fig = px.scatter(
            developer_segmentation.reset_index(),
            x='Средняя_цена',
            y='Индекс_премиальности',
            color='cluster',
            size='Средняя_площадь',
            hover_name='developer',
            title='Кластеризация застройщиков по ценовой политике',
            labels={'Средняя_цена': 'Средняя цена за кв.м', 'Индекс_премиальности': 'Индекс премиальности'}
        )

        return fig, developer_segmentation

    def get_market_insights(self):
        """Получение ключевых инсайтов рынка"""
        insights = {
            'avg_price': self.df['price_per_sqm'].mean(),
            'median_price': self.df['price_per_sqm'].median(),
            'total_properties': len(self.df),
            'developers_count': self.df['developer'].nunique(),
            'districts_count': self.df['district'].nunique(),
            'top_developers': self.df.groupby('developer')['price_per_sqm'].mean().nlargest(5).to_dict(),
            'top_districts': self.df.groupby('district')['price_per_sqm'].mean().nlargest(5).to_dict(),
            'price_trend': self.df.groupby('completion_year')['price_per_sqm'].mean().to_dict()
        }
        return insights


# Инициализация анализатора
analyzer = RealEstateAnalyzer()
analyzer.generate_khanty_mansiysk_real_estate_data(1500)
analyzer.train_models()

# HTML шаблоны
main_html = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Анализ новостроек Ханты-Мансийска</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { font-family: Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }
        .dashboard-container { background: white; border-radius: 15px; padding: 20px; margin: 20px 0; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }
        .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; padding: 20px; margin: 10px; text-align: center; }
        .nav-pills .nav-link.active { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
        .chart-container { background: white; border-radius: 10px; padding: 15px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    </style>
</head>
<body>
    <nav class="navbar navbar-dark bg-dark">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1">🏠 Анализ новостроек Ханты-Мансийска</span>
        </div>
    </nav>

    <div class="container mt-4">
        <div class="dashboard-container">
            <h2 class="text-center mb-4">📊 Комплексный анализ рынка новостроек</h2>

            <!-- Статистические карточки -->
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="stat-card">
                        <h5>Средняя цена м²</h5>
                        <h3>{{ "%.0f"|format(insights.avg_price) }} ₽</h3>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="stat-card">
                        <h5>Объектов в анализе</h5>
                        <h3>{{ insights.total_properties }}</h3>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="stat-card">
                        <h5>Застройщиков</h5>
                        <h3>{{ insights.developers_count }}</h3>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="stat-card">
                        <h5>Районов</h5>
                        <h3>{{ insights.districts_count }}</h3>
                    </div>
                </div>
            </div>

            <!-- Навигация -->
            <ul class="nav nav-pills mb-4 justify-content-center">
                <li class="nav-item">
                    <a class="nav-link active" href="#dashboard" data-bs-toggle="tab">Дашборд</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="#clusters" data-bs-toggle="tab">Кластеризация</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="#ml" data-bs-toggle="tab">ML Анализ</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="#insights" data-bs-toggle="tab">Инсайты</a>
                </li>
            </ul>

            <!-- Контент -->
            <div class="tab-content">
                <!-- Дашборд -->
                <div class="tab-pane fade show active" id="dashboard">
                    <div class="chart-container">
                        {{ dashboard_plot|safe }}
                    </div>
                </div>

                <!-- Кластеризация -->
                <div class="tab-pane fade" id="clusters">
                    <div class="chart-container">
                        {{ cluster_plot|safe }}
                    </div>
                </div>

                <!-- ML Анализ -->
                <div class="tab-pane fade" id="ml">
                    <div class="row">
                        <div class="col-md-6">
                            <div class="chart-container">
                                <h5>Качество моделей прогнозирования</h5>
                                {{ ml_comparison|safe }}
                            </div>
                        </div>
                        <div class="col-md-6">
                            <div class="chart-container">
                                <h5>Важность признаков</h5>
                                {{ feature_importance_plot|safe }}
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Инсайты -->
                <div class="tab-pane fade" id="insights">
                    <div class="row">
                        <div class="col-md-6">
                            <div class="chart-container">
                                <h5>Топ-5 застройщиков по цене</h5>
                                <ul class="list-group">
                                    {% for developer, price in insights.top_developers.items() %}
                                    <li class="list-group-item d-flex justify-content-between align-items-center">
                                        {{ developer }}
                                        <span class="badge bg-primary rounded-pill">{{ "%.0f"|format(price) }} ₽/м²</span>
                                    </li>
                                    {% endfor %}
                                </ul>
                            </div>
                        </div>
                        <div class="col-md-6">
                            <div class="chart-container">
                                <h5>Топ-5 районов по цене</h5>
                                <ul class="list-group">
                                    {% for district, price in insights.top_districts.items() %}
                                    <li class="list-group-item d-flex justify-content-between align-items-center">
                                        {{ district }}
                                        <span class="badge bg-success rounded-pill">{{ "%.0f"|format(price) }} ₽/м²</span>
                                    </li>
                                    {% endfor %}
                                </ul>
                            </div>
                        </div>
                    </div>
                    <div class="chart-container mt-4">
                        <h5>Динамика цен по годам сдачи</h5>
                        <div class="table-responsive">
                            <table class="table table-striped">
                                <thead>
                                    <tr>
                                        {% for year, price in insights.price_trend.items() %}
                                        <th>{{ year }} год</th>
                                        {% endfor %}
                                    </tr>
                                </thead>
                                <tbody>
                                    <tr>
                                        {% for year, price in insights.price_trend.items() %}
                                        <td>{{ "%.0f"|format(price) }} ₽/м²</td>
                                        {% endfor %}
                                    </tr>
                                </tbody>
                            </table>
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


# Маршруты Flask
@app.route('/')
def main():
    """Главная страница с дашбордом"""
    # Создаем визуализации
    dashboard_plot = analyzer.create_comprehensive_dashboard().to_html(full_html=False)
    cluster_plot, cluster_data = analyzer.create_cluster_analysis()
    cluster_plot = cluster_plot.to_html(full_html=False)

    # Создаем график сравнения моделей
    ml_comparison_df = pd.DataFrame({
        'Model': list(analyzer.models.keys()),
        'R2': [analyzer.models[model]['R2'] for model in analyzer.models.keys()]
    })
    ml_comparison_fig = px.bar(ml_comparison_df, x='R2', y='Model', orientation='h',
                               title='Сравнение качества моделей (R²)')
    ml_comparison = ml_comparison_fig.to_html(full_html=False)

    # График важности признаков
    feature_importance_fig = px.bar(analyzer.feature_importance.head(10),
                                    x='importance', y='feature',
                                    title='Топ-10 важнейших факторов стоимости')
    feature_importance_plot = feature_importance_fig.to_html(full_html=False)

    # Получаем инсайты
    insights = analyzer.get_market_insights()

    return render_template_string(
        main_html,
        dashboard_plot=dashboard_plot,
        cluster_plot=cluster_plot,
        ml_comparison=ml_comparison,
        feature_importance_plot=feature_importance_plot,
        insights=insights
    )


@app.route('/api/v1/properties')
@api_key_required
def api_properties():
    """API для получения данных о недвижимости"""
    try:
        filters = {
            'district': request.args.get('district'),
            'property_class': request.args.get('property_class'),
            'rooms': request.args.get('rooms', type=int),
            'price_min': request.args.get('price_min', type=float),
            'price_max': request.args.get('price_max', type=float),
            'developer': request.args.get('developer')
        }

        # Применяем фильтры
        filtered_df = analyzer.df.copy()
        if filters['district']:
            filtered_df = filtered_df[filtered_df['district'] == filters['district']]
        if filters['property_class']:
            filtered_df = filtered_df[filtered_df['property_class'] == filters['property_class']]
        if filters['rooms']:
            filtered_df = filtered_df[filtered_df['rooms'] == filters['rooms']]
        if filters['developer']:
            filtered_df = filtered_df[filtered_df['developer'] == filters['developer']]
        if filters['price_min']:
            filtered_df = filtered_df[filtered_df['price_per_sqm'] >= filters['price_min']]
        if filters['price_max']:
            filtered_df = filtered_df[filtered_df['price_per_sqm'] <= filters['price_max']]

        properties = filtered_df.to_dict('records')

        response = {
            'status': 'success',
            'count': len(properties),
            'filters': {k: v for k, v in filters.items() if v is not None},
            'data': properties
        }

        return jsonify(response)

    except Exception as e:
        logger.error(f"API properties error: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/v1/statistics')
@api_key_required
def api_statistics():
    """API для получения статистики"""
    try:
        stats = {
            'total_properties': len(analyzer.df),
            'avg_price_per_sqm': analyzer.df['price_per_sqm'].mean(),
            'by_developer': analyzer.df.groupby('developer').size().to_dict(),
            'by_district': analyzer.df.groupby('district')['price_per_sqm'].mean().to_dict(),
            'by_property_class': analyzer.df.groupby('property_class').size().to_dict(),
            'ml_models_performance': {
                name: {k: v for k, v in model.items() if k != 'model'}
                for name, model in analyzer.models.items()
            }
        }

        return jsonify({'status': 'success', 'data': stats})

    except Exception as e:
        logger.error(f"API statistics error: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/v1/predict', methods=['POST'])
@api_key_required
def api_predict():
    """API для прогнозирования цены"""
    try:
        data = request.get_json()

        # Здесь должна быть логика предсказания на основе обученных моделей
        # Для демонстрации вернем среднюю цену
        predicted_price = analyzer.df['price_per_sqm'].mean()

        return jsonify({
            'status': 'success',
            'predicted_price_per_sqm': round(predicted_price, 2),
            'message': 'Для точного предсказания необходимо передать все параметры объекта'
        })

    except Exception as e:
        logger.error(f"API predict error: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


# Маршруты аутентификации
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(username=username).first():
            return render_template_string(register_html, error='Username already exists')

        if User.query.filter_by(email=email).first():
            return render_template_string(register_html, error='Email already exists')

        api_key = jwt.encode({
            'username': username,
            'exp': datetime.utcnow() + timedelta(days=365)
        }, app.config['SECRET_KEY'], algorithm='HS256')

        user = User(
            username=username,
            email=email,
            password_hash=bcrypt.generate_password_hash(password).decode('utf-8'),
            api_key=api_key
        )

        db.session.add(user)
        db.session.commit()

        return redirect('/')

    register_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Register - Real Estate API</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container mt-5">
            <div class="row justify-content-center">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h3>Register for API Access</h3>
                        </div>
                        <div class="card-body">
                            {% if error %}
                            <div class="alert alert-danger">{{ error }}</div>
                            {% endif %}
                            <form method="POST">
                                <div class="mb-3">
                                    <label class="form-label">Username</label>
                                    <input type="text" name="username" class="form-control" required>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Email</label>
                                    <input type="email" name="email" class="form-control" required>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Password</label>
                                    <input type="password" name="password" class="form-control" required>
                                </div>
                                <button type="submit" class="btn btn-primary w-100">Register</button>
                            </form>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(register_html)


@app.route('/api_docs')
def api_docs():
    """Документация API"""
    api_docs_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>API Documentation - Анализ новостроек</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">🏠 Анализ новостроек Ханты-Мансийска</a>
            </div>
        </nav>

        <div class="container mt-4">
            <h1 class="mb-4">API Documentation</h1>

            <div class="card mb-4">
                <div class="card-header bg-primary text-white">
                    <h5>Доступные эндпоинты</h5>
                </div>
                <div class="card-body">
                    <div class="mb-3">
                        <h6>GET /api/v1/properties</h6>
                        <p><strong>Описание:</strong> Получение данных о недвижимости с фильтрацией</p>
                        <p><strong>Параметры:</strong></p>
                        <ul>
                            <li><code>district</code> - район</li>
                            <li><code>property_class</code> - класс недвижимости</li>
                            <li><code>rooms</code> - количество комнат</li>
                            <li><code>price_min</code> - минимальная цена за м²</li>
                            <li><code>price_max</code> - максимальная цена за м²</li>
                            <li><code>developer</code> - застройщик</li>
                        </ul>
                    </div>

                    <div class="mb-3">
                        <h6>GET /api/v1/statistics</h6>
                        <p><strong>Описание:</strong> Получение статистики по рынку</p>
                    </div>

                    <div class="mb-3">
                        <h6>POST /api/v1/predict</h6>
                        <p><strong>Описание:</strong> Прогнозирование цены недвижимости</p>
                    </div>
                </div>
            </div>

            <div class="card">
                <div class="card-header bg-success text-white">
                    <h5>Пример использования</h5>
                </div>
                <div class="card-body">
                    <pre><code>import requests

# Получение данных с фильтрацией
url = "http://localhost:5000/api/v1/properties"
headers = {"X-API-Key": "your-api-key"}
params = {
    "district": "Центр",
    "property_class": "Комфорт",
    "rooms": 2,
    "price_min": 80000,
    "price_max": 100000
}

response = requests.get(url, headers=headers, params=params)
data = response.json()</code></pre>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(api_docs_html)


if __name__ == '__main__':
    # Создаем тестового пользователя если нет пользователей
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
            print("API Key for admin:", test_user.api_key)

    print("Запуск приложения...")
    print("Доступные маршруты:")
    print("  • http://localhost:5000/ - Главный дашборд")
    print("  • http://localhost:5000/api_docs - Документация API")
    print("  • http://localhost:5000/register - Регистрация")

    app.run(debug=True, host='0.0.0.0', port=5000)