# models.py
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    analyses = db.relationship('Analysis', backref='user', lazy=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    analysis_type = db.Column(db.String(50), nullable=False)  # 'anova', 'regression', etc.
    input_data = db.Column(db.Text)  # JSON with input data
    results = db.Column(db.Text)  # JSON with results
    plots = db.Column(db.Text)  # JSON with plot data
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Dataset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    column_names = db.Column(db.Text)  # JSON array
    data_preview = db.Column(db.Text)  # First 10 rows as JSON
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    # file_handlers.py
    import pandas as pd
    import json
    from werkzeug.utils import secure_filename
    import os

    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

    def allowed_file(filename):
        return '.' in filename and \
            filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

    def handle_uploaded_file(file, user_id):
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join('uploads', f"{user_id}_{filename}")
            file.save(filepath)

            # Read file based on extension
            if filename.endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                df = pd.read_excel(filepath)

            # Create dataset record
            dataset = Dataset(
                user_id=user_id,
                filename=filepath,
                original_filename=filename,
                column_names=json.dumps(df.columns.tolist()),
                data_preview=df.head(10).to_json(orient='records')
            )

            return dataset, df
        return None, None

    # report_generator.py
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    import matplotlib.pyplot as plt
    import io
    import base64

    class ReportGenerator:
        def __init__(self, analysis_data):
            self.analysis_data = analysis_data
            self.styles = getSampleStyleSheet()

        def generate_pdf_report(self):
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
            story = []

            # Title
            title = Paragraph(f"Статистический отчет: {self.analysis_data['title']}",
                              self.styles['Heading1'])
            story.append(title)
            story.append(Spacer(1, 12))

            # Methodology description
            method_desc = self._get_methodology_description()
            story.append(Paragraph(f"<b>Метод:</b> {method_desc}", self.styles['Normal']))
            story.append(Spacer(1, 12))

            # Results table
            results_table = self._create_results_table()
            story.append(results_table)
            story.append(Spacer(1, 12))

            # Plots
            for plot_data in self.analysis_data.get('plots', []):
                plot_img = self._create_plot_image(plot_data)
                story.append(plot_img)
                story.append(Spacer(1, 12))

            # Interpretation
            interpretation = self._get_interpretation()
            story.append(Paragraph(f"<b>Интерпретация:</b> {interpretation}",
                                   self.styles['Normal']))

            doc.build(story)
            return buffer.getvalue()

        def _get_methodology_description(self):
            descriptions = {
                'anova': "Дисперсионный анализ для сравнения средних значений между группами",
                'pearson': "Корреляционный анализ Пирсона для линейных зависимостей",
                'ttest': "T-тест Стьюдента для сравнения средних двух групп"
            }
            return descriptions.get(self.analysis_data['analysis_type'], "Статистический анализ")

        # clustering.py
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        import plotly.graph_objects as go

        def perform_kmeans_analysis(data, n_clusters=3):
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            clusters = kmeans.fit_predict(data)

            # Calculate metrics
            inertia = kmeans.inertia_
            silhouette = silhouette_score(data, clusters)

            # Create 3D plot if enough dimensions
            if data.shape[1] >= 3:
                fig = go.Figure(data=[go.Scatter3d(
                    x=data[:, 0], y=data[:, 1], z=data[:, 2],
                    mode='markers',
                    marker=dict(size=5, color=clusters, colorscale='Viridis')
                )])
            else:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=data[:, 0], y=data[:, 1] if data.shape[1] > 1 else [0] * len(data),
                    mode='markers',
                    marker=dict(size=10, color=clusters, colorscale='Viridis')
                ))

            return {
                'clusters': clusters.tolist(),
                'inertia': inertia,
                'silhouette_score': silhouette,
                'plot': fig.to_html(full_html=False),
                'centers': kmeans.cluster_centers_.tolist()
            }

        # time_series.py
        from statsmodels.tsa.seasonal import seasonal_decompose
        import plotly.graph_objects as go

        def time_series_decomposition(dates, values, period=12):
            series = pd.Series(values, index=pd.to_datetime(dates))
            decomposition = seasonal_decompose(series, period=period, model='additive')

            # Create subplots
            fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                                subplot_titles=['Исходный ряд', 'Тренд', 'Сезонность', 'Остатки'])

            fig.add_trace(go.Scatter(x=series.index, y=series.values, name='Исходный'), row=1, col=1)
            fig.add_trace(go.Scatter(x=decomposition.trend.index, y=decomposition.trend, name='Тренд'), row=2, col=1)
            fig.add_trace(go.Scatter(x=decomposition.seasonal.index, y=decomposition.seasonal, name='Сезонность'),
                          row=3, col=1)
            fig.add_trace(go.Scatter(x=decomposition.resid.index, y=decomposition.resid, name='Остатки'), row=4, col=1)

            fig.update_layout(height=800, title_text="Декомпозиция временного ряда")

            return {
                'trend': decomposition.trend.tolist(),
                'seasonal': decomposition.seasonal.tolist(),
                'residual': decomposition.resid.tolist(),
                'plot': fig.to_html(full_html=False)
            }

        # educational_content.py
        METHODOLOGY_GUIDES = {
            'anova': {
                'title': 'Дисперсионный анализ (ANOVA)',
                'description': 'Метод для сравнения средних значений трех и более групп',
                'assumptions': [
                    'Нормальность распределения в каждой группе',
                    'Однородность дисперсий',
                    'Независимость наблюдений'
                ],
                'interpretation': {
                    'p < 0.05': 'Статистически значимые различия между группами',
                    'p >= 0.05': 'Нет статистически значимых различий'
                },
                'example': 'Сравнение эффективности трех различных методов обучения'
            },
            'pearson': {
                'title': 'Корреляция Пирсона',
                'description': 'Мера линейной связи между двумя переменными',
                'interpretation': {
                    '0.8-1.0': 'Очень сильная корреляция',
                    '0.6-0.8': 'Сильная корреляция',
                    '0.4-0.6': 'Умеренная корреляция',
                    '0.2-0.4': 'Слабая корреляция',
                    '0.0-0.2': 'Очень слабая или отсутствует'
                }
            }
        }

        def get_methodology_guide(method_name):
            return METHODOLOGY_GUIDES.get(method_name, {})

        # Новые маршруты в app.py

        @app.route('/upload', methods=['GET', 'POST'])
        def upload_file():
            if request.method == 'POST':
                file = request.files['file']
                if file:
                    dataset, df = handle_uploaded_file(file, current_user.id)
                    if dataset:
                        db.session.add(dataset)
                        db.session.commit()
                        return jsonify({
                            'success': True,
                            'dataset_id': dataset.id,
                            'columns': dataset.column_names,
                            'preview': dataset.data_preview
                        })
            return render_template('upload.html')

        @app.route('/analysis/<int:analysis_id>/report')
        def download_report(analysis_id):
            analysis = Analysis.query.get_or_404(analysis_id)
            report_generator = ReportGenerator({
                'title': analysis.title,
                'analysis_type': analysis.analysis_type,
                'results': json.loads(analysis.results),
                'plots': json.loads(analysis.plots) if analysis.plots else []
            })

            pdf_data = report_generator.generate_pdf_report()

            response = make_response(pdf_data)
            response.headers['Content-Type'] = 'application/pdf'
            response.headers['Content-Disposition'] = \
                f'attachment; filename=report_{analysis.id}.pdf'
            return response

        @app.route('/clustering', methods=['GET', 'POST'])
        def clustering():
            if request.method == 'POST':
                selected_columns = request.form.getlist('columns')
                n_clusters = int(request.form.get('n_clusters', 3))

                # Get data from uploaded dataset or direct input
                dataset_id = request.form.get('dataset_id')
                if dataset_id:
                    dataset = Dataset.query.get(dataset_id)
                    df = pd.read_json(dataset.data_preview)
                    data = df[selected_columns].values
                else:
                    # Handle direct input
                    pass

                results = perform_kmeans_analysis(data, n_clusters)
                return render_template('clustering_results.html', results=results)

            return render_template('clustering.html')
