import base64
import io
import warnings

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import dcc, html, Input, Output, State, dash_table
from scipy.stats import percentileofscore
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# SECTION 1: ANOMALY DETECTION PIPELINE LOGIC
# ==============================================================================
# ... (This entire section remains unchanged)
class DataManager:
    """Handles data loading and splitting from an in-memory file."""
    def load_data_from_stream(self, contents) -> pd.DataFrame:
        """Loads data from a Dash Upload component content string."""
        print("Loading data from stream...")
        try:
            content_type, content_string = contents.split(',')
            decoded = base64.b64decode(content_string)
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
            
            timestamp_col = df.columns[0]
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            df.set_index(timestamp_col, inplace=True)
            print(f"Data loaded successfully with {len(df)} rows.")
            return df
        except Exception as e:
            print(f"Error loading data from stream: {e}")
            raise ValueError(f"Failed to parse CSV. Please ensure it's a valid CSV with a datetime column as the first column. Error: {e}")

    @staticmethod
    def split_data(df: pd.DataFrame, train_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Splits the dataframe into a training set and the full set."""
        print("Splitting data...")
        train_df = df[:train_end]
        if train_df.empty:
            raise ValueError(f"Training data is empty. Please check the 'train_end_date' ({train_end}) and your data's time range.")
        return train_df, df

class AnomalyDetector:
    """Wraps the anomaly detection model and feature attribution logic."""
    def __init__(self, n_estimators: int = 100, contamination: float = 0.01, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=n_estimators, contamination=contamination, random_state=random_state, n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.feature_stats = {}

    def train(self, X_train: pd.DataFrame):
        """Trains the Isolation Forest model."""
        print("Training anomaly detection model...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.feature_stats['mean'] = self.scaler.mean_
        self.feature_stats['scale'] = self.scaler.scale_
        self.feature_stats['features'] = X_train.columns.tolist()
        self.model.fit(X_train_scaled)
        print("Model training complete.")

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts anomaly scores."""
        print("Calculating anomaly scores...")
        X_scaled = self.scaler.transform(X)
        scores = -self.model.decision_function(X_scaled)
        return scores

    def get_feature_contributions(self, X: pd.DataFrame) -> list[list[str]]:
        """Calculates top contributing features."""
        print("Calculating feature contributions...")
        X_scaled = (X.values - self.feature_stats['mean']) / self.feature_stats['scale']
        contributions = np.square(X_scaled)
        feature_names = np.array(self.feature_stats['features'])
        sorted_indices = np.argsort(-contributions, axis=1)
        
        top_features_list = []
        for i in range(len(X)):
            top_indices = sorted_indices[i, :3] # We only need top 3 for the dashboard
            top_features = feature_names[top_indices].tolist()
            top_features_list.append(top_features)
        return top_features_list

class AnomalyPipeline:
    """Orchestrates the entire anomaly detection process and returns a DataFrame."""
    def __init__(self):
        self.data_manager = DataManager()
        self.model = AnomalyDetector()
        self.NORMAL_PERIOD_END = '2004-01-05 23:59:59' # Hardcoded as per original script

    def run(self, contents) -> pd.DataFrame:
        """Executes the full pipeline and returns the results."""
        original_df = self.data_manager.load_data_from_stream(contents)
        train_df, full_df = self.data_manager.split_data(original_df, self.NORMAL_PERIOD_END)
        self.model.train(train_df)
        raw_scores = self.model.predict_scores(full_df)
        
        print("Scaling scores...")
        scaled_scores = np.array([percentileofscore(raw_scores, s, kind='rank') for s in raw_scores])
        
        feature_contributions = self.model.get_feature_contributions(full_df)
        
        print("Generating final dataframe...")
        output_df = original_df.copy()
        output_df['Abnormality_score'] = scaled_scores
        
        feature_cols = [f'top_feature_{i+1}' for i in range(3)]
        contrib_df = pd.DataFrame(feature_contributions, index=output_df.index, columns=feature_cols)
        
        output_df = pd.concat([output_df, contrib_df], axis=1)
        
        final_df = output_df.reset_index()
        original_timestamp_col_name = final_df.columns[0]
        final_df.rename(columns={original_timestamp_col_name: 'timestamp'}, inplace=True)
        
        print("Pipeline process complete.")
        return final_df

# ==============================================================================
# SECTION 2: DASHBOARD APP LAYOUT AND CALLBACKS
# ==============================================================================

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG], suppress_callback_exceptions=True)
server = app.server

# --- Reusable Chart Components ---
def get_kpi_cards(df):
    significant_events = df[df['Abnormality_score'].between(60, 90)].shape[0]
    severe_events = df[df['Abnormality_score'] > 90].shape[0]
    top_stress_point = df.loc[df['Abnormality_score'] > 60, 'top_feature_1'].mode().iloc[0] if not df[df['Abnormality_score'] > 60].empty else "N/A"
    avg_anomaly_score = df['Abnormality_score'].mean()

    kpi_data = [
        {"title": "🟡 Significant Events", "value": significant_events, "id": "kpi-significant"},
        {"title": "🔴 Severe Events", "value": severe_events, "id": "kpi-severe"},
        {"title": "Top Stress Point", "value": top_stress_point, "id": "kpi-stress-point"},
        {"title": "Avg. Anomaly Score", "value": f"{avg_anomaly_score:.1f}", "id": "kpi-avg-score"},
    ]

    cards = []
    for kpi in kpi_data:
        card_content = [
            html.H5(kpi['title'], className="kpi-title"),
        ]
        if kpi['id'] == 'kpi-stress-point':
            card_content.extend([
                html.H2(kpi['value'], className="kpi-value-truncate", id=kpi['id']),
                dbc.Tooltip(kpi['value'], target=kpi['id'], placement='bottom')
            ])
        else:
            card_content.append(html.H2(kpi['value'], className="kpi-value"))
        
        cards.append(
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(card_content, className="d-flex flex-column justify-content-center align-items-center text-center"), 
                    color="dark", 
                    className="h-100"
                ), 
                md=3
            )
        )
    return cards

def create_main_figure(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['timestamp'], y=df['Abnormality_score'], mode='lines',
        line=dict(color='#00B8D9', width=2), fill='tozeroy', fillcolor='rgba(0, 184, 217, 0.1)', name='Anomaly Score'
    ))
    fig.add_hrect(y0=60, y1=90, line_width=0, fillcolor="yellow", opacity=0.2, annotation_text="Significant")
    fig.add_hrect(y0=90, y1=100, line_width=0, fillcolor="red", opacity=0.2, annotation_text="Severe")
    fig.update_layout(template="plotly_dark", xaxis_title=None, yaxis_title="Abnormality Score", margin=dict(l=20, r=20, t=20, b=20), height=350, hovermode="x unified")
    return fig

def create_top_sources_bar_chart(df, top_n=10):
    anomalies = df[df['Abnormality_score'] > 60]
    if anomalies.empty:
        return go.Figure().update_layout(title="No Top Anomaly Sources", template="plotly_dark")
    source_counts = anomalies['top_feature_1'].value_counts().nlargest(top_n).sort_values(ascending=True)
    fig = px.bar(
        source_counts, x=source_counts.values, y=source_counts.index, orientation='h',
        title=f"Top {top_n} Anomaly Sources", labels={'x': 'Number of Anomalous Events', 'y': 'Source Feature'},
        text=source_counts.values
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20), yaxis={'categoryorder':'total ascending'})
    fig.update_traces(textposition='outside')
    return fig

def create_calendar_heatmap(df):
    anomalies = df[df['Abnormality_score'] > 60].copy()
    if anomalies.empty:
        return go.Figure().update_layout(title="No Anomalies to Display", template="plotly_dark")
    anomalies['date'] = anomalies['timestamp'].dt.date
    daily_counts = anomalies.groupby('date').size().reset_index(name='count')
    daily_counts['date'] = pd.to_datetime(daily_counts['date'])
    daily_counts.set_index('date', inplace=True)
    full_date_range = pd.date_range(start=daily_counts.index.min(), end=daily_counts.index.max(), freq='D')
    daily_counts = daily_counts.reindex(full_date_range, fill_value=0)
    dates, weekdays, weeks = daily_counts.index, daily_counts.index.day_name(), daily_counts.index.isocalendar().week
    fig = go.Figure(data=go.Heatmap(
        z=daily_counts['count'], x=weeks, y=weekdays, hoverongaps=False,
        hovertemplate="<b>%{y}, %{customdata}</b><br>Anomalies: %{z}<extra></extra>",
        customdata=dates.strftime('%b %d'), colorscale='Reds'
    ))
    fig.update_layout(
        title='Daily Anomaly Heatmap', template="plotly_dark",
        yaxis=dict(categoryorder='array', categoryarray= ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']),
        xaxis_title="Week Number", margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

# --- Define the layout for the empty state (before file upload) ---
empty_layout = dbc.Container(
    [
        dbc.Row(
            dbc.Col(
                html.Div(
                    [
                        html.H2("Anomaly Reliability Center", className="text-center mb-3"),
                        html.P("Please upload your time-series CSV file to begin analysis.", className="text-center text-muted mb-4"),
                        dcc.Upload(
                            id='upload-data',
                            children=dbc.Button("Upload CSV File", color="primary", className="px-4 py-2", style={'fontSize': '1.1rem'}),
                            multiple=False,
                        ),
                    ],
                    className="text-center welcome-box", # <-- APPLYING THE CSS CLASS HERE
                ),
                width="auto",
            ),
            className="justify-content-center align-items-center",
            style={"height": "80vh"},
        )
    ],
    fluid=True,
)

# --- App Layout ---
app.layout = html.Div([
    dcc.Store(id='results-store'),
    dcc.Loading(
        id="loading-spinner",
        type="cube",
        children=html.Div(id='page-content')
    )
])

# --- Callbacks ---
@app.callback(
    Output('results-store', 'data'),
    Output('page-content', 'children', allow_duplicate=True),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename'),
    prevent_initial_call=True
)
def process_uploaded_file(contents, filename):
    if contents is None:
        return dash.no_update
    print(f"Processing file: {filename}")
    try:
        pipeline = AnomalyPipeline()
        results_df = pipeline.run(contents)
        return results_df.to_json(date_format='iso', orient='split'), dash.no_update
    except Exception as e:
        print(f"Error during pipeline execution: {e}")
        error_message = dbc.Alert(f"An error occurred while processing the file: {e}", color="danger", dismissable=True, className="m-4")
        return None, html.Div([empty_layout, error_message])

@app.callback(
    Output('page-content', 'children'),
    Input('results-store', 'data')
)
def render_dashboard(json_data):
    if json_data is None:
        return empty_layout

    df = pd.read_json(io.StringIO(json_data), orient='split')
    df['timestamp'] = pd.to_datetime(df['timestamp']) 
    anomaly_log_df = df[df['Abnormality_score'] > 60][['timestamp', 'Abnormality_score', 'top_feature_1']].sort_values(by='Abnormality_score', ascending=False)
    anomaly_log_df['Abnormality_score'] = anomaly_log_df['Abnormality_score'].round(1)
    
    dashboard_layout = dbc.Container(fluid=True, children=[
        dbc.Row(dbc.Col(html.H1("🔎 Integrated Anomaly Reliability Center", className="text-center my-4"))),
        dbc.Row(get_kpi_cards(df), className="mb-4 d-flex align-items-stretch"),
        html.H3("System Health Timeline", className="mt-4"),
        html.Hr(),
        dbc.Row(dbc.Col(dcc.Graph(id='main-anomaly-chart', figure=create_main_figure(df)))),
        html.Hr(),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=create_top_sources_bar_chart(df)), md=5),
            dbc.Col(dcc.Graph(figure=create_calendar_heatmap(df)), md=7),
        ], className="mt-4"),
        html.Hr(),
        dbc.Row([
            dbc.Col([
                html.H4("Anomaly Log (Score > 60)"),
                dash_table.DataTable(
                    id='anomaly-log-table',
                    columns=[{"name": i, "id": i} for i in anomaly_log_df.columns],
                    data=anomaly_log_df.to_dict('records'),
                    style_cell={'textAlign': 'left', 'backgroundColor': '#222', 'color': 'white'},
                    style_header={'backgroundColor': '#111', 'fontWeight': 'bold'},
                    page_size=10,
                )
            ], md=5),
            dbc.Col([
                html.H4("🔍 Detailed Event Analysis"),
                dbc.Card(dbc.CardBody(id='detailed-event-card', children="Click an event on the timeline to see details."), color="dark")
            ], md=7)
        ])
    ])
    return dashboard_layout

@app.callback(
    Output('detailed-event-card', 'children'),
    Input('main-anomaly-chart', 'clickData'),
    State('results-store', 'data')
)
def update_detail_view(clickData, json_data):
    if clickData is None or json_data is None:
        return html.Div("Click an event on the timeline to see details.", style={'textAlign': 'center', 'paddingTop': '150px'})
        
    df = pd.read_json(io.StringIO(json_data), orient='split')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    clicked_timestamp = pd.to_datetime(clickData['points'][0]['x'])
    event_data = df[df['timestamp'] == clicked_timestamp].iloc[0]

    # --- NEW: Re-structured layout for the detail text ---
    
    # 1. Prepare the data values
    timestamp_str = event_data['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
    score_val = event_data['Abnormality_score']
    features = [
        event_data['top_feature_1'],
        event_data.get('top_feature_2', ''),
        event_data.get('top_feature_3', '')
    ]
    features_text = ", ".join(filter(None, features))

    # 2. Create the horizontal info row with 3 columns
    info_row = dbc.Row(
        [
            dbc.Col(
                [
                    html.P("Timestamp", className="text-muted small mb-0"),
                    html.H6(timestamp_str, className="mb-0"),
                ],
                md=4, # Takes 1/3 of the width on medium screens and up
            ),
            dbc.Col(
                [
                    html.P("Abnormality Score", className="text-muted small mb-0"),
                    html.H6(f"{score_val:.2f}", className="text-warning mb-0"),
                ],
                md=4,
            ),
            dbc.Col(
                [
                    html.P("Contributing Features", className="text-muted small mb-0"),
                    html.H6(features_text, className="mb-0", style={'fontSize': '0.9rem'}),
                ],
                md=4,
            ),
        ],
        className="mb-3", # Margin bottom to create space before the graph
    )
    
    # 3. Build the final list of children for the card
    detail_children = [info_row]
    
    # 4. Append the graph if it exists (same logic as before)
    top_feature = event_data['top_feature_1']
    if top_feature in df.columns and top_feature != 'N/A':
        time_window = df[df['timestamp'].between(clicked_timestamp - pd.Timedelta(hours=3), clicked_timestamp + pd.Timedelta(hours=3))]
        
        mini_fig = go.Figure()
        mini_fig.add_trace(go.Scatter(x=time_window['timestamp'], y=time_window[top_feature], mode='lines', name=top_feature, line=dict(color='#FFAB00')))
        mini_fig.add_vline(x=clicked_timestamp, line_width=2, line_dash="dash", line_color="red")
        
        mini_fig.update_layout(
            title=f"Behavior of '{top_feature}'",
            template="plotly_dark",
            height=200, 
            margin=dict(l=20, r=20, t=40, b=20)
        )
        detail_children.append(dcc.Graph(figure=mini_fig, config={'displayModeBar': False}))

    return detail_children

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True)