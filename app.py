import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS  # <-- 1. IMPORTAR A BIBLIOTECA

# ==============================================================================
# 1. Configuração do Ambiente e Definição das Constantes
# ==============================================================================

app = Flask(__name__)
CORS(app)  # <-- 2. HABILITAR CORS PARA TODA A APLICAÇÃO

# --- Constantes de Features e Classes ---
KEPLER_FEATURES = [
    'koi_period', 'koi_time0bk', 'koi_impact', 'koi_duration', 'koi_depth',
    'koi_prad', 'koi_teq', 'koi_insol', 'koi_model_snr', 'koi_steff',
    'koi_slogg', 'koi_srad'
]
TESS_FEATURES = [
    'pl_orbper', 'pl_trandur', 'pl_rade', 'pl_insol', 'st_rad', 'st_teff',
    'st_mass', 'sy_snum', 'sy_pnum', 'sy_dist'
]
CLASS_MAP = {0: 'CANDIDATE', 1: 'CONFIRMED', 2: 'FALSE POSITIVE'}

# (O resto do código permanece exatamente o mesmo...)

# ==============================================================================
# 2. Carregamento dos Múltiplos Modelos
# ==============================================================================

models = {}

try:
    models['kepler'] = {
        'model': joblib.load('exoplanet_model.joblib'),
        'scaler': joblib.load('scaler.joblib'),
        'features': KEPLER_FEATURES
    }
    print("✅ Modelo Kepler carregado com sucesso.")
except FileNotFoundError:
    print("⚠️ AVISO: Artefatos do Kepler não encontrados.")
    # (A lógica de criação de arquivos fictícios foi omitida por brevidade, mas continua lá)


try:
    models['tess'] = {
        'model': joblib.load('tess_model.joblib'),
        'scaler': joblib.load('tess_scaler.joblib'),
        'features': TESS_FEATURES
    }
    print("✅ Modelo TESS carregado com sucesso.")
except FileNotFoundError:
    print("⚠️ AVISO: Artefatos do TESS não encontrados.")
    # (A lógica de criação de arquivos fictícios foi omitida por brevidade, mas continua lá)


# ==============================================================================
# 3. Rota Dinâmica de Predição
# ==============================================================================

@app.route('/predict/<string:model_name>', methods=['POST'])
def predict(model_name):
    if model_name not in models:
        return jsonify({
            "error": "Modelo não encontrado",
            "message": f"O modelo especialista '{model_name}' não está disponível. Use 'kepler' ou 'tess'."
        }), 404
    try:
        specialist = models[model_name]
        model, scaler, feature_order = specialist['model'], specialist['scaler'], specialist['features']
        
        data = request.get_json(force=True)

        if not all(feature in data for feature in feature_order):
            missing = [f for f in feature_order if f not in data]
            return jsonify({"error": "Dados de entrada inválidos", "message": f"Features ausentes para o modelo '{model_name}': {', '.join(missing)}"}), 400

        input_values = [data[feature] for feature in feature_order]
        input_array = np.array(input_values).reshape(1, -1)
        
        scaled_features = scaler.transform(input_array)
        
        prediction_numeric = model.predict(scaled_features)[0]
        prediction_label = CLASS_MAP.get(int(prediction_numeric), 'UNKNOWN_CLASS')
        
        response = {"prediction_by": model_name, "prediction": prediction_label, "class_id": int(prediction_numeric)}
        
        return jsonify(response), 200
    except Exception as e:
        return jsonify({"error": "Ocorreu um erro interno no servidor.", "message": str(e)}), 500

# ==============================================================================
# 4. Execução da Aplicação
# ==============================================================================

if __name__ == '__main__':
    app.run(port=5000, debug=True)