# app.py
from flask import Flask, jsonify
from routes.detect_route import detect_bp

app = Flask(__name__)
app.register_blueprint(detect_bp)

@app.route("/ping")
def ping():
    return jsonify({"status": "ok", "message": "Grain Detection API running"})

if __name__ == "__main__":
    print("\n Grain Detection API")
    print("=" * 40)
    print("Endpoints:")
    print("  GET  /ping           - health check")
    print("  GET  /health         - model status")
    print("  POST /detect-upload  - detect grains")
    print("=" * 40)
    app.run(debug=True, host="0.0.0.0", port=8886)
