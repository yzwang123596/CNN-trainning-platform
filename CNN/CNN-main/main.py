from flask import Flask
from flask_cors import CORS
from scr import main_bp
import multiprocessing as mp

if __name__ == '__main__':
    mp.freeze_support()
    app = Flask(__name__)
    CORS(app)
    app.register_blueprint(main_bp)
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)


