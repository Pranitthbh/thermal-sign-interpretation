import base64
import os
import sqlite3
import tempfile
from datetime import timedelta
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, request, redirect, url_for, render_template, session, flash
import numpy as np
import cv2
from tensorflow import keras
import pyttsx3
def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# ==========================
# Configuration
# ==========================
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_ROOT, 'users.db')
MODEL_PATH = os.path.join(APP_ROOT, 'mobilenet.h5')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
IMG_HEIGHT = 128
IMG_WIDTH = 128
CLASS_NAMES = ['FIST', 'ONE', 'PALM', 'SUPER']
SIGNS = {'FIST': '✊', 'ONE': '☝️', 'PALM': '✋', 'SUPER': '👌'}

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB
app.permanent_session_lifetime = timedelta(days=7)

# ==========================
# Database helpers
# ==========================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def create_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    pw_hash = generate_password_hash(password)
    try:
        c.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (username, pw_hash))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def verify_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT id, password_hash FROM users WHERE username = ?', (username,))
    row = c.fetchone()
    conn.close()
    if row:
        user_id, pw_hash = row
        if check_password_hash(pw_hash, password):
            return user_id
    return None

# ==========================
# Model load
# ==========================
print('Loading Keras model...')
if not os.path.exists(MODEL_PATH):
    print(f'Error: model not found at {MODEL_PATH}. Place mobilenet.h5 next to this script.')
    model = None
else:
    model = keras.models.load_model(MODEL_PATH, compile=False)
    print('Model loaded successfully.')

# ==========================
# Utility functions
# ==========================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image_for_model(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError('Uploaded image cannot be read')
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = cv2.equalizeHist(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img

def predict_from_path(img_path):
    if model is None:
        return None, None
    x = preprocess_image_for_model(img_path)
    preds = model.predict(x)
    idx = int(np.argmax(preds, axis=1)[0])
    conf = float(np.max(preds))
    return CLASS_NAMES[idx], conf

# ==========================
# Routes
# ==========================
@app.route('/')
def index():
    return render_template('index.html', signs=SIGNS)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        if not username or not password:
            flash('Please provide username and password', 'danger')
            return redirect(url_for('register'))
        ok = create_user(username, password)
        if not ok:
            flash('Username already exists', 'danger')
            return redirect(url_for('register'))
        flash('Registration successful. Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        user_id = verify_user(username, password)
        if user_id:
            session.permanent = True
            session['user_id'] = user_id
            session['username'] = username
            flash('Login successful', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out', 'success')
    return redirect(url_for('index'))

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('image')
    if file is None or file.filename == '':
        flash('Please choose an image first.', 'danger')
        return redirect(url_for('index'))
    if not allowed_file(file.filename):
        flash('This file type is not supported. Please use a PNG, JPG, JPEG or BMP image.', 'danger')
        return redirect(url_for('index'))

    data = file.read()
    try:
        # Uploads can show real people, so the image is deleted right after the prediction.
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'upload')
            with open(path, 'wb') as f:
                f.write(data)
            pred_class, conf = predict_from_path(path)
    except Exception:
        app.logger.exception('Prediction failed')
        flash('We could not read this image. Please try another one.', 'danger')
        return redirect(url_for('index'))

    if pred_class is None:
        flash('The model file (mobilenet.h5) is missing, so predictions are not available.', 'danger')
        return redirect(url_for('index'))

    ext = file.filename.rsplit('.', 1)[1].lower()
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
    image_data = f'data:{mime};base64,{base64.b64encode(data).decode()}'
    return render_template('index.html', signs=SIGNS, pred_class=pred_class, confidence=conf, image_data=image_data)

@app.errorhandler(413)
def file_too_large(error):
    flash('This image is too large. The limit is 10 MB.', 'danger')
    return redirect(url_for('index'))

# ==========================
# Startup
# ==========================
if __name__ == '__main__':
    init_db()
    app.run(debug=True)


