from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, session
import cv2
import os
import json
import hashlib
import datetime
from functools import wraps
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'secureguard_secret_2024')

# ─────────────────────────────────────────────
# Import core modules (safe imports)
# ─────────────────────────────────────────────
try:
    from core.motion_detector import MotionDetector
    motion_detector = MotionDetector()
except Exception as e:
    print(f"[WARN] MotionDetector not loaded: {e}")
    motion_detector = None

try:
    from core.face_recognizer import FaceRecognizer
    face_recognizer = FaceRecognizer()
except Exception as e:
    print(f"[WARN] FaceRecognizer not loaded: {e}")
    face_recognizer = None

try:
    from core.alert_manager import AlertManager
    alert_manager = AlertManager()
except Exception as e:
    print(f"[WARN] AlertManager not loaded: {e}")
    alert_manager = None

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH  = os.path.join(DATA_DIR, 'database.db')
CAPTURES_DIR = os.path.join(DATA_DIR, 'captures')
FACES_DIR    = os.path.join(DATA_DIR, 'known_faces')
SETTINGS_FILE = os.path.join(DATA_DIR, 'settings.json')
CREDS_FILE    = os.path.join(DATA_DIR, 'credentials.json')
ALERTS_FILE   = os.path.join(DATA_DIR, 'alerts.json')

for d in [DATA_DIR, CAPTURES_DIR, FACES_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────
camera = None

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera

# ─────────────────────────────────────────────
# Credentials helpers
# ─────────────────────────────────────────────
DEFAULT_CREDS = {
    'username': 'admin',
    'password': hash_password('Admin@1234')
}

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def load_credentials() -> dict:
    if os.path.exists(CREDS_FILE):
        try:
            with open(CREDS_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return DEFAULT_CREDS.copy()

def save_credentials(creds: dict):
    with open(CREDS_FILE, 'w') as f:
        json.dump(creds, f, indent=2)

# ─────────────────────────────────────────────
# Settings helpers
# ─────────────────────────────────────────────
DEFAULT_SETTINGS = {
    'email_alerts': True,
    'telegram_alerts': True,
    'sound_alerts': True,
    'voice_alerts': False,
    'sender_email': os.getenv('EMAIL_SENDER', ''),
    'receiver_email': os.getenv('EMAIL_RECEIVER', ''),
}

def load_settings() -> dict:
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return DEFAULT_SETTINGS.copy()

def save_settings_to_file(data: dict):
    current = load_settings()
    current.update(data)
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(current, f, indent=2)

# ─────────────────────────────────────────────
# Alerts helpers
# ─────────────────────────────────────────────
def load_alerts() -> list:
    if os.path.exists(ALERTS_FILE):
        try:
            with open(ALERTS_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_alert(alert_type: str, message: str):
    alerts = load_alerts()
    entry = {
        'id': f"{datetime.datetime.now().timestamp()}",
        'type': alert_type,
        'message': message,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    alerts.insert(0, entry)
    alerts = alerts[:500]  # keep last 500
    with open(ALERTS_FILE, 'w') as f:
        json.dump(alerts, f, indent=2)
    return entry

# ─────────────────────────────────────────────
# Auth decorator
# ─────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────
# VIDEO STREAM GENERATOR
# ─────────────────────────────────────────────
def generate_frames():
    cam = get_camera()
    while True:
        success, frame = cam.read()
        if not success:
            break

        # Motion detection
        if motion_detector:
            try:
                frame, motion_detected = motion_detector.detect(frame)
                if motion_detected:
                    save_alert('motion', 'Motion detected in camera view')
                    if alert_manager:
                        alert_manager.send_motion_alert()
            except Exception:
                pass

        # Face recognition
        if face_recognizer:
            try:
                frame, faces = face_recognizer.recognize(frame)
                for name in faces:
                    if name.lower() == 'unknown':
                        save_alert('unknown', f'Unknown person detected!')
                        if alert_manager:
                            alert_manager.send_face_alert(name, frame)
                    else:
                        save_alert('known', f'Known person detected: {name}')
            except Exception:
                pass

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ─────────────────────────────────────────────
# ROUTES — Auth
# ─────────────────────────────────────────────
@app.route('/')
def index():
    if 'logged_in' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        creds = load_credentials()

        if username == creds['username'] and hash_password(password) == creds['password']:
            session['logged_in'] = True
            session['username'] = username
            session.permanent = False  # session cleared on browser close
            return redirect(url_for('dashboard'))
        else:
            error = 'Invalid username or password'

    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    response = redirect(url_for('login'))
    # Prevent back button after logout
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# ─────────────────────────────────────────────
# ROUTES — Main Pages
# ─────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    alerts = load_alerts()
    stats = {
        'total_alerts': len(alerts),
        'motion_count': sum(1 for a in alerts if a.get('type') == 'motion'),
        'unknown_count': sum(1 for a in alerts if a.get('type') == 'unknown'),
        'known_count': sum(1 for a in alerts if a.get('type') == 'known'),
    }
    return render_template('dashboard.html', stats=stats, alerts=alerts[:10])

@app.route('/live')
@login_required
def live():
    return render_template('live.html')

@app.route('/alerts')
@login_required
def alerts_page():
    alerts = load_alerts()
    filter_type = request.args.get('filter', 'all')
    if filter_type != 'all':
        alerts = [a for a in alerts if a.get('type') == filter_type]
    return render_template('alerts.html', alerts=alerts, filter_type=filter_type)

@app.route('/faces')
@login_required
def faces():
    known_faces = []
    if os.path.exists(FACES_DIR):
        known_faces = [
            f.replace('.jpg', '').replace('.png', '').replace('_', ' ')
            for f in os.listdir(FACES_DIR)
            if f.lower().endswith(('.jpg', '.png', '.jpeg'))
        ]
    return render_template('faces.html', known_faces=known_faces)

@app.route('/settings')
@login_required
def settings():
    return render_template('settings.html', settings=load_settings())

# ─────────────────────────────────────────────
# ROUTES — Video & Snapshots
# ─────────────────────────────────────────────
@app.route('/video_feed')
@login_required
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/capture_snapshot')
@login_required
def capture_snapshot():
    try:
        cam = get_camera()
        success, frame = cam.read()
        if success:
            ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'snapshot_{ts}.jpg'
            filepath = os.path.join(CAPTURES_DIR, filename)
            cv2.imwrite(filepath, frame)
            save_alert('snapshot', f'Snapshot saved: {filename}')
            return jsonify({'success': True, 'message': f'Snapshot saved: {filename}', 'filename': filename})
        else:
            return jsonify({'success': False, 'message': 'Camera not available'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# ─────────────────────────────────────────────
# ROUTES — Alerts API
# ─────────────────────────────────────────────
@app.route('/get_alerts')
@login_required
def get_alerts():
    alerts = load_alerts()
    since = request.args.get('since')
    if since:
        try:
            alerts = [a for a in alerts if float(a.get('id', 0)) > float(since)]
        except Exception:
            pass
    return jsonify({'alerts': alerts[:20]})

@app.route('/clear_logs', methods=['POST'])
@login_required
def clear_logs():
    try:
        with open(ALERTS_FILE, 'w') as f:
            json.dump([], f)
        return jsonify({'success': True, 'message': 'All logs cleared'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# ─────────────────────────────────────────────
# ROUTES — Password Change
# ─────────────────────────────────────────────
@app.route('/change_password', methods=['POST'])
@login_required
def change_password():
    try:
        data = request.get_json()
        current_password = data.get('current_password', '')
        new_password = data.get('new_password', '')

        if not current_password or not new_password:
            return jsonify({'success': False, 'message': 'All fields are required'})

        if len(new_password) < 8:
            return jsonify({'success': False, 'message': 'Password must be at least 8 characters'})

        creds = load_credentials()

        if hash_password(current_password) != creds['password']:
            return jsonify({'success': False, 'message': 'Current password is incorrect'})

        creds['password'] = hash_password(new_password)
        save_credentials(creds)
        save_alert('security', 'Admin password changed successfully')

        return jsonify({'success': True, 'message': 'Password updated successfully'})

    except Exception as e:
        return jsonify({'success': False, 'message': f'Server error: {str(e)}'})

# ─────────────────────────────────────────────
# ROUTES — Settings API
# ─────────────────────────────────────────────
@app.route('/save_settings', methods=['POST'])
@login_required
def save_settings():
    try:
        data = request.get_json()
        allowed_keys = ['email_alerts', 'telegram_alerts', 'sound_alerts', 'voice_alerts']
        filtered = {k: v for k, v in data.items() if k in allowed_keys}
        save_settings_to_file(filtered)
        return jsonify({'success': True, 'message': 'Settings saved'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/save_email_config', methods=['POST'])
@login_required
def save_email_config():
    try:
        data = request.get_json()
        allowed_keys = ['sender_email', 'receiver_email', 'email_password']
        filtered = {k: v for k, v in data.items() if k in allowed_keys}
        save_settings_to_file(filtered)

        # Also update .env if possible
        env_path = os.path.join(BASE_DIR, '.env')
        if os.path.exists(env_path) and 'sender_email' in filtered:
            try:
                with open(env_path, 'r') as f:
                    lines = f.readlines()
                new_lines = []
                for line in lines:
                    if line.startswith('EMAIL_SENDER=') and 'sender_email' in filtered:
                        line = f"EMAIL_SENDER={filtered['sender_email']}\n"
                    elif line.startswith('EMAIL_RECEIVER=') and 'receiver_email' in filtered:
                        line = f"EMAIL_RECEIVER={filtered['receiver_email']}\n"
                    new_lines.append(line)
                with open(env_path, 'w') as f:
                    f.writelines(new_lines)
            except Exception:
                pass

        return jsonify({'success': True, 'message': 'Email config saved'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# ─────────────────────────────────────────────
# ROUTES — Face Management
# ─────────────────────────────────────────────
@app.route('/register_face', methods=['POST'])
@login_required
def register_face():
    try:
        name = request.form.get('name', '').strip()
        if not name:
            return jsonify({'success': False, 'message': 'Name is required'})

        file = request.files.get('image')
        if not file:
            return jsonify({'success': False, 'message': 'Image is required'})

        # Save face image
        safe_name = name.replace(' ', '_')
        filename = f'{safe_name}.jpg'
        filepath = os.path.join(FACES_DIR, filename)

        file.save(filepath)

        # Reload face recognizer
        if face_recognizer:
            face_recognizer.load_known_faces()

        save_alert('face_register', f'New face registered: {name}')
        return jsonify({'success': True, 'message': f'{name} registered successfully'})

    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/delete_face', methods=['POST'])
@login_required
def delete_face():
    try:
        data = request.get_json()
        name = data.get('name', '').strip()
        if not name:
            return jsonify({'success': False, 'message': 'Name required'})

        safe_name = name.replace(' ', '_')
        for ext in ['.jpg', '.png', '.jpeg']:
            filepath = os.path.join(FACES_DIR, f'{safe_name}{ext}')
            if os.path.exists(filepath):
                os.remove(filepath)
                if face_recognizer:
                    face_recognizer.load_known_faces()
                save_alert('face_delete', f'Face deleted: {name}')
                return jsonify({'success': True, 'message': f'{name} deleted'})

        return jsonify({'success': False, 'message': 'Face not found'})

    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# ─────────────────────────────────────────────
# ROUTES — System Info API
# ─────────────────────────────────────────────
@app.route('/system_info')
@login_required
def system_info():
    alerts = load_alerts()
    info = {
        'version': '2.0',
        'total_alerts': len(alerts),
        'known_faces': len(os.listdir(FACES_DIR)) if os.path.exists(FACES_DIR) else 0,
        'camera_status': 'online' if (camera and camera.isOpened()) else 'offline',
        'status': 'operational'
    }
    return jsonify(info)

# ─────────────────────────────────────────────
# ERROR HANDLERS
# ─────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return redirect(url_for('dashboard'))

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # Initialize default credentials if not exist
    if not os.path.exists(CREDS_FILE):
        save_credentials({
            'username': 'admin',
            'password': hash_password('Admin@1234')
        })

    print("=" * 50)
    print(" SecureGuard Pro v2.0 — Starting...")
    print(" URL: http://127.0.0.1:5000")
    print(" Login: admin / Admin@1234")
    print("=" * 50)

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )
