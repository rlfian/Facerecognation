from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import sqlite3
import cv2
import numpy as np
import base64
import mediapipe as mp
from datetime import datetime
import json
import pickle
import os
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
import io
from PIL import Image

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY') or os.urandom(24)

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Configuration
UPLOAD_FOLDER = 'uploads'
FACES_FOLDER = os.path.join(UPLOAD_FOLDER, 'faces')
ATTENDANCE_FOLDER = os.path.join(UPLOAD_FOLDER, 'attendance')
CONFIDENCE_THRESHOLD = 0.7
ADAPTIVE_WEIGHT_OLD = 0.7
ADAPTIVE_WEIGHT_NEW = 0.3

# Create folders if they don't exist
os.makedirs(FACES_FOLDER, exist_ok=True)
os.makedirs(ATTENDANCE_FOLDER, exist_ok=True)

from time import time

RATE_LIMIT_WINDOW = 5  # 5 detik
RATE_LIMIT_MAX = 3     # max 3 request dalam 5 detik

_rate_store = {}

def is_rate_limited(ip):
    now = time()
    q = _rate_store.get(ip, [])
    q = [t for t in q if now - t < RATE_LIMIT_WINDOW]
    if len(q) >= RATE_LIMIT_MAX:
        _rate_store[ip] = q
        return True
    q.append(now)
    _rate_store[ip] = q
    return False


def get_db_conn(timeout=10):
    conn = sqlite3.connect('attendance.db', timeout=timeout, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


# Initialize database
def init_db():
    conn = get_db_conn()
    c = conn.cursor()
    
    # Users table
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nim TEXT UNIQUE,
        fullname TEXT,
        profile_embedding BLOB,
        photos TEXT,
        registered_at DATETIME
    )''')
    
    # Attendance table
    c.execute('''CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        timestamp DATETIME,
        confidence REAL,
        photo TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )''')
    
    # Pending registrations table
    c.execute('''CREATE TABLE IF NOT EXISTS pending_registrations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nim TEXT,
        fullname TEXT,
        photos TEXT,
        submitted_at DATETIME
    )''')
    
    # Admin table
    c.execute('''CREATE TABLE IF NOT EXISTS admins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password_hash TEXT
    )''')
    
    # Create default admin if not exists (username: admin, password: admin123)
    c.execute("SELECT * FROM admins WHERE username='admin'")
    if not c.fetchone():
        c.execute("INSERT INTO admins (username, password_hash) VALUES (?, ?)",
                  ('admin', generate_password_hash('admin123')))
    
    conn.commit()
    conn.close()

init_db()

# Decorator for admin authentication
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'admin_logged_in' not in session:
            return redirect(url_for('login_admin'))
        return f(*args, **kwargs)
    return decorated_function

# Helper Functions
def extract_face_landmarks(image, return_landmarks=False):
    """
    Mengembalikan embedding berbasis MediaPipe landmarks (normalized L2).
    return_landmarks: jika True, kembalikan juga objek landmarks untuk cropping/align.
    """
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)
    if not results.multi_face_landmarks:
        return (None, None) if return_landmarks else None

    lm = results.multi_face_landmarks[0].landmark
    # Flatten x,y,z in consistent order
    vec = []
    h, w = image.shape[:2]
    for p in lm:
        # scale by image size supaya embedding sensitif terhadap posisi relatif (optional)
        vec.extend([p.x, p.y, p.z])
    emb = np.asarray(vec, dtype=np.float32)
    # L2 normalize to make cosine meaningful
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    if return_landmarks:
        return emb, lm
    return emb

def calculate_brightness(image):
    """Calculate average brightness of image"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def detect_blink(landmarks_sequence):
    """Simple blink detection based on landmark movement"""
    # This is a simplified version
    # In production, you'd track eye aspect ratio (EAR) over time
    if len(landmarks_sequence) < 3:
        return False
    
    # Check for significant changes in eye landmarks
    # Landmarks 159, 145 are around eyes
    variations = []
    for i in range(len(landmarks_sequence) - 1):
        diff = np.abs(landmarks_sequence[i] - landmarks_sequence[i+1])
        variations.append(np.mean(diff))
    
    return max(variations) > 0.01  # Threshold for movement

def crop_align_face(image, landmarks):
    """Crop around eyes center using MediaPipe landmarks object list."""
    h, w = image.shape[:2]
    try:
        # contoh: index eyes sesuai MediaPipe (left eye: 33 / 133, right eye: 263 / 362), gunakan salah satu
        l_idx = 33
        r_idx = 263
        lx = int(landmarks[l_idx].x * w)
        ly = int(landmarks[l_idx].y * h)
        rx = int(landmarks[r_idx].x * w)
        ry = int(landmarks[r_idx].y * h)
        center_x = (lx + rx) // 2
        center_y = (ly + ry) // 2
        size = int(max(abs(rx - lx), 64) * 2.5)
        x1 = max(0, center_x - size // 2)
        y1 = max(0, center_y - size // 2)
        x2 = min(w, center_x + size // 2)
        y2 = min(h, center_y + size // 2)
        cropped = image[y1:y2, x1:x2]
        if cropped is None or cropped.size == 0:
            return image
        return cropped
    except Exception:
        # fallback
        return image

def compare_embeddings(embedding1, embedding2):
    """Return cosine similarity in [0,1] (1 = identical)."""
    if embedding1 is None or embedding2 is None:
        return 0.0
    e1 = np.asarray(embedding1, dtype=np.float32)
    e2 = np.asarray(embedding2, dtype=np.float32)
    # L2 normalize (defensive)
    n1 = np.linalg.norm(e1)
    n2 = np.linalg.norm(e2)
    if n1 == 0 or n2 == 0:
        return 0.0
    e1 = e1 / n1
    e2 = e2 / n2
    sim = float(np.dot(e1, e2))
    # Clamp
    return max(0.0, min(1.0, sim))

UPDATE_SIM_THRESHOLD = 0.75  # hanya update jika new sample cukup mirip

def update_embedding_adaptive(old_embedding, new_embedding, alpha_old=0.7, alpha_new=0.3):
    """Update embedding hanya bila mirip cukup tinggi. Normalize output."""
    if new_embedding is None:
        return old_embedding
    if old_embedding is None:
        e = np.asarray(new_embedding, dtype=np.float32)
        n = np.linalg.norm(e)
        return (e / n) if n > 0 else e
    # check similarity
    sim = compare_embeddings(old_embedding, new_embedding)
    if sim < UPDATE_SIM_THRESHOLD:
        # don't update if new sample looks too different
        return old_embedding
    updated = alpha_old * np.asarray(old_embedding, dtype=np.float32) + alpha_new * np.asarray(new_embedding, dtype=np.float32)
    n = np.linalg.norm(updated)
    if n > 0:
        updated = updated / n
    return updated

def is_valid_base64_image(b64_str, max_bytes=2*1024*1024):
    if ',' in b64_str:
        b64_str = b64_str.split(',')[1]
    try:
        est = (len(b64_str) * 3) / 4
        if est > max_bytes:
            return False
        img_data = base64.b64decode(b64_str, validate=True)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img is not None
    except:
        return False


def base64_to_image(base64_string):
    """Convert base64 string to OpenCV image"""
    # Remove header if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    img_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    return img

def image_to_base64(image):
    """Convert OpenCV image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login_admin', methods=['GET', 'POST'])
def login_admin():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        conn = get_db_conn()
        c = conn.cursor()
        c.execute("SELECT * FROM admins WHERE username=?", (username,))
        admin = c.fetchone()
        conn.close()
        
        if admin and check_password_hash(admin[2], password):
            session['admin_logged_in'] = True
            session['admin_username'] = username
            return redirect(url_for('admin_dashboard'))
        else:
            return render_template('login_admin.html', error='Invalid credentials')
    
    return render_template('login_admin.html')

@app.route('/logout_admin')
def logout_admin():
    session.pop('admin_logged_in', None)
    session.pop('admin_username', None)
    return redirect(url_for('login_admin'))

@app.route('/admin_dashboard')
@login_required
def admin_dashboard():
    return render_template('admin_dashboard.html')

@app.route('/pending_registrations')
@login_required
def pending_registrations():
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("SELECT * FROM pending_registrations ORDER BY submitted_at DESC")
    pending = c.fetchall()
    conn.close()
    
    return render_template('pending_registrations.html', pending=pending)

@app.route('/user_detail/<int:user_id>')
@login_required
def user_detail(user_id):
    conn = get_db_conn()
    c = conn.cursor()
    
    # Ambil data user
    c.execute("SELECT * FROM users WHERE id=?", (user_id,))
    user = c.fetchone()
    
    # Ambil riwayat absensi
    c.execute("""
        SELECT * FROM attendance 
        WHERE user_id=? 
        ORDER BY timestamp DESC 
        LIMIT 50
    """, (user_id,))
    records = c.fetchall()
    conn.close()

    # -----------------------------
    # 1. Ekstrak tanggal registrasi
    # -----------------------------
    import re, json

    def extract_date_from_filename(filename):
        match = re.search(r"_(\d{8})_(\d{6})", filename)
        if match:
            date_part = match.group(1)
            time_part = match.group(2)
            return f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
        return "Tidak diketahui"

    # Ambil list foto dari user[4]
    photos = json.loads(user[4])
    register_date = extract_date_from_filename(photos[0])

    # -----------------------------
    # 2. Perbaiki data attendance
    # -----------------------------
    attendance_fixed = []
    for att in records:
        try:
            confidence = float(att[4])
        except:
            confidence = 0.0

        attendance_fixed.append((
            att[0],  # id
            att[1],  # user_id
            att[2],  # nim / fullname
            att[3],  # timestamp
            confidence
        ))

    # -----------------------------
    # 3. Kirim data lengkap ke HTML
    # -----------------------------
    return render_template(
        "user_detail.html",
        user=user,
        attendance=attendance_fixed,
        register_date=register_date
    )



# API Routes

    ip = request.remote_addr or 'unknown'
    if is_rate_limited(ip):
             return jsonify({'success': False, 'message': 'Too many requests'}), 429

@app.route('/api/recognize', methods=['POST'])
def recognize_face():
    try:
        ip = request.remote_addr or 'unknown'
        if is_rate_limited(ip):
            return jsonify({'success': False, 'message': 'Too many requests', 'warning': 'rate_limited'}), 429

        data = request.json
        frame_base64 = data.get('frame')
        if not frame_base64:
            return jsonify({'success': False, 'message': 'No frame provided'})

        # quick validation
        if not is_valid_base64_image(frame_base64):
            return jsonify({'success': False, 'message': 'Invalid image'}, 400)

        image = base64_to_image(frame_base64)
        if image is None:
            return jsonify({'success': False, 'message': 'Could not decode image'})

        brightness = calculate_brightness(image)
        if brightness < 50:
            return jsonify({'success': False, 'message': 'Pencahayaan terlalu gelap. Tambahkan cahaya.', 'warning': 'low_light'})

        embedding, landmarks = extract_face_landmarks(image, return_landmarks=True)
        if embedding is None:
            return jsonify({'success': False, 'message': 'Wajah tidak terdeteksi. Pastikan wajah terlihat jelas.', 'warning': 'no_face'})

        conn = get_db_conn()
        c = conn.cursor()
        c.execute("SELECT id, nim, fullname, profile_embedding FROM users")
        users = c.fetchall()

        best_match = None
        best_confidence = 0.0
        for user in users:
            user_id, nim, fullname, stored_blob = user
            if stored_blob:
                try:
                    stored_emb = np.asarray(pickle.loads(stored_blob), dtype=np.float32)
                except Exception:
                    continue
                confidence = compare_embeddings(embedding, stored_emb)
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_match = {'id': user_id, 'nim': nim, 'fullname': fullname}

        if best_match and best_confidence >= CONFIDENCE_THRESHOLD:
            timestamp = datetime.now()
            # check duplicate today
            c.execute("SELECT COUNT(*) FROM attendance WHERE user_id=? AND DATE(timestamp)=DATE(?)", (best_match['id'], timestamp))
            if c.fetchone()[0]:
                conn.close()
                return jsonify({'success': False, 'message': 'Absensi sudah tercatat untuk hari ini.', 'warning': 'already_checked_in'})

            photo_filename = f"att_{best_match['id']}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
            photo_path = os.path.join(ATTENDANCE_FOLDER, photo_filename)
            cv2.imwrite(photo_path, image)

            c.execute("""SELECT COUNT(*) FROM attendance 
             WHERE user_id=? AND DATE(timestamp)=DATE(?)""",
          (best_match['id'], timestamp))
            already_today = c.fetchone()[0]

            if already_today:
                conn.close()
                return jsonify({
                    'success': False,
                    'message': 'Absensi sudah tercatat untuk hari ini.',
                    'warning': 'already_checked_in'
                })


            c.execute("INSERT INTO attendance (user_id, timestamp, confidence, photo) VALUES (?, ?, ?, ?)",
                      (best_match['id'], timestamp, best_confidence, photo_filename))
            # Adaptive update: get old embedding, update only if similar enough
            c.execute("SELECT profile_embedding FROM users WHERE id=?", (best_match['id'],))
            row = c.fetchone()
            if row and row[0]:
                try:
                    old_emb = np.asarray(pickle.loads(row[0]), dtype=np.float32)
                except Exception:
                    old_emb = None
            else:
                old_emb = None
            new_emb = update_embedding_adaptive(old_emb, embedding)
            if new_emb is not None and (old_emb is None or not np.array_equal(new_emb, old_emb)):
                c.execute("UPDATE users SET profile_embedding=? WHERE id=?", (pickle.dumps(new_emb.astype(np.float32)), best_match['id']))
            conn.commit()
            conn.close()

            return jsonify({'success': True, 'user': best_match, 'confidence': round(best_confidence * 100, 2),
                            'message': f"Selamat datang, {best_match['fullname']}!"})
        else:
            conn.close()
            return jsonify({'success': False, 'message': 'Wajah tidak dikenali. Silakan registrasi terlebih dahulu.', 'warning': 'not_recognized'})
    except Exception as e:
        logging.exception("recognize_face error")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})
    
@app.route('/api/recognize_photo', methods=['POST'])
def recognize_photo():
    data = request.json
    img_base64 = data.get("image")

    if not img_base64:
        return jsonify({'success': False, 'message': 'Tidak ada gambar'})

    image = base64_to_image(img_base64)
    if image is None:
        return jsonify({'success': False, 'message': 'Gambar tidak valid'})

    embedding, _ = extract_face_landmarks(image, return_landmarks=True)
    if embedding is None:
        return jsonify({'success': False, 'message': 'Wajah tidak terdeteksi'})

    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    c.execute("SELECT id, nim, fullname, profile_embedding FROM users")
    users = c.fetchall()

    best_match = None
    best_conf = 0

    for u in users:
        uid, nim, fullname, emb_blob = u
        if emb_blob:
            stored = np.array(pickle.loads(emb_blob))
            sim = compare_embeddings(embedding, stored)
            if sim > best_conf:
                best_conf = sim
                best_match = {'id': uid, 'nim': nim, 'fullname': fullname}

    if best_conf < CONFIDENCE_THRESHOLD:
        conn.close()
        return jsonify({'success': False, 'message': 'Wajah tidak dikenali'})

    timestamp = datetime.now()
    c.execute("INSERT INTO attendance (user_id, timestamp, confidence) VALUES (?, ?, ?)",
              (best_match['id'], timestamp, best_conf))
    conn.commit()
    conn.close()

    return jsonify({'success': True, 'user': best_match, 'confidence': best_conf})



@app.route('/api/register_face', methods=['POST'])
def register_face():
    try:
        data = request.json
        nim = data.get('nim')
        fullname = data.get('fullname')
        photos_base64 = data.get('photos', [])
        
        # Validasi jumlah foto
        if not photos_base64 or len(photos_base64) < 5:
            return jsonify({'success': False, 'message': 'Minimal 5 foto diperlukan'}), 400

        # Validasi semua foto base64 sebelum disimpan
        for img_b64 in photos_base64:
            if not is_valid_base64_image(img_b64):
                return jsonify({'success': False, 'message': 'Salah satu foto tidak valid'}), 400

        # Cek NIM di database
        conn = get_db_conn()
        c = conn.cursor()

        c.execute("SELECT id FROM users WHERE nim=?", (nim,))
        if c.fetchone():
            conn.close()
            return jsonify({'success': False, 'message': 'NIM sudah terdaftar'})

        c.execute("SELECT id FROM pending_registrations WHERE nim=?", (nim,))
        if c.fetchone():
            conn.close()
            return jsonify({'success': False, 'message': 'NIM sudah dalam antrian pendaftaran'})

        # Simpan foto
        photo_filenames = []
        for idx, img_b64 in enumerate(photos_base64):
            image = base64_to_image(img_b64)
            if image is None:
                continue

            filename = f"reg_{nim}_{idx}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            filepath = os.path.join(FACES_FOLDER, filename)
            cv2.imwrite(filepath, image)
            photo_filenames.append(filename)

        # Masukkan ke pending registrations
        photos_json = json.dumps(photo_filenames)

        c.execute("""
            INSERT INTO pending_registrations (nim, fullname, photos, submitted_at)
            VALUES (?, ?, ?, ?)
        """, (nim, fullname, photos_json, datetime.now()))

        conn.commit()
        conn.close()

        return jsonify({
            'success': True,
            'message': 'Pendaftaran berhasil! Menunggu persetujuan admin.'
        })

    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})
    
@app.route('/api/admin/delete_user/<int:user_id>', methods=['DELETE'])
@login_required
def delete_user(user_id):
    try:
        conn = get_db_conn()
        c = conn.cursor()

        # cek user ada atau tidak
        c.execute("SELECT * FROM users WHERE id=?", (user_id,))
        user = c.fetchone()
        if not user:
            conn.close()
            return jsonify({'success': False, 'message': 'User tidak ditemukan'})

        # hapus absensi milik user tsb
        c.execute("DELETE FROM attendance WHERE user_id=?", (user_id,))

        # hapus user
        c.execute("DELETE FROM users WHERE id=?", (user_id,))
        
        conn.commit()
        conn.close()

        return jsonify({'success': True, 'message': 'User berhasil dihapus!'})

    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})


@app.route('/api/admin/approve_registration/<int:reg_id>', methods=['POST'])
@login_required
def approve_registration(reg_id):
    try:
        conn = get_db_conn()
        c = conn.cursor()

        # Ambil pending data
        c.execute("SELECT * FROM pending_registrations WHERE id=?", (reg_id,))
        pending = c.fetchone()

        if not pending:
            conn.close()
            return jsonify({'success': False, 'message': 'Registration not found'})

        nim, fullname, photos_json = pending[1], pending[2], pending[3]
        photo_filenames = json.loads(photos_json)

        # Generate embedding dari foto-foto
        embeddings = []
        for filename in photo_filenames:
            filepath = os.path.join(FACES_FOLDER, filename)
            image = cv2.imread(filepath)
            if image is None:
                continue
            emb, lm = extract_face_landmarks(image, return_landmarks=True)
            if emb is None:
                continue
            embeddings.append(emb)

        if len(embeddings) < 2:
            conn.close()
            return jsonify({'success': False, 'message': 'Tidak cukup foto valid untuk membuat embedding'})

        mean_embedding = np.mean(np.stack(embeddings), axis=0)
        mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        embedding_blob = pickle.dumps(mean_embedding.astype(np.float32))

        # INSERT USER YANG BENAR
        c.execute("""
            INSERT INTO users (nim, fullname, registered_at, profile_embedding)
            VALUES (?, ?, ?, ?)
        """, (
            nim,
            fullname,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            embedding_blob
        ))
        
        # Hapus dari pending
        c.execute("DELETE FROM pending_registrations WHERE id=?", (reg_id,))

        conn.commit()
        conn.close()

        return jsonify({'success': True, 'message': 'User approved successfully'})

    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})


@app.route('/api/admin/users', methods=['GET'])
@login_required
def get_users():
    search = request.args.get('search', '')
    
    conn = get_db_conn()
    c = conn.cursor()
    
    if search:
        c.execute("""SELECT id, nim, fullname, registered_at 
                    FROM users 
                    WHERE nim LIKE ? OR fullname LIKE ?
                    ORDER BY registered_at DESC""",
                 (f'%{search}%', f'%{search}%'))
    else:
        c.execute("""SELECT id, nim, fullname, registered_at 
                    FROM users 
                    ORDER BY registered_at DESC""")
    
    users = c.fetchall()
    conn.close()
    
    users_list = []
    for user in users:
        users_list.append({
            'id': user[0],
            'nim': user[1],
            'fullname': user[2],
            'registered_at': user[3]
        })
    
    return jsonify({'success': True, 'users': users_list})

@app.route('/api/admin/attendance', methods=['GET'])
@login_required
def get_attendance():
    date_from = request.args.get('date_from', '')
    date_to = request.args.get('date_to', '')
    search = request.args.get('search', '')
    
    conn = get_db_conn()
    c = conn.cursor()
    
    query = """SELECT a.id, u.nim, u.fullname, a.timestamp, a.confidence, a.photo
               FROM attendance a
               JOIN users u ON a.user_id = u.id
               WHERE 1=1"""
    
    params = []
    
    if date_from:
        query += " AND DATE(a.timestamp) >= ?"
        params.append(date_from)
    
    if date_to:
        query += " AND DATE(a.timestamp) <= ?"
        params.append(date_to)
    
    if search:
        query += " AND (u.nim LIKE ? OR u.fullname LIKE ?)"
        params.extend([f'%{search}%', f'%{search}%'])
    
    query += " ORDER BY a.timestamp DESC LIMIT 1000"
    
    c.execute(query, params)
    attendance = c.fetchall()
    conn.close()
    
    attendance_list = []
    for record in attendance:
        attendance_list.append({
            'id': record[0],
            'nim': record[1],
            'fullname': record[2],
            'timestamp': record[3],
            'confidence': round(record[4] * 100, 2),
            'photo': record[5]
        })
    
    return jsonify({'success': True, 'attendance': attendance_list})

@app.route('/api/admin/stats', methods=['GET'])
@login_required
def get_stats():
    conn = get_db_conn()
    c = conn.cursor()
    
    # Total users
    c.execute("SELECT COUNT(*) FROM users")
    total_users = c.fetchone()[0]
    
    # Total attendance today
    c.execute("""SELECT COUNT(*) FROM attendance 
                WHERE DATE(timestamp) = DATE('now')""")
    today_attendance = c.fetchone()[0]
    
    # Pending registrations
    c.execute("SELECT COUNT(*) FROM pending_registrations")
    pending_count = c.fetchone()[0]
    
    # Attendance per day (last 7 days)
    c.execute("""SELECT DATE(timestamp) as date, COUNT(*) as count
                FROM attendance
                WHERE timestamp >= DATE('now', '-7 days')
                GROUP BY DATE(timestamp)
                ORDER BY date""")
    daily_attendance = c.fetchall()
    
    # Top users by attendance
    c.execute("""SELECT u.fullname, COUNT(*) as count
                FROM attendance a
                JOIN users u ON a.user_id = u.id
                GROUP BY u.id
                ORDER BY count DESC
                LIMIT 10""")
    top_users = c.fetchall()
    
    conn.close()
    
    return jsonify({
        'success': True,
        'stats': {
            'total_users': total_users,
            'today_attendance': today_attendance,
            'pending_registrations': pending_count,
            'daily_attendance': [{'date': d[0], 'count': d[1]} for d in daily_attendance],
            'top_users': [{'name': u[0], 'count': u[1]} for u in top_users]
        }
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
