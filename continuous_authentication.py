# continuous_authentication_system.py
import numpy as np
import cv2
import librosa
import speech_recognition as sr
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import json
import pickle
import os
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================== CORE SYSTEM ARCHITECTURE ====================

class AuthenticationFactor(Enum):
    BEHAVIORAL_BIOMETRICS = "behavioral_biometrics"
    FACIAL_RECOGNITION = "facial_recognition"
    VOICE_RECOGNITION = "voice_recognition"
    KEYSTROKE_DYNAMICS = "keystroke_dynamics"
    MOUSE_DYNAMICS = "mouse_dynamics"

@dataclass
class AuthenticationScore:
    factor: AuthenticationFactor
    score: float
    confidence: float
    timestamp: datetime

class ContinuousAuthenticationSystem:
    def __init__(self):
        self.factor_weights = {
            AuthenticationFactor.FACIAL_RECOGNITION: 0.3,
            AuthenticationFactor.VOICE_RECOGNITION: 0.25,
            AuthenticationFactor.KEYSTROKE_DYNAMICS: 0.2,
            AuthenticationFactor.MOUSE_DYNAMICS: 0.15,
            AuthenticationFactor.BEHAVIORAL_BIOMETRICS: 0.1
        }
        self.threshold = 0.75
        self.scores_history = []
        
    def calculate_composite_score(self, scores: List[AuthenticationScore]) -> float:
        weighted_sum = 0.0
        total_weight = 0.0
        
        for auth_score in scores:
            weight = self.factor_weights[auth_score.factor]
            weighted_sum += auth_score.score * weight * auth_score.confidence
            total_weight += weight
            
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def authenticate_user(self, user_id: str, scores: List[AuthenticationScore]) -> bool:
        composite_score = self.calculate_composite_score(scores)
        self.scores_history.append({
            'user_id': user_id,
            'timestamp': datetime.now(),
            'composite_score': composite_score,
            'factor_scores': {score.factor.value: score.score for score in scores}
        })
        
        return composite_score >= self.threshold

# ==================== FACE RECOGNITION MODULE ====================

class FaceRecognitionEngine:
    def __init__(self):
        self.known_faces = {}
        self.load_known_faces()
        
    def extract_face_embeddings_simple(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Simplified face embedding extraction using OpenCV"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Load face detector
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return None
                
            # Extract face region and create simple embedding
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (100, 100))
            
            # Flatten and normalize
            embedding = face_resized.flatten().astype(np.float32) / 255.0
            
            return embedding
            
        except Exception as e:
            print(f"Error extracting face embeddings: {e}")
            return None
    
    def verify_liveness(self, image: np.ndarray) -> Tuple[float, float]:
        """Simple liveness detection using eye blink detection"""
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return 0.0, 1.0
                
            x, y, w, h = faces[0]
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)
            
            # Simple liveness: presence of eyes increases real score
            real_score = min(1.0, len(eyes) * 0.5)
            fake_score = 1.0 - real_score
            
            return real_score, fake_score
            
        except Exception as e:
            print(f"Error in liveness detection: {e}")
            return 0.0, 1.0
    
    def authenticate_face(self, image: np.ndarray, user_id: str) -> AuthenticationScore:
        embedding = self.extract_face_embeddings_simple(image)
        
        if embedding is None:
            return AuthenticationScore(
                AuthenticationFactor.FACIAL_RECOGNITION,
                0.0, 0.0, datetime.now()
            )
        
        real_score, fake_score = self.verify_liveness(image)
        
        if real_score < 0.3:
            return AuthenticationScore(
                AuthenticationFactor.FACIAL_RECOGNITION,
                0.0, real_score, datetime.now()
            )
        
        if user_id in self.known_faces:
            stored_embedding = self.known_faces[user_id]
            
            # Calculate cosine similarity
            similarity = np.dot(embedding, stored_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(stored_embedding) + 1e-8
            )
            
            score = max(0.0, min(1.0, (similarity + 1) / 2))
            
            return AuthenticationScore(
                AuthenticationFactor.FACIAL_RECOGNITION,
                score, real_score, datetime.now()
            )
        
        return AuthenticationScore(
            AuthenticationFactor.FACIAL_RECOGNITION,
            0.0, real_score, datetime.now()
        )
    
    def enroll_face(self, user_id: str, image: np.ndarray):
        embedding = self.extract_face_embeddings_simple(image)
        if embedding is not None:
            self.known_faces[user_id] = embedding
            self.save_known_faces()
    
    def load_known_faces(self):
        try:
            if os.path.exists("known_faces.pkl"):
                with open("known_faces.pkl", "rb") as f:
                    self.known_faces = pickle.load(f)
        except:
            self.known_faces = {}
    
    def save_known_faces(self):
        with open("known_faces.pkl", "wb") as f:
            pickle.dump(self.known_faces, f)

# ==================== VOICE RECOGNITION MODULE ====================

class VoiceRecognitionEngine:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.known_voices = {}
        self.load_known_voices()
        
    def extract_mfcc_features(self, audio_data: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        try:
            # Use librosa for MFCC extraction
            mfccs = librosa.feature.mfcc(
                y=audio_data, 
                sr=sample_rate, 
                n_mfcc=13,
                n_fft=2048,
                hop_length=512
            )
            return np.mean(mfccs.T, axis=0)  # Return mean MFCCs
        except Exception as e:
            print(f"Error extracting MFCC features: {e}")
            return np.array([])
    
    def record_audio(self, duration: int = 3) -> Optional[np.ndarray]:
        try:
            with sr.Microphone() as source:
                print("Recording audio...")
                self.recognizer.adjust_for_ambient_noise(source)
                audio = self.recognizer.record(source, duration=duration)
                
            audio_data = np.frombuffer(audio.frame_data, dtype=np.int16)
            return audio_data.astype(np.float32) / 32768.0
            
        except Exception as e:
            print(f"Error recording audio: {e}")
            return None
    
    def authenticate_voice(self, audio_data: np.ndarray, user_id: str) -> AuthenticationScore:
        try:
            features = self.extract_mfcc_features(audio_data)
            
            if features.size == 0:
                return AuthenticationScore(
                    AuthenticationFactor.VOICE_RECOGNITION,
                    0.0, 0.0, datetime.now()
                )
            
            if user_id in self.known_voices:
                stored_features = self.known_voices[user_id]
                
                # Calculate Euclidean distance similarity
                distance = np.linalg.norm(features - stored_features)
                similarity = np.exp(-distance / 10)  # Convert to similarity score
                confidence = min(1.0, similarity)
                
                return AuthenticationScore(
                    AuthenticationFactor.VOICE_RECOGNITION,
                    similarity, confidence, datetime.now()
                )
            else:
                return AuthenticationScore(
                    AuthenticationFactor.VOICE_RECOGNITION,
                    0.0, 0.0, datetime.now()
                )
                
        except Exception as e:
            print(f"Error in voice authentication: {e}")
            return AuthenticationScore(
                AuthenticationFactor.VOICE_RECOGNITION,
                0.0, 0.0, datetime.now()
            )
    
    def enroll_voice(self, user_id: str, audio_data: np.ndarray):
        features = self.extract_mfcc_features(audio_data)
        if features.size > 0:
            self.known_voices[user_id] = features
            self.save_known_voices()
    
    def load_known_voices(self):
        try:
            if os.path.exists("known_voices.pkl"):
                with open("known_voices.pkl", "rb") as f:
                    self.known_voices = pickle.load(f)
        except:
            self.known_voices = {}
    
    def save_known_voices(self):
        with open("known_voices.pkl", "wb") as f:
            pickle.dump(self.known_voices, f)

# ==================== KEYSTROKE DYNAMICS MODULE ====================

class KeystrokeDynamicsEngine:
    def __init__(self):
        self.user_profiles = {}
        self.load_user_profiles()
        
    def extract_features(self, keystroke_events: List[Dict]) -> np.ndarray:
        features = []
        
        if len(keystroke_events) < 2:
            return np.array([])
        
        key_presses = [event for event in keystroke_events if event['type'] == 'press']
        key_releases = [event for event in keystroke_events if event['type'] == 'release']
        
        # Flight time (time between key press and release)
        flight_times = []
        for press, release in zip(key_presses, key_releases):
            if press['key'] == release['key']:
                flight_time = (release['timestamp'] - press['timestamp']).total_seconds()
                flight_times.append(flight_time)
        
        # Digraph timing (time between consecutive key presses)
        digraph_times = []
        for i in range(1, len(key_presses)):
            time_diff = (key_presses[i]['timestamp'] - key_presses[i-1]['timestamp']).total_seconds()
            digraph_times.append(time_diff)
        
        # Extract features
        if flight_times:
            features.extend([
                np.mean(flight_times),
                np.std(flight_times),
                np.min(flight_times),
                np.max(flight_times)
            ])
        
        if digraph_times:
            features.extend([
                np.mean(digraph_times),
                np.std(digraph_times),
                np.min(digraph_times),
                np.max(digraph_times)
            ])
        
        # Error rate features
        total_keys = len(keystroke_events) // 2
        backspace_count = sum(1 for event in keystroke_events if event.get('key') == 'backspace')
        error_rate = backspace_count / total_keys if total_keys > 0 else 0
        
        features.append(error_rate)
        
        return np.array(features)
    
    def train_user_profile(self, user_id: str, training_data: List[List[Dict]]):
        all_features = []
        
        for session in training_data:
            features = self.extract_features(session)
            if features.size > 0:
                all_features.append(features)
        
        if all_features:
            feature_matrix = np.array(all_features)
            self.user_profiles[user_id] = {
                'mean': np.mean(feature_matrix, axis=0),
                'std': np.std(feature_matrix, axis=0),
                'model': IsolationForest(contamination=0.05, random_state=42).fit(feature_matrix)
            }
            self.save_user_profiles()
    
    def authenticate_keystrokes(self, keystroke_events: List[Dict], user_id: str) -> AuthenticationScore:
        try:
            features = self.extract_features(keystroke_events)
            
            if features.size == 0 or user_id not in self.user_profiles:
                return AuthenticationScore(
                    AuthenticationFactor.KEYSTROKE_DYNAMICS,
                    0.0, 0.0, datetime.now()
                )
            
            profile = self.user_profiles[user_id]
            
            # Calculate similarity score
            z_scores = np.abs((features - profile['mean']) / (profile['std'] + 1e-8))
            similarity = np.exp(-np.mean(z_scores))
            
            # Anomaly detection
            anomaly_score = profile['model'].score_samples([features])[0]
            anomaly_score_normalized = 1 / (1 + np.exp(-anomaly_score))
            
            final_score = (similarity + anomaly_score_normalized) / 2
            
            return AuthenticationScore(
                AuthenticationFactor.KEYSTROKE_DYNAMICS,
                final_score, final_score, datetime.now()
            )
            
        except Exception as e:
            print(f"Error in keystroke authentication: {e}")
            return AuthenticationScore(
                AuthenticationFactor.KEYSTROKE_DYNAMICS,
                0.0, 0.0, datetime.now()
            )
    
    def load_user_profiles(self):
        try:
            if os.path.exists("keystroke_profiles.pkl"):
                with open("keystroke_profiles.pkl", "rb") as f:
                    self.user_profiles = pickle.load(f)
        except:
            self.user_profiles = {}
    
    def save_user_profiles(self):
        with open("keystroke_profiles.pkl", "wb") as f:
            pickle.dump(self.user_profiles, f)

# ==================== MOUSE DYNAMICS MODULE ====================

class MouseDynamicsEngine:
    def __init__(self):
        self.user_profiles = {}
        self.load_user_profiles()
        
    def extract_features(self, mouse_events: List[Dict]) -> np.ndarray:
        if len(mouse_events) < 10:
            return np.array([])
        
        features = []
        
        x_coords = [event['x'] for event in mouse_events]
        y_coords = [event['y'] for event in mouse_events]
        timestamps = [event['timestamp'] for event in mouse_events]
        
        velocities = []
        accelerations = []
        
        for i in range(1, len(mouse_events)):
            dx = x_coords[i] - x_coords[i-1]
            dy = y_coords[i] - y_coords[i-1]
            dt = (timestamps[i] - timestamps[i-1]).total_seconds()
            
            if dt > 0:
                velocity = np.sqrt(dx**2 + dy**2) / dt
                velocities.append(velocity)
        
        for i in range(1, len(velocities)):
            dv = velocities[i] - velocities[i-1]
            dt = (timestamps[i+1] - timestamps[i]).total_seconds()
            
            if dt > 0:
                acceleration = dv / dt
                accelerations.append(acceleration)
        
        if velocities:
            features.extend([
                np.mean(velocities),
                np.std(velocities),
                np.median(velocities),
                stats.skew(velocities) if len(velocities) > 2 else 0,
                stats.kurtosis(velocities) if len(velocities) > 3 else 0
            ])
        
        if accelerations:
            features.extend([
                np.mean(accelerations),
                np.std(accelerations),
                np.median(accelerations)
            ])
        
        return np.array(features)
    
    def train_user_profile(self, user_id: str, training_data: List[List[Dict]]):
        all_features = []
        
        for session in training_data:
            features = self.extract_features(session)
            if features.size > 0:
                all_features.append(features)
        
        if all_features:
            feature_matrix = np.array(all_features)
            self.user_profiles[user_id] = {
                'mean': np.mean(feature_matrix, axis=0),
                'covariance': np.cov(feature_matrix.T) if feature_matrix.shape[0] > 1 else np.eye(feature_matrix.shape[1])
            }
            self.save_user_profiles()
    
    def authenticate_mouse_behavior(self, mouse_events: List[Dict], user_id: str) -> AuthenticationScore:
        try:
            features = self.extract_features(mouse_events)
            
            if features.size == 0 or user_id not in self.user_profiles:
                return AuthenticationScore(
                    AuthenticationFactor.MOUSE_DYNAMICS,
                    0.0, 0.0, datetime.now()
                )
            
            profile = self.user_profiles[user_id]
            
            # Calculate Mahalanobis distance
            diff = features - profile['mean']
            try:
                cov_inv = np.linalg.pinv(profile['covariance'])
                mahalanobis_dist = np.sqrt(diff @ cov_inv @ diff.T)
                similarity = np.exp(-mahalanobis_dist / 10)
            except:
                similarity = 0.5
            
            return AuthenticationScore(
                AuthenticationFactor.MOUSE_DYNAMICS,
                similarity, similarity, datetime.now()
            )
            
        except Exception as e:
            print(f"Error in mouse dynamics authentication: {e}")
            return AuthenticationScore(
                AuthenticationFactor.MOUSE_DYNAMICS,
                0.0, 0.0, datetime.now()
            )
    
    def load_user_profiles(self):
        try:
            if os.path.exists("mouse_profiles.pkl"):
                with open("mouse_profiles.pkl", "rb") as f:
                    self.user_profiles = pickle.load(f)
        except:
            self.user_profiles = {}
    
    def save_user_profiles(self):
        with open("mouse_profiles.pkl", "wb") as f:
            pickle.dump(self.user_profiles, f)

# ==================== BEHAVIORAL BIOMETRICS MODULE ====================

class BehavioralBiometricsEngine:
    def __init__(self):
        self.user_models = {}
        self.scaler = StandardScaler()
        self.load_user_models()
    
    def collect_behavioral_data(self, session_data: Dict) -> np.ndarray:
        features = []
        
        typing_speed = session_data.get('keys_pressed', 0) / max(session_data.get('session_duration', 1), 1)
        error_rate = session_data.get('errors', 0) / max(session_data.get('keys_pressed', 1), 1)
        click_frequency = session_data.get('clicks', 0) / max(session_data.get('session_duration', 1), 1)
        
        features.extend([typing_speed, error_rate, click_frequency])
        
        hour = datetime.now().hour
        features.append(1 if 9 <= hour <= 17 else 0)
        features.append(1 if datetime.now().weekday() >= 5 else 0)
        
        return np.array(features)
    
    def train_behavioral_model(self, user_id: str, training_data: List[Dict]):
        if len(training_data) < 5:
            return
        
        all_features = []
        for data in training_data:
            features = self.collect_behavioral_data(data)
            if features.size > 0:
                all_features.append(features)
        
        if all_features:
            X = np.array(all_features)
            X_scaled = self.scaler.fit_transform(X)
            
            model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
            y = np.ones(len(X))
            model.fit(X_scaled, y)
            
            self.user_models[user_id] = {
                'model': model,
                'scaler': self.scaler
            }
            self.save_user_models()
    
    def authenticate_behavior(self, session_data: Dict, user_id: str) -> AuthenticationScore:
        try:
            if user_id not in self.user_models:
                return AuthenticationScore(
                    AuthenticationFactor.BEHAVIORAL_BIOMETRICS,
                    0.0, 0.0, datetime.now()
                )
            
            features = self.collect_behavioral_data(session_data)
            model_data = self.user_models[user_id]
            X = model_data['scaler'].transform([features])
            
            model = model_data['model']
            probability = model.predict_proba(X)[0][1]
            
            return AuthenticationScore(
                AuthenticationFactor.BEHAVIORAL_BIOMETRICS,
                probability, probability, datetime.now()
            )
            
        except Exception as e:
            print(f"Error in behavioral authentication: {e}")
            return AuthenticationScore(
                AuthenticationFactor.BEHAVIORAL_BIOMETRICS,
                0.0, 0.0, datetime.now()
            )
    
    def load_user_models(self):
        try:
            if os.path.exists("behavioral_models.pkl"):
                with open("behavioral_models.pkl", "rb") as f:
                    self.user_models = pickle.load(f)
        except:
            self.user_models = {}
    
    def save_user_models(self):
        with open("behavioral_models.pkl", "wb") as f:
            pickle.dump(self.user_models, f)

# ==================== MAIN APPLICATION & DEMO ====================

class ContinuousAuthenticationDemo:
    def __init__(self):
        self.auth_system = ContinuousAuthenticationSystem()
        self.face_engine = FaceRecognitionEngine()
        self.voice_engine = VoiceRecognitionEngine()
        self.keystroke_engine = KeystrokeDynamicsEngine()
        self.mouse_engine = MouseDynamicsEngine()
        self.behavior_engine = BehavioralBiometricsEngine()
        
    def enroll_user(self, user_id: str):
        """Demo enrollment function"""
        print(f"Enrolling user: {user_id}")
        
        # Enroll face (using webcam)
        print("Please look at the camera for facial enrollment...")
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        if ret:
            self.face_engine.enroll_face(user_id, frame)
            print("Facial enrollment completed")
        cap.release()
        
        # Enroll voice
        print("Please speak for voice enrollment...")
        audio_data = self.voice_engine.record_audio()
        if audio_data is not None:
            self.voice_engine.enroll_voice(user_id, audio_data)
            print("Voice enrollment completed")
        
        # Train keystroke dynamics with sample data
        print("Training keystroke dynamics...")
        sample_keystrokes = self.generate_sample_keystrokes()
        self.keystroke_engine.train_user_profile(user_id, [sample_keystrokes])
        
        # Train mouse dynamics with sample data
        print("Training mouse dynamics...")
        sample_mouse = self.generate_sample_mouse_events()
        self.mouse_engine.train_user_profile(user_id, [sample_mouse])
        
        # Train behavioral model
        print("Training behavioral model...")
        sample_behavior = self.generate_sample_behavioral_data()
        self.behavior_engine.train_behavioral_model(user_id, [sample_behavior])
        
        print(f"User {user_id} enrollment completed!")
    
    def authenticate_user(self, user_id: str) -> bool:
        """Demo authentication function"""
        print(f"Authenticating user: {user_id}")
        auth_scores = []
        
        # Facial authentication
        print("Performing facial authentication...")
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        if ret:
            face_score = self.face_engine.authenticate_face(frame, user_id)
            auth_scores.append(face_score)
            print(f"Facial score: {face_score.score:.3f}")
        cap.release()
        
        # Voice authentication
        print("Performing voice authentication...")
        audio_data = self.voice_engine.record_audio()
        if audio_data is not None:
            voice_score = self.voice_engine.authenticate_voice(audio_data, user_id)
            auth_scores.append(voice_score)
            print(f"Voice score: {voice_score.score:.3f}")
        
        # Keystroke authentication
        print("Performing keystroke authentication...")
        keystroke_data = self.generate_sample_keystrokes()
        keystroke_score = self.keystroke_engine.authenticate_keystrokes(keystroke_data, user_id)
        auth_scores.append(keystroke_score)
        print(f"Keystroke score: {keystroke_score.score:.3f}")
        
        # Mouse authentication
        print("Performing mouse authentication...")
        mouse_data = self.generate_sample_mouse_events()
        mouse_score = self.mouse_engine.authenticate_mouse_behavior(mouse_data, user_id)
        auth_scores.append(mouse_score)
        print(f"Mouse score: {mouse_score.score:.3f}")
        
        # Behavioral authentication
        print("Performing behavioral authentication...")
        behavior_data = self.generate_sample_behavioral_data()
        behavior_score = self.behavior_engine.authenticate_behavior(behavior_data, user_id)
        auth_scores.append(behavior_score)
        print(f"Behavioral score: {behavior_score.score:.3f}")
        
        # Final authentication decision
        authenticated = self.auth_system.authenticate_user(user_id, auth_scores)
        composite_score = self.auth_system.calculate_composite_score(auth_scores)
        
        print(f"\n=== AUTHENTICATION RESULT ===")
        print(f"Composite Score: {composite_score:.3f}")
        print(f"Threshold: {self.auth_system.threshold}")
        print(f"Authenticated: {authenticated}")
        
        return authenticated
    
    def generate_sample_keystrokes(self) -> List[Dict]:
        """Generate sample keystroke data for demo"""
        base_time = datetime.now()
        events = []
        
        keys = ['a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l']
        
        for i, key in enumerate(keys):
            press_time = base_time.timestamp() + i * 0.2
            release_time = press_time + 0.1
            
            events.append({
                'type': 'press',
                'key': key,
                'timestamp': datetime.fromtimestamp(press_time)
            })
            events.append({
                'type': 'release', 
                'key': key,
                'timestamp': datetime.fromtimestamp(release_time)
            })
        
        return events
    
    def generate_sample_mouse_events(self) -> List[Dict]:
        """Generate sample mouse data for demo"""
        base_time = datetime.now()
        events = []
        
        for i in range(20):
            events.append({
                'x': np.random.randint(0, 1920),
                'y': np.random.randint(0, 1080),
                'timestamp': base_time
            })
        
        return events
    
    def generate_sample_behavioral_data(self) -> Dict:
        """Generate sample behavioral data for demo"""
        return {
            'keys_pressed': np.random.randint(50, 200),
            'errors': np.random.randint(0, 5),
            'session_duration': np.random.randint(60, 600),
            'clicks': np.random.randint(10, 100)
        }

# ==================== USAGE EXAMPLE ====================

def main():
    demo = ContinuousAuthenticationDemo()
    
    while True:
        print("\n=== Continuous Authentication System ===")
        print("1. Enroll User")
        print("2. Authenticate User")
        print("3. Exit")
        
        choice = input("Select option (1-3): ").strip()
        
        if choice == '1':
            user_id = input("Enter user ID: ").strip()
            demo.enroll_user(user_id)
            
        elif choice == '2':
            user_id = input("Enter user ID: ").strip()
            demo.authenticate_user(user_id)
            
        elif choice == '3':
            print("Exiting...")
            break
            
        else:
            print("Invalid option. Please try again.")

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("data", exist_ok=True)
    
    print("Continuous Authentication System")
    print("Note: This demo requires:")
    print("- Webcam for facial recognition")
    print("- Microphone for voice recognition")
    print("- OpenCV, librosa, scikit-learn, and other dependencies")
    
    try:
        main()
    except KeyboardInterrupt:
        print("\nSystem terminated by user")
    except Exception as e:
        print(f"Error: {e}")
        print("Please ensure all dependencies are installed:")
        print("pip install opencv-python librosa scikit-learn scipy speechrecognition pyaudio")