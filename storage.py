import os
import json
import uuid
import datetime
from threading import Lock

# Try importing pymongo
try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
    PYMONGO_AVAILABLE = True
except ImportError:
    PYMONGO_AVAILABLE = False

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/loan_db")
DB_NAME = os.getenv("MONGO_DB_NAME", "loan_db")
LOCAL_DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_db.json")

class StorageManager:
    def __init__(self):
        self.use_mongo = False
        self.client = None
        self.db = None
        self.lock = Lock()
        self._init_connection()

    def _init_connection(self):
        if PYMONGO_AVAILABLE:
            try:
                # 2-second timeout to avoid long hangs if Mongo is not running
                self.client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
                # Test connection
                self.client.admin.command("ping")
                self.db = self.client[DB_NAME]
                self.use_mongo = True
                print(f"[Storage] Connected successfully to MongoDB at {MONGO_URI}, DB: {DB_NAME}")
                self._ensure_mongo_indexes()
                return
            except Exception as e:
                print(f"[Storage] MongoDB not reachable ({e}). Falling back to local persistent JSON database.")
                self.use_mongo = False
        else:
            print("[Storage] PyMongo not installed. Using local persistent JSON storage.")
            self.use_mongo = False

        self._init_local_db()

    def _ensure_mongo_indexes(self):
        try:
            self.db.users.create_index("email", unique=True)
            self.db.applications.create_index("user_id")
            self.db.applications.create_index("created_at")
        except Exception as e:
            print(f"[Storage] Index warning: {e}")

    def _init_local_db(self):
        with self.lock:
            if not os.path.exists(LOCAL_DB_FILE):
                initial_data = {
                    "users": [],
                    "applications": []
                }
                with open(LOCAL_DB_FILE, "w", encoding="utf-8") as f:
                    json.dump(initial_data, f, indent=2)

    def _read_local_db(self):
        with self.lock:
            if not os.path.exists(LOCAL_DB_FILE):
                return {"users": [], "applications": []}
            try:
                with open(LOCAL_DB_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {"users": [], "applications": []}

    def _write_local_db(self, data):
        with self.lock:
            temp_file = LOCAL_DB_FILE + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(temp_file, LOCAL_DB_FILE)

    def get_status(self):
        return {
            "type": "MongoDB" if self.use_mongo else "Local Persistent JSON",
            "connected": True,
            "target_uri": MONGO_URI if self.use_mongo else LOCAL_DB_FILE,
            "database": DB_NAME if self.use_mongo else "local_db"
        }

    # ================== USER OPERATIONS ==================
    def save_user(self, user_data):
        """Creates a new user record. Returns user dict without password hash."""
        user_id = str(uuid.uuid4())
        record = {
            "id": user_id,
            "name": user_data.get("name", "").strip(),
            "email": user_data.get("email", "").strip().lower(),
            "mobile": user_data.get("mobile", "").strip(),
            "password_hash": user_data.get("password_hash"),
            "role": user_data.get("role", "applicant"),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()
        }

        if self.use_mongo:
            try:
                # Check duplicate email
                existing = self.db.users.find_one({"email": record["email"]})
                if existing:
                    return None, "Email address already registered."
                record["_id"] = user_id
                self.db.users.insert_one(record)
            except Exception as e:
                return None, f"Database error: {str(e)}"
        else:
            db = self._read_local_db()
            for u in db.get("users", []):
                if u.get("email") == record["email"]:
                    return None, "Email address already registered."
            db["users"].append(record)
            self._write_local_db(db)

        # Return sanitized user
        safe_user = {k: v for k, v in record.items() if k not in ["password_hash", "_id"]}
        return safe_user, None

    def find_user_by_email(self, email):
        """Finds user by email (returns record with password_hash for auth)."""
        clean_email = email.strip().lower()
        if self.use_mongo:
            try:
                user = self.db.users.find_one({"email": clean_email})
                if user:
                    user["id"] = user.get("id") or str(user.get("_id"))
                    return user
                return None
            except Exception as e:
                print(f"[Storage] Mongo read error: {e}")
                return None
        else:
            db = self._read_local_db()
            for u in db.get("users", []):
                if u.get("email") == clean_email:
                    return u
            return None

    def find_user_by_id(self, user_id):
        """Finds user by ID (sanitized)."""
        if self.use_mongo:
            try:
                user = self.db.users.find_one({"$or": [{"id": user_id}, {"_id": user_id}]})
                if user:
                    return {k: v for k, v in user.items() if k not in ["password_hash", "_id"]}
                return None
            except Exception:
                return None
        else:
            db = self._read_local_db()
            for u in db.get("users", []):
                if u.get("id") == user_id:
                    return {k: v for k, v in u.items() if k != "password_hash"}
            return None

    # ================== APPLICATION OPERATIONS ==================
    def save_application(self, app_data):
        """Saves a loan application and prediction."""
        app_id = "APP-" + uuid.uuid4().hex[:8].upper()
        record = {
            "id": app_id,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **app_data
        }

        if self.use_mongo:
            try:
                record["_id"] = app_id
                self.db.applications.insert_one(record)
                return {k: v for k, v in record.items() if k != "_id"}
            except Exception as e:
                print(f"[Storage] MongoDB insert error: {e}")
                # Fallback to local
                db = self._read_local_db()
                db.setdefault("applications", []).append(record)
                self._write_local_db(db)
                return record
        else:
            db = self._read_local_db()
            db.setdefault("applications", []).append(record)
            self._write_local_db(db)
            return record

    def get_user_applications(self, user_id):
        """Retrieves all loan applications submitted by a user, newest first."""
        if self.use_mongo:
            try:
                cursor = self.db.applications.find({"user_id": user_id}).sort("created_at", -1)
                results = []
                for doc in cursor:
                    doc["id"] = doc.get("id") or str(doc.get("_id"))
                    doc.pop("_id", None)
                    results.append(doc)
                return results
            except Exception as e:
                print(f"[Storage] Mongo find error: {e}")
                return []
        else:
            db = self._read_local_db()
            apps = [a for a in db.get("applications", []) if a.get("user_id") == user_id]
            apps.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return apps

    def get_application_by_id(self, app_id, user_id=None):
        """Fetches a specific loan application."""
        if self.use_mongo:
            try:
                query = {"$or": [{"id": app_id}, {"_id": app_id}]}
                if user_id:
                    query["user_id"] = user_id
                doc = self.db.applications.find_one(query)
                if doc:
                    doc["id"] = doc.get("id") or str(doc.get("_id"))
                    doc.pop("_id", None)
                    return doc
                return None
            except Exception as e:
                print(f"[Storage] Mongo find_one error: {e}")
                return None
        else:
            db = self._read_local_db()
            for a in db.get("applications", []):
                if a.get("id") == app_id:
                    if user_id and a.get("user_id") != user_id:
                        return None
                    return a
            return None

    def get_user_stats(self, user_id):
        """Calculates dashboard metrics for a user."""
        apps = self.get_user_applications(user_id)
        total = len(apps)
        approved = sum(1 for a in apps if a.get("prediction", {}).get("status") == "APPROVED")
        rejected = sum(1 for a in apps if a.get("prediction", {}).get("status") == "REJECTED")
        approval_rate = (approved / total * 100) if total > 0 else 0
        total_loan_amount_applied = sum(float(a.get("loan_amount", 0)) for a in apps)
        avg_cibil = sum(float(a.get("cibil_score", 0)) for a in apps) / total if total > 0 else 0

        return {
            "total_applications": total,
            "approved_count": approved,
            "rejected_count": rejected,
            "approval_rate": round(approval_rate, 1),
            "total_loan_applied": total_loan_amount_applied,
            "avg_cibil": round(avg_cibil, 0)
        }

# Global singleton
storage = StorageManager()
