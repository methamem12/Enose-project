"""Save and load a whole working session in one .zip file: database, trained models, settings, alert log."""
import io
import json
import os
import zipfile

SETTINGS_KEYS = ("lang", "theme", "src", "strength", "leak", "rh_amb", "noise", "drift", "stuck_sel", "stuck_kohm",
                 "hours", "conf", "conf_level", "gain", "subject", "note", "aged_pct", "weak_sel", "weak_pct")


def save_session(db_path, settings, events_csv="", models_dir="models"):
    """Returns the bytes of a zip with session.json, the database, the models and the alert log."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        meta = {"format": 1, "db_name": os.path.basename(db_path),
                "settings": {k: v for k, v in settings.items() if k in SETTINGS_KEYS and _plain(v)}}
        z.writestr("session.json", json.dumps(meta, indent=1))
        if os.path.exists(db_path):
            z.write(db_path, "data/" + os.path.basename(db_path))
        if os.path.isdir(models_dir):
            for f in os.listdir(models_dir):
                if f.endswith(".joblib"):
                    z.write(os.path.join(models_dir, f), "models/" + f)
        if events_csv:
            z.writestr("alert_log.csv", events_csv)
    return buf.getvalue()


def _plain(v):
    return isinstance(v, (str, int, float, bool)) or v is None


def load_session(data, dest_dir=".", models_dir="models"):
    """Restores the files and returns the settings dict (with 'dbpath' pointing at the restored database)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        if "session.json" not in names:
            raise ValueError("this is not an e-nose session file")
        meta = json.loads(z.read("session.json"))
        settings = dict(meta.get("settings", {}))
        for n in names:
            if ".." in n or n.startswith("/"):
                raise ValueError("unsafe file name in the session file")
            if n.startswith("data/") and n.endswith(".db"):
                dest = os.path.join(dest_dir, os.path.basename(n))
                with open(dest, "wb") as f:
                    f.write(z.read(n))
                settings["dbpath"] = dest
            elif n.startswith("models/") and n.endswith(".joblib"):
                os.makedirs(models_dir, exist_ok=True)
                with open(os.path.join(models_dir, os.path.basename(n)), "wb") as f:
                    f.write(z.read(n))
    return settings
