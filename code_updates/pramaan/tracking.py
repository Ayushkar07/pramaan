"""MLflow experiment tracking + model registry (champion / challenger aliases)."""
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

EXPERIMENT = "PRAMAAN"


def setup(out_dir="outputs"):
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{out / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(out / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


class PramaanPyfunc(mlflow.pyfunc.PythonModel):
    """Serves the whole bundle: raw sensor rows in -> RUL bands, witnesses and triage decision out."""

    def load_context(self, context):
        import joblib
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        out, _, _ = self.bundle.predict(model_input, rows="last")
        return out[out["need"]].drop(columns=["need"])


def log_bundle(bundle_path, model_name, code_dir):
    info = mlflow.pyfunc.log_model(name="model", python_model=PramaanPyfunc(),
                                   artifacts={"bundle": str(bundle_path)}, code_paths=[str(code_dir)],
                                   registered_model_name=model_name)
    return info


def latest_version(client, model_name):
    vs = client.search_model_versions(f"name='{model_name}'")
    return max(vs, key=lambda v: int(v.version))


def set_alias(client, model_name, alias, version):
    client.set_registered_model_alias(model_name, alias, str(version))


def get_alias(client, model_name, alias):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except Exception:
        return None
