"""Exporta os runs dos experimentos dos desafios e as versoes do registry para CSV (abre no Excel)."""
import sys
import mlflow
from mlflow import MlflowClient

destino = sys.argv[1]
mlflow.set_tracking_uri("http://mlflow:5000")
for nome in sys.argv[2:]:
    if nome.startswith("modelo:"):
        m = nome.split(":", 1)[1]
        import pandas as pd
        cli = MlflowClient()
        aliases = cli.get_registered_model(m).aliases
        linhas = [{"versao": v.version, "aliases": ",".join(a for a, x in aliases.items() if x == v.version),
                   "threshold": v.tags.get("threshold"), "descricao": v.description, "run_id": v.run_id,
                   "criada_em": pd.to_datetime(v.creation_timestamp, unit="ms")}
                  for v in cli.search_model_versions("name='%s'" % m)]
        pd.DataFrame(linhas).sort_values("versao").to_csv("%s/mlflow_registry_%s.csv" % (destino, m), index=False)
    else:
        df = mlflow.search_runs(experiment_names=[nome], max_results=5000)
        df = df[[c for c in df.columns if not c.startswith("tags.mlflow.") or c == "tags.mlflow.runName"]]
        df.sort_values("start_time").to_csv("%s/mlflow_runs_%s.csv" % (destino, nome), index=False)
    print("ok", nome)
