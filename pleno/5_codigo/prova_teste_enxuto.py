"""Prova unica no TESTE (so reporta; nenhuma decisao muda depois): completo (28) vs enxuto (7) vs melhor da busca."""
import warnings; warnings.filterwarnings("ignore")
import sys; sys.argv = ["x"]
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from liga import dados, dados_de_teste, montar, medir
from liga.dados import NUMERICAS, BOOLEANAS, CATEGORICAS
from liga.features import FEATURES_CRIADAS, CriarFeatures
from liga.codificacao import TargetEncodingTemporal
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

NUM = NUMERICAS + BOOLEANAS + FEATURES_CRIADAS
def montar_sub(modelo, cols):
    num = [c for c in NUM if c in cols]; cat = [c for c in CATEGORICAS if c in cols]; b = []
    if num: b.append(("num", SimpleImputer(strategy="median", add_indicator=True), num))
    if cat: b.append(("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="desconhecido"),
                                           OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat))
    if "device_id" in cols: b.append(("te", TargetEncodingTemporal(), ["device_id"]))
    return Pipeline([("features", CriarFeatures()), ("preparo", ColumnTransformer(b)), ("modelo", modelo)])
rf = lambda **k: RandomForestClassifier(**{"n_estimators": 300, "min_samples_leaf": 3, "random_state": 0, "n_jobs": -1, **k})
enxuto = pd.read_csv("/app/entregas/pleno/tabelas/1_features_finais.csv")["features finais"].tolist()
X, y = dados(); Xt, yt = dados_de_teste()
cands = {"completo (28)": montar(rf(), escala=None),
         "enxuto (%d)" % len(enxuto): montar_sub(rf(), enxuto),
         "melhor da busca": montar(rf(n_estimators=147, max_depth=16, max_features="log2", min_samples_leaf=1), escala=None)}
t = pd.DataFrame({n: medir(yt, p.fit(X, y).predict_proba(Xt)[:, 1]) for n, p in cands.items()}).T
t.round(3).to_csv("/app/entregas/pleno/tabelas/5_prova_no_teste.csv"); print(t.round(3))
