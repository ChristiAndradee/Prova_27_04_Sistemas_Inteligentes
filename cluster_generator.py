import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import math

from normalizer import (NormalizerData, COLUNAS_NUMERICAS, COLUNAS_ORDINAIS_NUM,
                        COLUNAS_ORDINAIS_CAT, COLUNAS_BINARIAS, COLUNAS_NOMINAIS,
                        ORDEM_NOBEYESDAD, MAX_ORDINAIS_CAT)
from paciente import Paciente


class ClusterGenerator:

    def __init__(self, data: NormalizerData, k_range=range(1, 501), random_state=42):
        self.__data       = data
        self.k_range      = k_range
        self.random_state = random_state

        self.distorcoes            = self.__calcular_distorcoes()
        self.numero_clusters_otimo = self.__numero_otimo()
        self.cluster = KMeans(
            n_clusters=self.numero_clusters_otimo,
            random_state=self.random_state
        ).fit(self.__data.normalized_data)

    def descrever_centroides(self):
        """Desnormaliza os centróides e exibe os segmentos em valores originais."""
        colunas_ohe   = self.__data.colunas_ohe
        todas_colunas = (COLUNAS_NUMERICAS + COLUNAS_ORDINAIS_NUM +
                         COLUNAS_ORDINAIS_CAT + COLUNAS_BINARIAS + colunas_ohe)

        centroides = pd.DataFrame(self.cluster.cluster_centers_, columns=todas_colunas)

        #Numérico contínuo
        num_orig = self.__data.scaler_num.inverse_transform(centroides[COLUNAS_NUMERICAS])
        df_num = pd.DataFrame(num_orig, columns=COLUNAS_NUMERICAS)

        #Ordinal numérico
        ord_num_orig = self.__data.scaler_ord_num.inverse_transform(centroides[COLUNAS_ORDINAIS_NUM])
        df_ord_num = pd.DataFrame(np.round(ord_num_orig).astype(int), columns=COLUNAS_ORDINAIS_NUM)

        #Ordinal categórico
        ord_cat_enc = np.round(
            centroides[COLUNAS_ORDINAIS_CAT].values * MAX_ORDINAIS_CAT
        ).astype(int)
        ord_cat_enc = np.clip(ord_cat_enc, 0, MAX_ORDINAIS_CAT)
        ord_cat_labels = self.__data.enc_ordinal.inverse_transform(ord_cat_enc)
        df_ord_cat = pd.DataFrame(ord_cat_labels, columns=COLUNAS_ORDINAIS_CAT)

        #Binário
        df_bin = centroides[COLUNAS_BINARIAS].round(0).astype(int)
        df_bin = df_bin.apply(lambda col: col.map({1: 'yes', 0: 'no'}))

        #Nominal
        df_nom_partes = []
        col_start = 0
        for col, cats in zip(COLUNAS_NOMINAIS, self.__data.enc_ohe.categories_):
            n = len(cats)
            chunk = centroides[colunas_ohe[col_start:col_start + n]].values
            selecionado = [cats[i] for i in chunk.argmax(axis=1)]
            df_nom_partes.append(pd.Series(selecionado, name=col))
            col_start += n
        df_nom = pd.concat(df_nom_partes, axis=1)

        resultado = pd.concat([
            df_num, df_ord_num, df_ord_cat,
            df_bin.reset_index(drop=True),
            df_nom.reset_index(drop=True)
        ], axis=1)
        resultado.index.name = 'cluster_id'

        print('\nDescrição dos segmentos (valores originais):')
        print(resultado.to_string())
        return resultado

    def predict(self, paciente: Paciente) -> dict:
        """Recebe um Paciente e retorna o cluster_id e o NObeyesdad predominante."""
        dados_paciente = pd.DataFrame([paciente.__dict__])
        dados_norm     = self.__data.transform(dados_paciente)
        cluster_id     = int(self.cluster.predict(dados_norm)[0])
        nobeyesdad     = self.__label_nobeyesdad(cluster_id)
        return {'cluster_id': cluster_id, 'NObeyesdad': nobeyesdad}

    def __calcular_distorcoes(self):
        distorcoes = []
        for i in self.k_range:
            modelo = KMeans(n_clusters=i, random_state=self.random_state).fit(
                self.__data.normalized_data
            )
            distorcoes.append(
                sum(np.min(cdist(self.__data.normalized_data,
                                 modelo.cluster_centers_, 'euclidean'), axis=1)
                    / self.__data.normalized_data.shape[0])
            )
        return distorcoes

    def __numero_otimo(self):
        x0, y0 = self.k_range[0], self.distorcoes[0]
        xn, yn = self.k_range[-1], self.distorcoes[-1]
        denominador = math.sqrt((yn - y0) ** 2 + (xn - x0) ** 2)
        distancias  = []
        for i in range(len(self.distorcoes)):
            x, y = self.k_range[i], self.distorcoes[i]
            numerador = abs((yn - y0) * x - (xn - x0) * y + xn * y0 - yn * x0)
            distancias.append(numerador / denominador)
        return self.k_range[distancias.index(np.max(distancias))]

    def __label_nobeyesdad(self, cluster_id: int) -> str:
        colunas_ohe   = self.__data.colunas_ohe
        todas_colunas = (COLUNAS_NUMERICAS + COLUNAS_ORDINAIS_NUM +
                         COLUNAS_ORDINAIS_CAT + COLUNAS_BINARIAS + colunas_ohe)
        centroide = pd.DataFrame(
            [self.cluster.cluster_centers_[cluster_id]], columns=todas_colunas
        )
        idx     = COLUNAS_ORDINAIS_CAT.index('NObeyesdad')
        val_enc = round(float(centroide['NObeyesdad'].values[0]) * MAX_ORDINAIS_CAT[idx])
        val_enc = int(np.clip(val_enc, 0, MAX_ORDINAIS_CAT[idx]))
        return ORDEM_NOBEYESDAD[val_enc]
