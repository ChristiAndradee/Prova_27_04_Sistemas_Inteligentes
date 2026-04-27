import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, OneHotEncoder

COLUNAS_NUMERICAS    = ['Age', 'Height', 'Weight', 'TUE']
COLUNAS_ORDINAIS_NUM = ['FCVC', 'NCP', 'CH2O', 'FAF']
COLUNAS_BINARIAS     = ['family_history_with_overweight', 'FAVC', 'SMOKE', 'SCC']
COLUNAS_NOMINAIS     = ['Gender', 'MTRANS']
COLUNAS_ORDINAIS_CAT = ['CAEC', 'CALC', 'NObeyesdad']

ORDEM_CAEC       = ['no', 'Sometimes', 'Frequently', 'Always']
ORDEM_CALC       = ['no', 'Sometimes', 'Frequently', 'Always']
ORDEM_NOBEYESDAD = ['Insufficient_Weight', 'Normal_Weight',
                    'Overweight_Level_I',  'Overweight_Level_II',
                    'Obesity_Type_I',      'Obesity_Type_II', 'Obesity_Type_III']

MAX_ORDINAIS_CAT = [len(ORDEM_CAEC)-1, len(ORDEM_CALC)-1, len(ORDEM_NOBEYESDAD)-1]

class NormalizerData:

    def __init__(self, data_frame: pd.DataFrame):
        self.__df = data_frame.copy()
        self.__fit()
        self.normalized_data = self.__transform(self.__df)

    def transform(self, data_frame: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica os encoders treinados a um novo dataframe.
        Funciona tanto para treino (com NObeyesdad) quanto para inferência
        (sem NObeyesdad — a coluna é preenchida com 0, valor neutro).
        """
        df = data_frame.copy()

        if 'NObeyesdad' not in df.columns:
            df['NObeyesdad'] = ORDEM_NOBEYESDAD[0]

        return self.__transform(df)

    def __fit(self):
        df = self.__df

        self.scaler_num = MinMaxScaler()
        self.scaler_num.fit(df[COLUNAS_NUMERICAS])

        self.scaler_ord_num = MinMaxScaler()
        self.scaler_ord_num.fit(df[COLUNAS_ORDINAIS_NUM].round(0).astype(int))

        self.enc_ordinal = OrdinalEncoder(
            categories=[ORDEM_CAEC, ORDEM_CALC, ORDEM_NOBEYESDAD]
        )
        self.enc_ordinal.fit(df[COLUNAS_ORDINAIS_CAT])

        self.enc_ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.enc_ohe.fit(df[COLUNAS_NOMINAIS])

        self.colunas_ohe = self.enc_ohe.get_feature_names_out(COLUNAS_NOMINAIS).tolist()

    def __transform(self, df: pd.DataFrame) -> pd.DataFrame:
        #Numérico contínuo
        dados_num_norm = pd.DataFrame(
            self.scaler_num.transform(df[COLUNAS_NUMERICAS]),
            columns=COLUNAS_NUMERICAS
        )
        #Ordinal numérico
        dados_ord_num_norm = pd.DataFrame(
            self.scaler_ord_num.transform(df[COLUNAS_ORDINAIS_NUM].round(0).astype(int)),
            columns=COLUNAS_ORDINAIS_NUM
        )
        #Ordinal categórico
        dados_ord_cat_norm = pd.DataFrame(
            self.enc_ordinal.transform(df[COLUNAS_ORDINAIS_CAT]) / MAX_ORDINAIS_CAT,
            columns=COLUNAS_ORDINAIS_CAT
        )
        #Binário
        dados_bin = df[COLUNAS_BINARIAS].replace({'yes': 1, 'no': 0}).astype(int).reset_index(drop=True)

        # 5. Nominal — OneHotEncoder
        dados_nom_norm = pd.DataFrame(
            self.enc_ohe.transform(df[COLUNAS_NOMINAIS]),
            columns=self.colunas_ohe
        )

        return pd.concat([dados_num_norm, dados_ord_num_norm, dados_ord_cat_norm,
                          dados_bin, dados_nom_norm], axis=1)
