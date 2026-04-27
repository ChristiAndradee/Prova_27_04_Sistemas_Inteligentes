import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os

from normalizer import NormalizerData
from cluster_generator import ClusterGenerator
from paciente import Paciente


if __name__ == '__main__':
    os.makedirs('./pkls', exist_ok=True)
    os.makedirs('./plots', exist_ok=True)

    dados = pd.read_csv('ObesityDataSet_raw_and_data_sinthetic.csv')
    normalizador = NormalizerData(dados)

    cluster = ClusterGenerator(normalizador, k_range=range(1, 101), random_state=42)

    print('Número ótimo de clusters:', cluster.numero_clusters_otimo)

    #Salvar curva de cotovelo
    fig, ax = plt.subplots()
    ax.plot(list(cluster.k_range), cluster.distorcoes)
    ax.set(xlabel='n Clusters', ylabel='Distorcoes')
    ax.grid()
    plt.savefig('./plots/elbow_curve_obesity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Curva de cotovelo salva em ./plots/elbow_curve_obesity.png')

    #Salvar modelo
    pickle.dump(cluster, open('./pkls/cluster_obesity.pkl', 'wb'))
    print('Modelo salvo em ./pkls/cluster_obesity.pkl')

    cluster.descrever_centroides()

    #Paciente desconhecido
    novo_paciente = Paciente(
        Gender='Male',
        Age=25,
        Height=1.75,
        Weight=90,
        family_history_with_overweight='yes',
        FAVC='yes',
        FCVC=3,
        NCP=3,
        CAEC='Sometimes',
        SMOKE='no',
        CH2O=2,
        SCC='no',
        FAF=1,
        TUE=1,
        CALC='Sometimes',
        MTRANS='Public_Transportation'
    )

    resultado = cluster.predict(novo_paciente)

    print(f'\nPaciente inserido: {novo_paciente.__dict__}')
    print(f'Cluster: {resultado["cluster_id"]} — Classificação: {resultado["NObeyesdad"]}')
